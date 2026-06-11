"""
Standalone GEMV benchmark — memory-bound (cold-cache) comparison.

Allocates ~5GB of weight tensors (many sets) so that weights MUST come from
DRAM on every call (LLC cannot hold them all). Cycles through sets to avoid
cache reuse.

Usage:
  export OMP_NUM_THREADS=42
  export SGLANG_SFC_BN=32   # or 64
  python bench_gemv_memory.py

Shapes from Llama-3.1-8B TP=3:
  qkv:     K=4096, N=2048   (merged QKV / 3 shards)
  o_proj:  K=4096, N=4096
  gate_up: K=4096, N=9600   (merged gate+up / 3 shards)
  down:    K=4800, N=4096
"""
import os
import sys
import time
import torch
import sgl_kernel  # noqa

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
M = 1  # decode batch size
TARGET_GB = float(os.environ.get("TARGET_GB", "5.0"))  # total weight data
WARMUP = int(os.environ.get("WARMUP", "50"))
ITERS = int(os.environ.get("ITERS", "500"))

SHAPES = [
    # (K, N, name)
    (4096, 2048, "qkv"),
    (4096, 4096, "o_proj"),
    (4096, 9600, "gate_up"),
    (4800, 4096, "down"),
]


def bytes_per_set():
    total = 0
    for K, N, _ in SHAPES:
        total += N * K * 2  # bf16
    return total


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "42")))
    print(f"# threads={torch.get_num_threads()}, M={M}, target_GB={TARGET_GB}")
    print(f"# WARMUP={WARMUP}, ITERS={ITERS}")
    print(f"# SGLANG_SFC_BN={os.environ.get('SGLANG_SFC_BN', '32 (default)')}")
    print()

    bps = bytes_per_set()
    n_sets = max(1, int(TARGET_GB * 1e9 / bps))
    actual_gb = n_sets * bps / 1e9
    print(f"# bytes_per_set={bps/1e6:.1f} MB, n_sets={n_sets}, "
          f"actual_total={actual_gb:.2f} GB")
    print()

    # ------------------------------------------------------------------
    # Allocate weight sets
    # ------------------------------------------------------------------
    print("Allocating weights...", flush=True)
    # AMX (VNNI-packed) weights
    amx_weights = []  # list of lists: amx_weights[set_idx][shape_idx]
    # SFC-CA (blocked) weights
    sfc_weights = []

    for s in range(n_sets):
        amx_set = []
        sfc_set = []
        for K, N, _ in SHAPES:
            w = torch.randn(N, K, dtype=torch.bfloat16) * 0.01
            amx_set.append(torch.ops.sgl_kernel.convert_weight_packed(w))
            sfc_set.append(torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w.clone()))
        amx_weights.append(amx_set)
        sfc_weights.append(sfc_set)

    print(f"Allocated {n_sets} sets. Running benchmarks...\n", flush=True)

    # ------------------------------------------------------------------
    # Also prepare SFC-CA weights reshaped to [N,K] for "amx_on_sfc" test
    # (same memory layout, just 2D view — verifies layouts are equivalent)
    # ------------------------------------------------------------------
    sfc_as_amx_weights = []
    for s in range(n_sets):
        sfc_as_amx_set = []
        for si, (K, N, _) in enumerate(SHAPES):
            sfc_w = sfc_weights[s][si]
            sfc_as_amx_set.append(sfc_w.reshape(N, K))
        sfc_as_amx_weights.append(sfc_as_amx_set)

    # ------------------------------------------------------------------
    # Correctness check: verify amx_on_sfc gives same result as amx
    # ------------------------------------------------------------------
    print("Correctness check (amx vs amx_on_sfc)...", end=" ", flush=True)
    x_test = torch.randn(M, SHAPES[0][0], dtype=torch.bfloat16)
    y_amx = torch.ops.sgl_kernel.weight_packed_linear(x_test, amx_weights[0][0], None, True)
    y_asfc = torch.ops.sgl_kernel.weight_packed_linear(x_test, sfc_as_amx_weights[0][0], None, True)
    if torch.allclose(y_amx, y_asfc, atol=1e-5, rtol=1e-3):
        print("PASS (outputs match)")
    else:
        max_diff = (y_amx - y_asfc).abs().max().item()
        print(f"MISMATCH! max_diff={max_diff:.6f}")
        print("  Layouts may not be equivalent — aborting.")
        sys.exit(1)
    print()

    # ------------------------------------------------------------------
    # Benchmark helper
    # ------------------------------------------------------------------
    def bench_one_shape(shape_idx, backend, iters):
        """Cycle through all sets for one shape, return avg us/call."""
        K, N, name = SHAPES[shape_idx]
        x = torch.randn(M, K, dtype=torch.bfloat16) * 0.01
        if backend == "amx":
            weights = amx_weights
        elif backend == "sfc_ca":
            weights = sfc_weights
        else:  # "amx_on_sfc"
            weights = sfc_as_amx_weights

        # Warmup (a few calls to JIT kernels)
        for wi in range(min(3, n_sets)):
            w = weights[wi][shape_idx]
            if backend == "sfc_ca":
                torch.ops.sgl_kernel.sfc_ca_linear(x, w, None)
            else:
                torch.ops.sgl_kernel.weight_packed_linear(x, w, None, True)

        # Timed loop: cycle through ALL sets
        torch.ops.sgl_kernel.weight_packed_linear_reset_timing()
        torch.ops.sgl_kernel.sfc_ca_linear_reset_timing()

        t0 = time.perf_counter_ns()
        for i in range(iters):
            w = weights[i % n_sets][shape_idx]
            if backend == "sfc_ca":
                torch.ops.sgl_kernel.sfc_ca_linear(x, w, None)
            else:
                torch.ops.sgl_kernel.weight_packed_linear(x, w, None, True)
        t1 = time.perf_counter_ns()
        return (t1 - t0) / iters / 1000.0  # us

    def bench_full_layer(backend, iters):
        """Simulate one full decode step: all 4 shapes in sequence, cycling sets."""
        xs = {K: torch.randn(M, K, dtype=torch.bfloat16) * 0.01
              for K, _, _ in SHAPES}
        if backend == "amx":
            weights = amx_weights
        elif backend == "sfc_ca":
            weights = sfc_weights
        else:  # "amx_on_sfc"
            weights = sfc_as_amx_weights

        # Warmup
        for wi in range(min(3, n_sets)):
            for si, (K, N, _) in enumerate(SHAPES):
                w = weights[wi][si]
                if backend == "sfc_ca":
                    torch.ops.sgl_kernel.sfc_ca_linear(xs[K], w, None)
                else:
                    torch.ops.sgl_kernel.weight_packed_linear(xs[K], w, None, True)

        t0 = time.perf_counter_ns()
        for i in range(iters):
            s = i % n_sets
            for si, (K, N, _) in enumerate(SHAPES):
                w = weights[s][si]
                if backend == "sfc_ca":
                    torch.ops.sgl_kernel.sfc_ca_linear(xs[K], w, None)
                else:
                    torch.ops.sgl_kernel.weight_packed_linear(xs[K], w, None, True)
        t1 = time.perf_counter_ns()
        return (t1 - t0) / iters / 1000.0  # us per full layer

    # ------------------------------------------------------------------
    # Per-shape comparison
    # ------------------------------------------------------------------
    print(f"{'shape':>30s} {'amx_us':>10s} {'sfc_us':>10s} {'amx_sfc_us':>10s} {'sfc/amx':>7s} {'asfx/amx':>8s}")
    print("-" * 85)

    total_amx = 0.0
    total_sfc = 0.0
    total_amx_sfc = 0.0
    for si, (K, N, name) in enumerate(SHAPES):
        us_amx = bench_one_shape(si, "amx", ITERS)
        us_sfc = bench_one_shape(si, "sfc_ca", ITERS)
        us_amx_sfc = bench_one_shape(si, "amx_on_sfc", ITERS)
        total_amx += us_amx
        total_sfc += us_sfc
        total_amx_sfc += us_amx_sfc
        ratio_sfc = us_sfc / us_amx if us_amx > 0 else 0
        ratio_asfc = us_amx_sfc / us_amx if us_amx > 0 else 0
        print(f"{name:>10s} K={K:<5d} N={N:<5d} {us_amx:>10.2f} {us_sfc:>10.2f} "
              f"{us_amx_sfc:>10.2f} {ratio_sfc:>7.3f} {ratio_asfc:>8.3f}")

    print("-" * 85)
    ratio_total = total_sfc / total_amx if total_amx > 0 else 0
    ratio_asfc_total = total_amx_sfc / total_amx if total_amx > 0 else 0
    print(f"{'SUM (per-shape)':>30s} {total_amx:>10.2f} {total_sfc:>10.2f} "
          f"{total_amx_sfc:>10.2f} {ratio_total:>7.3f} {ratio_asfc_total:>8.3f}")
    print()

    # ------------------------------------------------------------------
    # Full-layer simulation (interleaved shapes like real inference)
    # ------------------------------------------------------------------
    print("Full-layer simulation (4 shapes interleaved per iteration):")
    layer_amx = bench_full_layer("amx", ITERS)
    layer_sfc = bench_full_layer("sfc_ca", ITERS)
    layer_amx_sfc = bench_full_layer("amx_on_sfc", ITERS)
    ratio_layer = layer_sfc / layer_amx if layer_amx > 0 else 0
    ratio_asfc_layer = layer_amx_sfc / layer_amx if layer_amx > 0 else 0
    print(f"  AMX:        {layer_amx:>10.2f} us/layer")
    print(f"  SFC-CA:     {layer_sfc:>10.2f} us/layer")
    print(f"  AMX_on_SFC: {layer_amx_sfc:>10.2f} us/layer")
    print(f"  SFC/AMX:    {(ratio_layer-1)*100:>+.2f}%")
    print(f"  ASFC/AMX:   {(ratio_asfc_layer-1)*100:>+.2f}%")
    print()

    # Per-token estimate (32 layers)
    print(f"  Per-token (×32 layers): AMX={total_amx*32/1000:.2f} ms, "
          f"SFC-CA={total_sfc*32/1000:.2f} ms, "
          f"AMX_on_SFC={total_amx_sfc*32/1000:.2f} ms")


if __name__ == "__main__":
    main()
