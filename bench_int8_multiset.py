"""
INT8 GEMM Benchmark: SFC-CA vs Baseline AMX INT8 (w8a8) at Llama-3.1-8B shapes.

Cycles through MANY weight sets per shape to guarantee weights stream from DRAM,
not L3 cache. Each shape is benchmarked individually with configurable tensor sets.

Shapes: Llama-3.1-8B with TP=3 (RedHatAI/Meta-Llama-3.1-8B-quantized.w8a8)

Usage:
  OMP_NUM_THREADS=42 SETS=64 ITERS=200 python bench_int8_multiset.py
  SETS=1   → hot (fits in L3)
  SETS=64  → cold (exceeds L3, streaming from DRAM)
"""
import time
import os
import sys
import torch
import sgl_kernel  # noqa - loads the C++ ops


# ─── API wrappers ────────────────────────────────────────────────────────────

def baseline_pack_int8(weight_i8):
    """Pack INT8 weight [N, K] for baseline AMX kernel (VNNI-2 + compensation)."""
    return torch.ops.sgl_kernel.convert_weight_packed(weight_i8)


def baseline_int8_linear(x_bf16, packed_w, w_scale, bias=None):
    """Baseline fused quant+IGEMM: bf16 input → int8 quant → AMX IGEMM → bf16 out."""
    return torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
        x_bf16, packed_w, w_scale, bias, x_bf16.dtype, True  # is_vnni=True
    )


def sfc_ca_pack_int8(weight_i8, w_scale):
    """Pack INT8 weight [N, K] for SFC-CA kernel (VNNI-4 + SFC layout)."""
    return torch.ops.sgl_kernel.sfc_ca_convert_weight_packed_int8(weight_i8, w_scale)


def sfc_ca_int8_linear(x_bf16, packed_w, w_scale, bias=None):
    """SFC-CA fused quant+IGEMM: bf16 input → int8 quant → AMX IGEMM → bf16 out."""
    return torch.ops.sgl_kernel.sfc_ca_int8_linear(x_bf16, packed_w, w_scale, bias)


# ─── Llama-3.1-8B shapes (TP=3 per-shard) ───────────────────────────────────
# (K, N, label)
# These are the actual per-shard shapes observed in server execution.
SHAPES = [
    (4096, 2048, "qkv"),        # merged QKV projection per shard
    (4096, 4096, "o_proj"),     # output projection
    (4096, 9600, "gate_up"),    # merged gate+up projection per shard
    (4800, 4096, "down"),       # down projection per shard
]

# Config from env
SETS = int(os.environ.get("SETS", "64"))
ITERS = int(os.environ.get("ITERS", "200"))
M = int(os.environ.get("M", "1"))  # batch size (decode=1)
WARMUP = int(os.environ.get("WARMUP", "50"))


def make_int8_weight(N, K):
    """Create a random INT8 weight and per-channel scale."""
    w = torch.randint(-127, 127, (N, K), dtype=torch.int8)
    scale = torch.rand(N, dtype=torch.float32) * 0.01 + 0.001
    return w, scale


def bench_shape(K, N, label, sets, iters, m):
    """
    Benchmark one shape. Returns (baseline_us, sfc_us).
    Allocates `sets` distinct weight banks for each backend to flush L3.
    """
    # Build weight banks
    baseline_ws = []
    baseline_scales = []
    sfc_ws = []
    sfc_scales = []

    for _ in range(sets):
        w, scale = make_int8_weight(N, K)
        baseline_ws.append(baseline_pack_int8(w))
        baseline_scales.append(scale)

        w2, scale2 = make_int8_weight(N, K)
        sfc_ws.append(sfc_ca_pack_int8(w2, scale2))
        sfc_scales.append(scale2)

    x = torch.randn(m, K, dtype=torch.bfloat16) * 0.01

    # Compute working set size
    # INT8 weight: N*K bytes per set
    ws_per_set_mb = (N * K) / (1024 * 1024)
    total_ws_mb = ws_per_set_mb * sets * 2  # both backends

    # Warmup
    for i in range(min(WARMUP, sets)):
        baseline_int8_linear(x, baseline_ws[i % sets], baseline_scales[i % sets])
        sfc_ca_int8_linear(x, sfc_ws[i % sets], sfc_scales[i % sets])

    # Measure baseline: cycle through all weight sets
    t0 = time.perf_counter_ns()
    for it in range(iters):
        baseline_int8_linear(x, baseline_ws[it % sets], baseline_scales[it % sets])
    t1 = time.perf_counter_ns()
    us_baseline = (t1 - t0) / iters / 1000.0

    # Measure SFC-CA: cycle through all weight sets
    t0 = time.perf_counter_ns()
    for it in range(iters):
        sfc_ca_int8_linear(x, sfc_ws[it % sets], sfc_scales[it % sets])
    t1 = time.perf_counter_ns()
    us_sfc = (t1 - t0) / iters / 1000.0

    return us_baseline, us_sfc, ws_per_set_mb, total_ws_mb


def main():
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "42"))
    torch.set_num_threads(nthreads)

    print(f"# INT8 GEMM Benchmark: baseline AMX vs SFC-CA")
    print(f"# threads={torch.get_num_threads()}, M={M}, SETS={SETS}, ITERS={ITERS}, WARMUP={WARMUP}")
    print(f"# Model: Llama-3.1-8B TP=3 (w8a8_int8)")
    print()

    # Header
    hdr = (f"{'label':<12s} {'K':>5s} {'N':>5s} "
           f"{'WS/set(MB)':>10s} {'Total(MB)':>10s} "
           f"{'base(us)':>10s} {'sfc(us)':>10s} "
           f"{'delta(us)':>10s} {'speedup':>8s} "
           f"{'base BW':>10s} {'sfc BW':>10s}")
    print(hdr)
    print("-" * len(hdr))

    for K, N, label in SHAPES:
        us_base, us_sfc, ws_mb, total_mb = bench_shape(K, N, label, SETS, ITERS, M)

        delta = us_base - us_sfc
        speedup = us_base / us_sfc if us_sfc > 0 else float('inf')

        # Effective bandwidth: bytes read = M*K (act, bf16=2B) + N*K (weight, int8=1B)
        # + N (scale, fp32=4B) + output M*N (bf16=2B write)
        bytes_read = M * K * 2 + N * K * 1 + N * 4 + M * N * 2
        bw_base_gbs = bytes_read / (us_base * 1000)  # GB/s
        bw_sfc_gbs = bytes_read / (us_sfc * 1000)    # GB/s

        print(f"{label:<12s} {K:>5d} {N:>5d} "
              f"{ws_mb:>10.2f} {total_mb:>10.2f} "
              f"{us_base:>10.2f} {us_sfc:>10.2f} "
              f"{delta:>10.2f} {speedup:>8.3f}x "
              f"{bw_base_gbs:>8.1f}GB/s {bw_sfc_gbs:>8.1f}GB/s")

    print()
    print("# BW = effective bandwidth (weight-dominated for M=1 decode)")
    print("# speedup > 1.0 means SFC-CA is faster")


def sweep_sets():
    """Run with varying SETS to show cache-vs-DRAM transition."""
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "42"))
    torch.set_num_threads(nthreads)

    set_counts = [1, 2, 4, 8, 16, 32, 64, 128]
    iters = ITERS

    print(f"# INT8 GEMM Sweep: varying SETS (cache pressure)")
    print(f"# threads={torch.get_num_threads()}, M={M}, ITERS={iters}")
    print()

    for K, N, label in SHAPES:
        print(f"\n## {label} (K={K}, N={N})")
        print(f"  {'SETS':>5s} {'WS(MB)':>8s} {'base(us)':>10s} {'sfc(us)':>10s} {'speedup':>8s}")
        print(f"  {'-'*50}")

        for sets in set_counts:
            ws_mb = (N * K) / (1024 * 1024) * sets
            # Skip if we'd allocate too much memory
            if ws_mb * 2 > 32000:  # 32GB limit
                break
            us_base, us_sfc, _, _ = bench_shape(K, N, label, sets, iters, M)
            speedup = us_base / us_sfc if us_sfc > 0 else float('inf')
            print(f"  {sets:>5d} {ws_mb:>8.1f} {us_base:>10.2f} {us_sfc:>10.2f} {speedup:>8.3f}x")


if __name__ == "__main__":
    if "--sweep" in sys.argv:
        sweep_sets()
    else:
        main()
