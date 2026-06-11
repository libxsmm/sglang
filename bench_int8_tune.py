#!/usr/bin/env python3
"""
SFC-CA INT8 tuning sweep: shapes 1-4, K_layers∈{1,2}, kbf∈{1,2}.
Uses --blocked-input and full path (quant + GEMM + dequant).

Reports the best config (klayers, kbf) per shape.

Usage:
  srun --jobid=XXXXX --overlap bash -c '
    cd /path/to/sglang_sfc_ca/sglang
    source .venv/bin/activate
    export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
    export LD_PRELOAD=$PWD/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
    export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
    export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
    export OMP_NUM_THREADS=42
    export KMP_AFFINITY=granularity=fine,compact,1,0
    python bench_int8_tune.py
  '
"""
import os
import time
import torch
import sgl_kernel  # noqa

# ─── Shapes ──────────────────────────────────────────────────────────────────
SHAPES = {
    1: (4096, 2048, "qkv"),
    2: (4096, 4096, "o_proj"),
    3: (4096, 9600, "gate_up"),
    4: (4800, 4096, "down"),
}

# ─── Sweep parameters ────────────────────────────────────────────────────────
KLAYERS_VALS = [1, 2]
KBF_VALS = [1, 2]
M = 1024
TARGET_WS_GB = 5.0
ITERS = 10


def calc_sets(K, N, target_gb):
    bytes_per_set = N * K * 1 + N * 4
    return max(1, int(target_gb * 1024**3 / bytes_per_set) + 1)


def make_weight(N, K):
    w = torch.randint(-127, 127, (N, K), dtype=torch.int8)
    scale = torch.rand(N, dtype=torch.float32) * 0.01 + 0.001
    return w, scale


def bench_full_path(K, N, sets, iters):
    """
    Full path: bf16 → blocked u8 quant → IGEMM → dequant → bf16.
    blocked_input=True always.
    Returns latency_us, TOPS.
    """
    packed_ws = []
    scales = []
    for _ in range(sets):
        w, scale = make_weight(N, K)
        packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed_int8(w, scale)
        packed_ws.append(packed)
        scales.append(scale)

    xs = [torch.randn(M, K, dtype=torch.bfloat16) * 0.01 for _ in range(sets)]
    outs = [torch.empty(M, N, dtype=torch.bfloat16) for _ in range(sets)]

    # Warmup
    for i in range(sets):
        torch.ops.sgl_kernel.sfc_ca_int8_linear(
            xs[i], packed_ws[i], scales[i], None, outs[i], True)

    # Timed
    total_calls = iters * sets
    t0 = time.perf_counter_ns()
    for it in range(total_calls):
        idx = it % sets
        torch.ops.sgl_kernel.sfc_ca_int8_linear(
            xs[idx], packed_ws[idx], scales[idx], None, outs[idx], True)
    t1 = time.perf_counter_ns()

    us = (t1 - t0) / total_calls / 1000.0
    tops = M * N * K * 2 / (us * 1e6)
    return us, tops


def main():
    os.environ.setdefault("SGLANG_SFC_FORCE_BRGEMM", "1")
    os.environ.setdefault("SGLANG_SFC_BK", "64")

    nthreads = int(os.environ.get("OMP_NUM_THREADS", "42"))
    torch.set_num_threads(nthreads)

    print(f"# SFC-CA INT8 Tuning Sweep (full path, blocked_input=True)")
    print(f"# threads={nthreads}, M={M}, iters={ITERS}, target_ws={TARGET_WS_GB:.1f}GB")
    print(f"# K_layers ∈ {KLAYERS_VALS}, kbf ∈ {KBF_VALS}")
    print()

    # Header for detailed results
    print(f"{'shape':<10s} {'K':>5s} {'N':>5s} {'klayers':>7s} {'kbf':>4s} "
          f"{'latency(us)':>11s} {'TOPS':>8s}")
    print("-" * 60)

    # Track best per shape
    best = {}  # shape_id -> (us, tops, klayers, kbf)

    for shape_id in sorted(SHAPES.keys()):
        K, N, label = SHAPES[shape_id]
        sets = calc_sets(K, N, TARGET_WS_GB)

        for klayers in KLAYERS_VALS:
            for kbf in KBF_VALS:
                # Set env vars for this config
                os.environ["SGLANG_SFC_KLAYERS"] = str(klayers)
                os.environ["SGLANG_SFC_KBF"] = str(kbf)

                us, tops = bench_full_path(K, N, sets, ITERS)
                print(f"{label:<10s} {K:>5d} {N:>5d} {klayers:>7d} {kbf:>4d} "
                      f"{us:>11.2f} {tops:>8.3f}")

                if shape_id not in best or us < best[shape_id][0]:
                    best[shape_id] = (us, tops, klayers, kbf)

    # Summary
    print()
    print("=" * 60)
    print(f"{'shape':<10s} {'K':>5s} {'N':>5s} {'best_kl':>7s} {'best_kbf':>8s} "
          f"{'latency(us)':>11s} {'TOPS':>8s}")
    print("-" * 60)
    for shape_id in sorted(best.keys()):
        K, N, label = SHAPES[shape_id]
        us, tops, kl, kbf = best[shape_id]
        print(f"{label:<10s} {K:>5d} {N:>5d} {kl:>7d} {kbf:>8d} "
              f"{us:>11.2f} {tops:>8.3f}")


if __name__ == "__main__":
    main()
