#!/usr/bin/env python3
"""
Standalone baseline (default sglang) INT8 GEMM benchmark.

Tests the default int8_scaled_mm_with_quant kernel (AMX VNNI) at
Llama-3.1-8B TP=3 shapes. Always includes per-token quantization and
dequantization (full path: bf16→i8 quant + AMX IGEMM + i32→bf16 dequant).

Auto-calculates number of weight sets to exceed 5 GB working set per shape.

Usage examples:
  # All shapes:
  python bench_int8_baseline.py --shape 0

  # Single shape:
  python bench_int8_baseline.py --shape 3

  # Custom shape:
  python bench_int8_baseline.py --K 4096 --N 9600

Full command on GNR:
  srun --jobid=XXXXX --overlap bash -c '
    cd /path/to/sglang_sfc_ca/sglang
    source .venv/bin/activate
    export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
    export LD_PRELOAD=$PWD/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
    export OMP_NUM_THREADS=42
    export KMP_AFFINITY=granularity=fine,compact,1,0
    python bench_int8_baseline.py --shape 0
  '
"""
import argparse
import os
import time
import torch
import sgl_kernel  # noqa


# ─── Llama-3.1-8B TP=3 per-shard shapes ─────────────────────────────────────
SHAPES = {
    1: (4096, 2048, "qkv"),
    2: (4096, 4096, "o_proj"),
    3: (4096, 9600, "gate_up"),
    4: (4800, 4096, "down"),
    5: (8192, 16384, "custom"),
}

TARGET_WS_GB = 5.0  # target working set per shape (exceeds GNR L3)
DEFAULT_ITERS = 10  # iterations over the full set (effective calls = iters * sets)


def parse_args():
    p = argparse.ArgumentParser(
        description="Baseline (default sglang) INT8 GEMM benchmark")
    p.add_argument("--shape", type=int, default=0,
                   help="Shape ID: 1=qkv, 2=o_proj, 3=gate_up, 4=down, 0=all")
    p.add_argument("--K", type=int, default=None,
                   help="Custom K dim (overrides --shape)")
    p.add_argument("--N", type=int, default=None,
                   help="Custom N dim (overrides --shape)")
    p.add_argument("--M", type=int, default=1024, help="Batch size (default=1024)")
    p.add_argument("--iters", type=int, default=DEFAULT_ITERS,
                   help="Iterations over full set (effective calls = iters*sets)")
    p.add_argument("--target-gb", type=float, default=TARGET_WS_GB,
                   help="Target working set in GB (auto-calc SETS)")
    return p.parse_args()


def calc_sets(K, N, target_gb):
    """Auto-calculate number of weight sets to exceed target_gb working set."""
    bytes_per_set = N * K * 1  # int8 weight: 1 byte per element
    bytes_per_set += N * 4     # scale: float32 per channel
    target_bytes = target_gb * 1024**3
    sets = max(1, int(target_bytes / bytes_per_set) + 1)
    return sets


def make_weight_and_pack(N, K):
    """Create random INT8 weight, per-channel scale, and pack for baseline AMX."""
    w = torch.randint(-127, 127, (N, K), dtype=torch.int8)
    scale = torch.rand(N, dtype=torch.float32) * 0.01 + 0.001
    # Baseline AMX packing (VNNI-2 format with appended compensation)
    packed = torch.ops.sgl_kernel.convert_weight_packed(w)
    return packed, scale


def bench_baseline_int8(K, N, M, label, sets, iters):
    """
    Benchmark int8_scaled_mm_with_quant (baseline AMX INT8, full path).
    Includes: per-token bf16→i8 quantization + AMX IGEMM + i32→bf16 dequant.
    Effective calls = iters * sets. Returns latency in microseconds.
    """
    # Pack weight sets
    packed_ws = []
    scales = []
    for _ in range(sets):
        packed, scale = make_weight_and_pack(N, K)
        packed_ws.append(packed)
        scales.append(scale)

    # Create `sets` different activation tensors (rotate per call)
    xs = [torch.randn(M, K, dtype=torch.bfloat16) * 0.01 for _ in range(sets)]
    out_dtype = xs[0].dtype

    # Pre-allocate output buffers (one per set, recycled across iters)
    outs = [torch.empty(M, N, dtype=out_dtype) for _ in range(sets)]

    # Working set info (includes activation + weight + output)
    ws_bytes = sets * (N * K + N * 4 + M * K * 2 + M * N * 2)
    ws_gb = ws_bytes / 1024**3

    # Warmup (1 full pass over all sets)
    for i in range(sets):
        torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
            xs[i], packed_ws[i], scales[i], None, out_dtype, True, outs[i])

    # Timed loop: iters full passes over all sets
    total_calls = iters * sets
    t0 = time.perf_counter_ns()
    for it in range(total_calls):
        idx = it % sets
        torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
            xs[idx], packed_ws[idx], scales[idx], None, out_dtype, True, outs[idx])
    t1 = time.perf_counter_ns()
    us = (t1 - t0) / total_calls / 1000.0

    # Bandwidth: weight bytes dominate
    # Read: M*K*2 (bf16 act) + N*K (i8 weight) + N*4 (scale) + N*4 (comp)
    # Write: M*N*2 (bf16 output)
    bytes_io = M * K * 2 + N * K + N * 4 + N * 4 + M * N * 2
    bw_gbs = bytes_io / (us * 1000)

    # TOPS: M*N*K*2 int8 ops (MAC = 2 ops)
    tops = M * N * K * 2 / (us * 1e6)

    return us, bw_gbs, tops, ws_gb, sets


def main():
    args = parse_args()

    nthreads = int(os.environ.get("OMP_NUM_THREADS", "42"))
    torch.set_num_threads(nthreads)

    # Determine shapes to bench
    if args.K is not None and args.N is not None:
        shapes = [(args.K, args.N, f"custom_{args.K}x{args.N}")]
    elif args.shape == 0:
        shapes = [SHAPES[i] for i in sorted(SHAPES.keys())]
    else:
        shapes = [SHAPES[args.shape]]

    print(f"# Baseline INT8 GEMM Benchmark (int8_scaled_mm_with_quant)")
    print(f"# threads={nthreads}, M={args.M}")
    print(f"# iters={args.iters} (effective calls = iters × sets per shape), target_ws={args.target_gb:.1f}GB")
    print(f"# Full path: bf16→i8 per-token quant + AMX IGEMM + i32→bf16 dequant")
    print()
    print(f"{'label':<16s} {'K':>5s} {'N':>5s} {'sets':>5s} "
          f"{'WS(GB)':>7s} {'latency(us)':>11s} {'BW(GB/s)':>9s} {'TOPS':>8s}")
    print("-" * 80)

    for K, N, label in shapes:
        sets = calc_sets(K, N, args.target_gb)
        us, bw, tops, ws_gb, _ = bench_baseline_int8(
            K, N, args.M, label, sets, args.iters)
        print(f"{label:<16s} {K:>5d} {N:>5d} {sets:>5d} "
              f"{ws_gb:>7.2f} {us:>11.2f} {bw:>9.1f} {tops:>8.3f}")

    print()
    print(f"# TOPS = 2*M*N*K / latency  [INT8 MACs, tera-ops/sec]")
    print(f"# BW = (M*K*2 + N*K + N*8 + M*N*2) / latency  [bf16 act + i8 weight + output]")


if __name__ == "__main__":
    main()
