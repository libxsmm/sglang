#!/usr/bin/env python3
"""
Standalone SFC-CA INT8 GEMM benchmark.

Tests ONLY the sfc_ca_int8_linear kernel at Llama-3.1-8B TP=3 shapes.
Auto-calculates number of weight sets to exceed 5 GB working set per shape.

Modes:
  default    : Full path (bf16→u8 quant + AMX IGEMM + i32→bf16 dequant)
  --gemm-only: Pure u8 × s8 → i32 GEMM only (no quant, no dequant)

Usage examples:
  # Shape 1 (qkv), default KBF=1, K_layers=1:
  python bench_int8_sfc_ca.py --shape 1

  # Shape 3 (gate_up), sweep KBF:
  python bench_int8_sfc_ca.py --shape 3 --kbf 2 --klayers 1

  # All shapes, GEMM-only (no quant/dequant), report TOPS:
  python bench_int8_sfc_ca.py --shape 0 --kbf 1 --klayers 1 --gemm-only

  # Custom shape:
  python bench_int8_sfc_ca.py --K 4096 --N 9600 --kbf 1 --klayers 1

Full command on GNR:
  srun --jobid=XXXXX --overlap bash -c '
    cd /path/to/sglang_sfc_ca/sglang
    source .venv/bin/activate
    export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
    export LD_PRELOAD=$PWD/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
    export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
    export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
    export OMP_NUM_THREADS=42
    export KMP_AFFINITY=granularity=fine,compact,1,0
    python bench_int8_sfc_ca.py --shape 0 --kbf 1 --klayers 1 --gemm-only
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
DEFAULT_WARMUP = 2


def parse_args():
    p = argparse.ArgumentParser(description="SFC-CA INT8 GEMM standalone bench")
    p.add_argument("--shape", type=int, default=0,
                   help="Shape ID: 1=qkv, 2=o_proj, 3=gate_up, 4=down, 0=all")
    p.add_argument("--K", type=int, default=None, help="Custom K dim (overrides --shape)")
    p.add_argument("--N", type=int, default=None, help="Custom N dim (overrides --shape)")
    p.add_argument("--M", type=int, default=1024, help="Batch size (default=1024)")
    p.add_argument("--kbf", type=int, default=None,
                   help="K blocking factor (env SGLANG_SFC_KBF override)")
    p.add_argument("--klayers", type=int, default=None,
                   help="K_layers (env SGLANG_SFC_KLAYERS override)")
    p.add_argument("--iters", type=int, default=DEFAULT_ITERS,
                   help="Iterations over full set (effective calls = iters*sets)")
    p.add_argument("--target-gb", type=float, default=TARGET_WS_GB,
                   help="Target working set in GB (auto-calc SETS)")
    p.add_argument("--gemm-only", action="store_true",
                   help="Benchmark pure u8×s8→i32 GEMM only (no quant/dequant)")
    p.add_argument("--blocked-input", action="store_true",
                   help="Quantize activations into blocked layout [Mb,Kb,bm,bk] "
                        "(requires M %% 32 == 0)")
    p.add_argument("--check", action="store_true",
                   help="Run correctness check on set 0 after warmup "
                        "(libxsmm-style norm comparison)")
    return p.parse_args()


def calc_sets(K, N, target_gb):
    """Auto-calculate number of weight sets to exceed target_gb working set."""
    bytes_per_set = N * K * 1  # int8 weight: 1 byte per element
    bytes_per_set += N * 4     # scale: float32 per channel
    target_bytes = target_gb * 1024**3
    sets = max(1, int(target_bytes / bytes_per_set) + 1)
    return sets


def make_weight(N, K):
    """Create random INT8 weight + per-channel scale."""
    w = torch.randint(-127, 127, (N, K), dtype=torch.int8)
    scale = torch.rand(N, dtype=torch.float32) * 0.01 + 0.001
    return w, scale


def check_norms(ref, test, label=""):
    """
    libxsmm-style norm comparison.
    Reports L2/Linf of ref, test, diff, and relative errors.
    Returns True if relative L2 error < 1e-2 (INT8 quant has limited precision).
    """
    ref_f = ref.float().flatten()
    test_f = test.float().flatten()
    diff = test_f - ref_f

    l2_ref = ref_f.norm(2).item()
    l2_test = test_f.norm(2).item()
    l2_diff = diff.norm(2).item()
    linf_diff = diff.abs().max().item()
    linf_ref = ref_f.abs().max().item()

    rel_l2 = l2_diff / l2_ref if l2_ref > 0 else float('inf')
    rel_linf = linf_diff / linf_ref if linf_ref > 0 else float('inf')

    status = "PASS" if rel_l2 < 1e-2 else "FAIL"
    print(f"  [{status}] {label}")
    print(f"    L2  ref={l2_ref:.6e}  test={l2_test:.6e}  "
          f"diff={l2_diff:.6e}  rel={rel_l2:.6e}")
    print(f"    Linf ref={linf_ref:.6e}  diff={linf_diff:.6e}  "
          f"rel={rel_linf:.6e}")
    return rel_l2 < 1e-2


def bench_sfc_ca_int8(K, N, M, label, sets, iters, blocked_input=False, check=False):
    """
    Benchmark sfc_ca_int8_linear with `sets` weight banks.
    Effective calls = iters * sets. Returns latency in microseconds.
    """
    # Pack weight sets
    packed_ws = []
    scales = []
    raw_w0 = None
    for i in range(sets):
        w, scale = make_weight(N, K)
        if i == 0 and check:
            raw_w0 = w  # keep raw weight for correctness check
        packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed_int8(w, scale)
        packed_ws.append(packed)
        scales.append(scale)

    # Create `sets` different activation tensors (rotate per call)
    xs = [torch.randn(M, K, dtype=torch.bfloat16) * 0.01 for _ in range(sets)]

    # Pre-allocate output buffers (one per set, recycled across iters)
    outs = [torch.empty(M, N, dtype=torch.bfloat16) for _ in range(sets)]

    # Working set info (includes activation + weight + output)
    ws_bytes = sets * (N * K + N * 4 + M * K * 2 + M * N * 2)
    ws_gb = ws_bytes / 1024**3

    # Warmup (1 full pass over all sets)
    for i in range(sets):
        torch.ops.sgl_kernel.sfc_ca_int8_linear(
            xs[i], packed_ws[i], scales[i], None, outs[i], blocked_input)

    # Correctness check on set 0 after warmup
    if check and raw_w0 is not None:
        # Reference: float32 matmul with per-channel dequant
        # sfc_ca_int8_linear does: quant(x_bf16)->u8, IGEMM(u8,s8)->i32,
        #   dequant: (i32 - comp) * act_scale * w_scale -> bf16
        # Approximate reference: x_f32 @ w_f32.T * w_scale (ignoring quant error)
        ref = (xs[0].float() @ raw_w0.float().T) * scales[0].unsqueeze(0)
        check_norms(ref.bfloat16(), outs[0], label=label)

    # Timed loop: iters full passes over all sets
    total_calls = iters * sets
    t0 = time.perf_counter_ns()
    for it in range(total_calls):
        idx = it % sets
        torch.ops.sgl_kernel.sfc_ca_int8_linear(
            xs[idx], packed_ws[idx], scales[idx], None, outs[idx], blocked_input)
    t1 = time.perf_counter_ns()
    us = (t1 - t0) / total_calls / 1000.0

    # Bandwidth: weight bytes dominate for M=1
    # Read: M*K*2 (bf16 act) + N*K (i8 weight) + N*4 (scale) + N*4 (comp)
    # Write: M*N*2 (bf16 output)
    bytes_io = M * K * 2 + N * K + N * 4 + N * 4 + M * N * 2
    bw_gbs = bytes_io / (us * 1000)

    # GOPS: M*N*K*2 int8 ops (MAC = 2 ops)
    gops = M * N * K * 2 / (us * 1000)

    return us, bw_gbs, gops, ws_gb, sets


def bench_sfc_ca_int8_gemm_only(K, N, M, label, sets, iters, blocked_input=False, check=False):
    """
    Benchmark sfc_ca_int8_gemm_only: pure u8 × s8 → i32 (no quant, no dequant).
    Input activation is pre-created as uint8.
    Effective calls = iters * sets. Returns latency in microseconds.
    """
    packed_ws = []
    scales = []
    raw_w0 = None
    for i in range(sets):
        w, scale = make_weight(N, K)
        if i == 0 and check:
            raw_w0 = w
        packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed_int8(w, scale)
        packed_ws.append(packed)
        scales.append(scale)

    # Pre-quantized uint8 activations (one per set, rotate per call)
    bm, bk = 32, 64  # SFC_BM_I8, SFC_BK_I8
    if blocked_input:
        Mb, Kb = M // bm, K // bk
        xs_u8 = [torch.randint(0, 255, (Mb, Kb, bm, bk), dtype=torch.uint8)
                 for _ in range(sets)]
    else:
        xs_u8 = [torch.randint(0, 255, (M, K), dtype=torch.uint8) for _ in range(sets)]

    # Pre-allocate output buffers (one per set, int32)
    outs = [torch.empty(M, N, dtype=torch.int32) for _ in range(sets)]

    # Working set info (includes activation + weight + output)
    ws_bytes = sets * (N * K + N * 4 + M * K * 1 + M * N * 4)
    ws_gb = ws_bytes / 1024**3

    # Warmup (1 full pass over all sets)
    for i in range(sets):
        torch.ops.sgl_kernel.sfc_ca_int8_gemm_only(
            xs_u8[i], packed_ws[i], scales[i], outs[i], blocked_input)

    # Correctness check on set 0 after warmup
    if check and raw_w0 is not None:
        # Reference: raw integer matmul u8(unsigned) × s8(signed) → i32
        # gemm_only does NOT subtract compensation — it's the raw AMX u8×s8.
        # Unblock: [Mb,Kb,bm,bk] → permute → [Mb,bm,Kb,bk] → reshape [M,K]
        if blocked_input:
            x0_flat = xs_u8[0].permute(0, 2, 1, 3).contiguous().reshape(M, K)
        else:
            x0_flat = xs_u8[0]
        ref = x0_flat.to(torch.int32) @ raw_w0.to(torch.int32).T
        check_norms(ref, outs[0], label=f"{label} (gemm-only)")

    # Timed loop: iters full passes over all sets
    total_calls = iters * sets
    t0 = time.perf_counter_ns()
    for it in range(total_calls):
        idx = it % sets
        torch.ops.sgl_kernel.sfc_ca_int8_gemm_only(
            xs_u8[idx], packed_ws[idx], scales[idx], outs[idx], blocked_input)
    t1 = time.perf_counter_ns()
    us = (t1 - t0) / total_calls / 1000.0

    # Bandwidth: weight bytes dominate
    # Read: M*K (u8 act) + N*K (i8 weight)
    # Write: M*N*4 (i32 output)
    bytes_io = M * K * 1 + N * K * 1 + M * N * 4
    bw_gbs = bytes_io / (us * 1000)

    # TOPS: M*N*K*2 int8 ops (MAC = 2 ops)
    tops = M * N * K * 2 / (us * 1e6)  # TOPS = ops / (us * 1e6)

    return us, bw_gbs, tops, ws_gb, sets


def main():
    args = parse_args()

    # Apply KBF / K_layers via env vars (kernel reads them)
    if args.kbf is not None:
        os.environ["SGLANG_SFC_KBF"] = str(args.kbf)
    if args.klayers is not None:
        os.environ["SGLANG_SFC_KLAYERS"] = str(args.klayers)
    # Force BRGEMM path
    os.environ.setdefault("SGLANG_SFC_FORCE_BRGEMM", "1")
    os.environ.setdefault("SGLANG_SFC_BK", "64")

    nthreads = int(os.environ.get("OMP_NUM_THREADS", "42"))
    torch.set_num_threads(nthreads)

    kbf = int(os.environ.get("SGLANG_SFC_KBF", "1"))
    klayers = int(os.environ.get("SGLANG_SFC_KLAYERS", "1"))

    # Determine shapes to bench
    if args.K is not None and args.N is not None:
        shapes = [(args.K, args.N, f"custom_{args.K}x{args.N}")]
    elif args.shape == 0:
        shapes = [SHAPES[i] for i in sorted(SHAPES.keys())]
    else:
        shapes = [SHAPES[args.shape]]

    if args.gemm_only:
        print(f"# SFC-CA INT8 GEMM-Only Benchmark (u8 × s8 → i32, no quant/dequant)")
        print(f"# threads={nthreads}, M={args.M}, KBF={kbf}, K_layers={klayers}")
        print(f"# iters={args.iters} (effective calls = iters × sets per shape), target_ws={args.target_gb:.1f}GB")
        print(f"# Measures ONLY: AMX BRGEMM + SFC-CA traversal + K-layer reduction (int32)")
        print()
        print(f"{'label':<16s} {'K':>5s} {'N':>5s} {'sets':>5s} "
              f"{'WS(GB)':>7s} {'latency(us)':>11s} {'BW(GB/s)':>9s} {'TOPS':>8s}")
        print("-" * 80)

        for K, N, label in shapes:
            sets = calc_sets(K, N, args.target_gb)
            us, bw, tops, ws_gb, _ = bench_sfc_ca_int8_gemm_only(
                K, N, args.M, label, sets, args.iters, args.blocked_input,
                args.check)
            print(f"{label:<16s} {K:>5d} {N:>5d} {sets:>5d} "
                  f"{ws_gb:>7.2f} {us:>11.2f} {bw:>9.1f} {tops:>8.3f}")

        print()
        print(f"# TOPS = 2*M*N*K / latency  [INT8 MACs, tera-ops/sec]")
        print(f"# BW = (M*K + N*K + M*N*4) / latency  [act u8 + weight i8 + output i32]")
    else:
        print(f"# SFC-CA INT8 GEMM Benchmark (full path: quant + GEMM + dequant)")
        print(f"# threads={nthreads}, M={args.M}, KBF={kbf}, K_layers={klayers}")
        print(f"# iters={args.iters} (effective calls = iters × sets per shape), target_ws={args.target_gb:.1f}GB")
        print(f"# Measures: bf16→u8 quant + AMX IGEMM + i32→bf16 dequant")
        print()
        print(f"{'label':<16s} {'K':>5s} {'N':>5s} {'sets':>5s} "
              f"{'WS(GB)':>7s} {'latency(us)':>11s} {'BW(GB/s)':>9s} {'TOPS':>8s}")
        print("-" * 80)

        for K, N, label in shapes:
            sets = calc_sets(K, N, args.target_gb)
            us, bw, gops, ws_gb, _ = bench_sfc_ca_int8(
                K, N, args.M, label, sets, args.iters, args.blocked_input,
                args.check)
            tops = gops / 1000.0  # GOPS → TOPS
            print(f"{label:<16s} {K:>5d} {N:>5d} {sets:>5d} "
                  f"{ws_gb:>7.2f} {us:>11.2f} {bw:>9.1f} {tops:>8.3f}")

        print()
        print(f"# TOPS = 2*M*N*K / latency  [INT8 MACs, tera-ops/sec]")
        print(f"# BW = (M*K*2 + N*K + N*8 + M*N*2) / latency  [bf16 act + i8 weight + output]")


if __name__ == "__main__":
    main()
