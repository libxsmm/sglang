#!/usr/bin/env python3
"""Standalone CPU GEMM microbenchmark for sglang backends.

Exercises three BF16/FP16 CPU linear paths:

  sfc_ca   — LIBXSMM BRGEMM  (sfc_ca_linear / sfc_ca_convert_weight_packed)
  amx      — sglang default  (weight_packed_linear / convert_weight_packed)
  f_linear — torch.nn.functional.linear  (PyTorch: aten::mm)

Backend notes
-------------
  sfc_ca   — LIBXSMM JIT'd AMX-BF16 BRGEMM with SFC tiling.  K is split into
             K_layers (wave-level parallelism) × brcount BRGEMM calls per layer.
             Plan is selected by a roofline/kNN predictor, then cached.
             Set SGLANG_SFC_KBF / SGLANG_SFC_KLAYERS to override the predictor.
             K_layers, kbf (block factor predicted by the model), and brcount
             (= ceil(Kb_per_layer / kbf), the LIBXSMM batch-reduce count) are
             printed to stderr on first dispatch
             via SGLANG_SFC_VERBOSE=1 (enabled automatically in this script).

  amx      — PyTorch cpublas::brgemm wrapper (oneDNN AMX tile primitive) for
             M > 4, hand-written AVX-512 _mm512_dpbf16_ps tinygemm for M ≤ 4.
             Weight in VNNI-blocked [K/2, N, 2] layout.

  f_linear — torch.nn.functional.linear → aten::mm → cpublas::gemm → MKL
             cblas_gemm_bf16bf16f32 (MKL 2021+ supports native BF16 CBLAS).
             NOTE: this is NOT the oneDNN matmul primitive.  oneDNN matmul
             only fires when tensors are in MKLDNN blocked layout
             (.to_mkldnn()), which F.linear does not use.

Methodology
-----------
- All weights are pre-packed before timing; packing is NOT benchmarked.
- n_sets matrices are pre-allocated so that
      (A + B_packed + C) × n_sets  ≥  --min-footprint-gb
  ensuring round-robin access evicts L3 cache between iterations.
- The hot loop cycles through sets in round-robin order:
      iter 0: set 0, set 1, ..., set n_sets-1
      iter 1: set 0, set 1, ...
  Total calls = n_iters × n_sets.
- Warmup rounds (default n_warmup=3, i.e. n_sets×3 calls) pre-compile JIT
  kernels and warm dispatch caches before timing starts.
- Output tensors are stored in the C_sets list (n_sets slots), so
  exactly n_sets C tensors are live at all times — matching the
  declared working-set budget.

Metrics reported
----------------
  TFLOPS        = 2·M·N·K  × total_calls / elapsed_s
  Effective GB/s = (M·K + N·K + M·N) × elem_bytes × total_calls / elapsed_s

Correctness check  (--check-correctness)
-----------------------------------------
  Generates a separate (A_chk, W_chk) pair (not in the n_sets working set),
  computes the reference in fp32 via F.linear, runs the backend, then prints:
    • Max absolute error  (inf-norm of (output - ref))
    • Avg absolute error  (L1 / numel)
    • Relative error      (inf-norm(output-ref) / inf-norm(ref))
    • Frobenius norms of ref and output (libxsmm-style sanity check)

Alignment constraints for amx / sfc_ca
---------------------------------------
  N % 16 == 0  (TILE_N = 16)
  K % 32 == 0  (TILE_K = 32)

Usage examples
--------------
  # Decode — bandwidth-bound (M=1):
  OMP_NUM_THREADS=60 python benchmark/bench_cpu_gemm.py \\
      --M 1 --N 4096 --K 4096 --backend amx

  OMP_NUM_THREADS=60 python benchmark/bench_cpu_gemm.py \\
      --M 1 --N 4096 --K 4096 --backend sfc_ca

  # Prefill — compute-bound (M=1024):
  OMP_NUM_THREADS=60 python benchmark/bench_cpu_gemm.py \\
      --M 1024 --N 4096 --K 4096 --backend sfc_ca --n-iters 50

  # Correctness check:
  OMP_NUM_THREADS=60 python benchmark/bench_cpu_gemm.py \\
      --M 16 --N 4096 --K 4096 --backend sfc_ca --check-correctness

  # Sweep all three backends:
  for b in sfc_ca amx f_linear; do
    OMP_NUM_THREADS=60 python benchmark/bench_cpu_gemm.py \\
        --M 1 --N 14336 --K 4096 --backend $b
  done
"""

import argparse
import math
import os
import sys
import time
import warnings

import torch
import torch.nn.functional as F

DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16}


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CPU GEMM microbenchmark (sfc_ca / amx / f_linear)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--M", type=int, default=1, help="Batch / sequence length")
    p.add_argument("--N", type=int, default=4096, help="Output features (rows of weight)")
    p.add_argument("--K", type=int, default=4096, help="Input features (cols of weight)")
    p.add_argument(
        "--backend",
        choices=["sfc_ca", "amx", "f_linear"],
        default="amx",
        help="GEMM backend",
    )
    p.add_argument(
        "--dtype",
        choices=["bf16", "fp16"],
        default="bf16",
        help="Activation and weight dtype",
    )
    p.add_argument(
        "--n-iters",
        type=int,
        default=100,
        help="Number of timed rounds (each round = n_sets calls)",
    )
    p.add_argument(
        "--n-warmup",
        type=int,
        default=3,
        help="Number of warmup rounds (each = n_sets calls); triggers JIT / dispatch caches",
    )
    p.add_argument(
        "--min-footprint-gb",
        type=float,
        default=5.0,
        help="Minimum (A + B_packed + C) × n_sets working-set size in GiB",
    )
    p.add_argument(
        "--check-correctness",
        action="store_true",
        default=False,
        help=(
            "Run a correctness check before benchmarking: "
            "compare backend output against fp32 F.linear reference and print "
            "max/avg absolute error and relative error (libxsmm-style)."
        ),
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------


def _import_sgl_kernel() -> bool:
    try:
        import sgl_kernel  # noqa: F401 — side-effect: registers torch.ops.sgl_kernel.*

        return True
    except ImportError:
        return False


def build_backend(backend: str, dtype: torch.dtype):
    """
    Returns (pack_fn, gemm_fn) where
      pack_fn(W: Tensor[N, K])           -> packed_W
      gemm_fn(A: Tensor[M, K], packed_W) -> Tensor[M, N]

    All weight packing happens outside the benchmark loop.

    For sfc_ca, SGLANG_SFC_VERBOSE=1 is set in os.environ *before* the first
    dispatch so that GemmPlanCache prints K_layers, kbf (block factor), and
    brcount to stderr when it creates the plan on the first warmup call.  This is
    zero-overhead after the first call — the plan is cached and the verbose
    branch is never entered again.
    """
    if backend == "f_linear":
        # F.linear → aten::mm → cpublas::gemm<BF16> → MKL cblas_gemm_bf16bf16f32.
        # NOT oneDNN matmul (that fires only for .to_mkldnn() tensors).
        return (lambda W: W.contiguous().clone(), lambda A, W: F.linear(A, W))

    if not _import_sgl_kernel():
        sys.exit(
            "ERROR: cannot import sgl_kernel.\n"
            "Build it with:\n"
            "  cd sgl-kernel && "
            "LIBXSMM_ROOT=/path/to/libxsmm pip install -e . --no-build-isolation"
        )

    if backend == "sfc_ca":
        # Enable verbose plan dump so K_layers / kbf appear on first dispatch.
        os.environ.setdefault("SGLANG_SFC_VERBOSE", "1")

        def pack(W: torch.Tensor) -> torch.Tensor:
            return torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(W.contiguous())

        def gemm(A: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
            return torch.ops.sgl_kernel.sfc_ca_linear(A, W, None)

        return pack, gemm

    # backend == "amx"
    def pack(W: torch.Tensor) -> torch.Tensor:
        # [N, K] BF16 → VNNI-blocked layout [K/2, N, 2]
        return torch.ops.sgl_kernel.convert_weight_packed(W.contiguous())

    def gemm(A: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        # is_vnni=True: weight already packed, skip in-kernel re-packing
        return torch.ops.sgl_kernel.weight_packed_linear(A, W, None, True)

    return pack, gemm


# ---------------------------------------------------------------------------
# Correctness check
# ---------------------------------------------------------------------------


def run_correctness_check(backend: str, pack_fn, gemm_fn, M: int, N: int, K: int,
                           dtype: torch.dtype) -> None:
    """
    Generate a fresh (A_chk, W_chk) pair (not part of the n_sets working set),
    compute a fp32 reference via F.linear, run the backend, and print
    libxsmm-style error norms.
    """
    sep = "─" * 60
    print(sep)
    print("  Correctness check")
    print(sep)

    torch.manual_seed(42)
    A_chk = torch.randn(M, K, dtype=dtype)
    W_chk_orig = torch.randn(N, K, dtype=dtype)

    # fp32 reference (upcasted; this is ground-truth for the reduced-precision kernel)
    ref = F.linear(A_chk.float(), W_chk_orig.float()).to(dtype)

    # backend output
    W_packed = pack_fn(W_chk_orig.clone())
    out = gemm_fn(A_chk, W_packed)

    # Error norms (computed in fp32 to avoid saturation)
    ref_f = ref.float()
    out_f = out.float()
    diff = (out_f - ref_f).abs()

    max_abs_err = diff.max().item()
    avg_abs_err = diff.mean().item()
    ref_inf_norm = ref_f.abs().max().item()
    out_inf_norm = out_f.abs().max().item()
    ref_frob = ref_f.norm().item()
    out_frob = out_f.norm().item()
    rel_err = max_abs_err / (ref_inf_norm + 1e-8)

    status = "PASS" if rel_err < 0.05 else "FAIL (rel_err >= 5%)"
    print(f"  Backend         : {backend}")
    print(f"  Shape           : A[{M},{K}] × W[{K},{N}] → C[{M},{N}]  ({dtype})")
    print(f"  Max abs error   : {max_abs_err:.6e}  ({status})")
    print(f"  Avg abs error   : {avg_abs_err:.6e}")
    print(f"  Relative error  : {rel_err:.6e}  (inf-norm(diff) / inf-norm(ref))")
    print(f"  Frobenius norms : ref={ref_frob:.4f}  out={out_frob:.4f}")
    print(f"  Inf-norms       : ref={ref_inf_norm:.4f}  out={out_inf_norm:.4f}")
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    M, N, K = args.M, args.N, args.K
    dtype = DTYPE_MAP[args.dtype]
    elem_bytes = 2  # BF16 and FP16 are both 2 bytes

    # ------------------------------------------------------------------ #
    # Alignment checks (AMX / SFC-CA require N % 16, K % 32)             #
    # ------------------------------------------------------------------ #
    if args.backend in ("amx", "sfc_ca"):
        if N % 16 != 0:
            warnings.warn(
                f"N={N} is not a multiple of 16 (TILE_N); "
                "the AMX/SFC-CA path may fall back or raise an error."
            )
        if K % 32 != 0:
            warnings.warn(
                f"K={K} is not a multiple of 32 (TILE_K); "
                "the AMX/SFC-CA path may fall back or raise an error."
            )

    # ------------------------------------------------------------------ #
    # Compute n_sets so that (A + B_packed + C) × n_sets ≥ footprint_gb  #
    # ------------------------------------------------------------------ #
    bytes_per_set = (M * K + N * K + M * N) * elem_bytes
    n_sets = max(1, math.ceil(args.min_footprint_gb * (1 << 30) / bytes_per_set))
    actual_gb = bytes_per_set * n_sets / (1 << 30)

    total_calls = n_sets * args.n_iters
    flops_per_call = 2 * M * N * K
    # Effective bytes per call: read A + read B_packed + write C
    bytes_per_call = bytes_per_set  # == (M*K + N*K + M*N) * elem_bytes

    sep = "─" * 60
    print(sep)
    print(f"  Shape           : A[{M},{K}] × B[{K},{N}] → C[{M},{N}]  ({args.dtype})")
    print(f"  Backend         : {args.backend}")
    if args.backend == "f_linear":
        print(f"  Dispatch path   : aten::mm → cpublas::gemm<BF16> → MKL cblas_gemm_bf16bf16f32")
        print(f"                    (NOT oneDNN matmul; oneDNN fires only for .to_mkldnn() tensors)")
    elif args.backend == "amx":
        thr = "M>4" if M > 4 else "M≤4"
        path = "at::native::cpublas::brgemm (oneDNN AMX tile)" if M > 4 else "tinygemm AVX-512 _mm512_dpbf16_ps"
        print(f"                    ({thr} → {path})")
    elif args.backend == "sfc_ca":
        print(f"                    (LIBXSMM BRGEMM; K_layers / kbf / brcount printed to stderr on first dispatch)")
    print(f"  n_sets          : {n_sets}  (working set {actual_gb:.2f} GiB)")
    print(f"  Warmup rounds   : {args.n_warmup}  ({n_sets * args.n_warmup} calls)")
    print(f"  Timed rounds    : {args.n_iters}  ({total_calls} calls)")
    print(f"  OMP_NUM_THREADS : {os.environ.get('OMP_NUM_THREADS', '(unset — uses all cores)')}")
    print(sep)

    pack_fn, gemm_fn = build_backend(args.backend, dtype)

    # ------------------------------------------------------------------ #
    # Optional correctness check (before pre-allocating n_sets matrices)  #
    # ------------------------------------------------------------------ #
    if args.check_correctness:
        # Pack a throwaway weight to trigger any first-call JIT overhead
        # (e.g. LIBXSMM kernel compilation) before running the check.
        _warmup_W = pack_fn(torch.randn(N, K, dtype=dtype))
        _warmup_A = torch.randn(M, K, dtype=dtype)
        gemm_fn(_warmup_A, _warmup_W)  # first-call JIT
        run_correctness_check(args.backend, pack_fn, gemm_fn, M, N, K, dtype)

    # ------------------------------------------------------------------ #
    # Pre-allocate and pack                                               #
    # ------------------------------------------------------------------ #
    print("Pre-allocating and packing ...", end="", flush=True)

    # Activation inputs: [M, K] per set
    A_sets: list[torch.Tensor] = [torch.randn(M, K, dtype=dtype) for _ in range(n_sets)]

    # Packed weights: layout depends on backend
    W_sets: list[torch.Tensor] = [
        pack_fn(torch.randn(N, K, dtype=dtype)) for _ in range(n_sets)
    ]

    # Pre-allocated output slots.
    # During the hot loop, C_sets[i] is overwritten with the result of each call.
    # At any point exactly n_sets C tensors are alive, matching the working-set budget.
    C_sets: list[torch.Tensor] = [torch.empty(M, N, dtype=dtype) for _ in range(n_sets)]

    # Page-touch all arrays to avoid page-fault overhead in the hot loop.
    for i in range(n_sets):
        A_sets[i].fill_(0.01)
        C_sets[i].zero_()

    print(f" done  ({n_sets} sets, {actual_gb:.2f} GiB total)", flush=True)

    # ------------------------------------------------------------------ #
    # Warmup — fires LIBXSMM JIT compilations, warms dispatch caches.    #
    # For sfc_ca, the first call also prints K_layers/kbf/brcount via VERBOSE.  #
    # ------------------------------------------------------------------ #
    print(
        f"Warming up ({args.n_warmup} rounds = {n_sets * args.n_warmup} calls) ...",
        end="",
        flush=True,
    )
    for _ in range(args.n_warmup):
        for i in range(n_sets):
            C_sets[i] = gemm_fn(A_sets[i], W_sets[i])
    print(" done", flush=True)

    # After warmup, disable verbose for sfc_ca so the hot loop is silent.
    if args.backend == "sfc_ca":
        os.environ["SGLANG_SFC_VERBOSE"] = "0"

    # ------------------------------------------------------------------ #
    # Timed run                                                           #
    # ------------------------------------------------------------------ #
    print(
        f"Benchmarking ({args.n_iters} rounds = {total_calls} calls) ...",
        end="",
        flush=True,
    )
    t0 = time.perf_counter()
    for _ in range(args.n_iters):
        for i in range(n_sets):
            C_sets[i] = gemm_fn(A_sets[i], W_sets[i])
    t1 = time.perf_counter()
    print(" done", flush=True)

    # Prevent dead-store elimination (CPython never elides, but be explicit).
    _ = C_sets[0].ravel()[0].item()

    # ------------------------------------------------------------------ #
    # Report                                                              #
    # ------------------------------------------------------------------ #
    elapsed_s = t1 - t0
    us_per_call = elapsed_s / total_calls * 1_000_000
    tflops = flops_per_call * total_calls / elapsed_s / 1e12
    gbs = bytes_per_call * total_calls / elapsed_s / 1e9

    print()
    print(sep)
    print(f"  Total time      : {elapsed_s * 1e3:>10.2f} ms  ({total_calls} calls)")
    print(f"  Latency / call  : {us_per_call:>10.2f} µs")
    print(f"  TFLOPS          : {tflops:>10.3f}")
    print(f"  Effective GB/s  : {gbs:>10.2f}")
    print(sep)
    print(f"  [FLOPs formula]  2 × {M} × {N} × {K} = {flops_per_call:.3e}")
    print(
        f"  [Bytes formula]  (M·K + N·K + M·N) × {elem_bytes} = {bytes_per_call:.3e}  "
        "(read A + read B + write C)"
    )
    print(sep)


if __name__ == "__main__":
    main()
