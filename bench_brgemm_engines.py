#!/usr/bin/env python3
"""Step 1 (tabula rasa): isolate the GEMM engine.

Compare oneDNN AMX brgemm (int8_scaled_mm_with_quant) vs libxsmm brgemm
(sfc_ca_int8_linear) on the *exact* per-expert INT8 GEMM shapes used by
Qwen3-235B-A22B (TP6) MoE. No model, no MoE plumbing, no SFC machinery --
just the two engines on the same logical problem C = dequant(A_u8 @ W_i8).

Per-expert shapes (TP6):
  stage1 (w13 gate+up fused):  N=512,  K=4096   (H=4096, 2*I_local=512)
  stage2 (w2  down):           N=4096, K=256    (I_local=256)

M sweep covers decode (M=1) through prefill (M up to 64 tokens/expert).
"""
import os
import time

import torch
import sgl_kernel  # noqa: F401  (registers the sgl_kernel CPU ops)

torch.manual_seed(0)

OPS = torch.ops.sgl_kernel
DT = torch.bfloat16

SHAPES = [
    ("stage1_w13", 512, 4096),   # N, K
    ("stage2_w2", 4096, 256),    # N, K
]
M_LIST = [1, 2, 4, 8, 16, 32, 64]

WARMUP = 10
ITERS = 50


def make_weight(N, K):
    w_i8 = torch.randint(-127, 127, (N, K), dtype=torch.int8)
    w_scale = (torch.rand(N, dtype=torch.float32) * 0.02 + 0.001)
    return w_i8, w_scale


def time_op(fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1e6  # us/call


def _sfc_env():
    keys = [
        "SGLANG_SFC_KLAYERS", "SGLANG_SFC_KBF", "SGLANG_SFC_ROOFLINE",
        "SGLANG_SFC_FORCE_BRGEMM", "SGLANG_SFC_I8_BF16_REDUCE",
    ]
    return " ".join(f"{k.split('SFC_')[1]}={os.environ.get(k, '0')}" for k in keys)


def bench():
    label = os.environ.get("BENCH_LABEL", "")
    print(f"=== {label} ===  [{_sfc_env()}]")
    print(f"threads={torch.get_num_threads()}  dtype={DT}")
    print(f"{'shape':<12} {'M':>4} {'K':>5} {'N':>5} "
          f"{'oneDNN_us':>10} {'libxsmm_us':>11} {'speedup':>8} {'cos':>7}")
    for name, N, K in SHAPES:
        w_i8, w_scale = make_weight(N, K)
        # oneDNN packing (done inside the op when is_vnni=False, but pre-pack
        # once to exclude packing from the timed loop).
        packed_onednn = OPS.convert_weight_packed(w_i8)
        packed_xsmm = OPS.sfc_ca_convert_weight_packed_int8(w_i8, w_scale)
        for M in M_LIST:
            A = torch.randn(M, K, dtype=DT) * 0.1

            def run_onednn():
                return OPS.int8_scaled_mm_with_quant(
                    A, packed_onednn, w_scale, None, DT, True, None)

            def run_xsmm():
                return OPS.sfc_ca_int8_linear(
                    A, packed_xsmm, w_scale, None, None, False)

            out_o = run_onednn()
            out_x = run_xsmm()
            cos = torch.nn.functional.cosine_similarity(
                out_o.float().flatten(), out_x.float().flatten(), dim=0).item()

            t_o = time_op(run_onednn)
            t_x = time_op(run_xsmm)
            print(f"{name:<12} {M:>4} {K:>5} {N:>5} "
                  f"{t_o:>10.2f} {t_x:>11.2f} {t_o/t_x:>7.2f}x {cos:>7.4f}")


if __name__ == "__main__":
    bench()
