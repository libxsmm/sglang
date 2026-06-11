#!/usr/bin/env python3
"""Step 5: real per-expert INT8 MoE — libxsmm (sfc_ca) vs oneDNN (AMX).

Confirms whether the engine result from the bare-GEMM ladder survives the full
MoE plumbing (token-sort, per-expert block scheduling, silu+mul, weighted
scatter-add). Drives the *exact* two ops the model dispatches:

  oneDNN/AMX : torch.ops.sgl_kernel.fused_experts_cpu(...)  (INT8_W8A8, is_vnni)
  libxsmm    : torch.ops.sgl_kernel.sfc_ca_int8_fused_experts(...)

Both consume the SAME random int8 weights, so cosine similarity is meaningful.

Qwen3-235B-A22B (TP6) MoE geometry:
  H=4096, I_local=256, 2*I_local=512, E=128, topk=8.
M sweep = total tokens in the batch (decode M=1 .. prefill M=512).
"""
import os
import time

import torch
import sgl_kernel  # noqa: F401  (registers the sgl_kernel CPU ops)

torch.manual_seed(0)

OPS = torch.ops.sgl_kernel
DT = torch.bfloat16

H = 4096
I = 256          # I_local for TP6
TWO_I = 2 * I    # 512
E = 128
TOPK = 8

M_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
_mlist_env = os.environ.get("SGLANG_MOE_BENCH_MLIST", "")
if _mlist_env:
    M_LIST = [int(x) for x in _mlist_env.split(",") if x.strip()]
WARMUP = 5
ITERS = 20

INT8_W8A8 = 1  # CPUQuantMethod.INT8_W8A8


def make_experts():
    # Shared random int8 weights + per-channel float scales.
    w13 = torch.randint(-127, 127, (E, TWO_I, H), dtype=torch.int8)
    w2 = torch.randint(-127, 127, (E, H, I), dtype=torch.int8)
    w13_scale = torch.rand(E, TWO_I, 1, dtype=torch.float32) * 0.02 + 0.001
    w2_scale = torch.rand(E, H, 1, dtype=torch.float32) * 0.02 + 0.001
    return w13, w2, w13_scale, w2_scale


def pack_onednn(w13, w2):
    return OPS.convert_weight_packed(w13), OPS.convert_weight_packed(w2)


def pack_sfc(w13, w2, w13_scale, w2_scale):
    w13_packed, w2_packed, w13_sc, w2_sc = [], [], [], []
    for e in range(E):
        w13_packed.append(
            OPS.sfc_ca_convert_weight_packed_int8(
                w13[e].contiguous(), w13_scale[e].contiguous()))
        w2_packed.append(
            OPS.sfc_ca_convert_weight_packed_int8(
                w2[e].contiguous(), w2_scale[e].contiguous()))
        w13_sc.append(w13_scale[e].view(-1).contiguous())
        w2_sc.append(w2_scale[e].view(-1).contiguous())
    return w13_packed, w2_packed, w13_sc, w2_sc


def make_routing(M):
    # topk distinct experts per token, uniform random weights.
    topk_ids = torch.stack([torch.randperm(E)[:TOPK] for _ in range(M)]).int()
    topk_weights = torch.rand(M, TOPK, dtype=torch.float32)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    return topk_weights, topk_ids


def time_op(fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1e6  # us/call


def _sfc_env():
    keys = ["SGLANG_SFC_KLAYERS", "SGLANG_SFC_KBF", "SGLANG_SFC_ROOFLINE",
            "SGLANG_SFC_FORCE_BRGEMM", "SGLANG_SFC_I8_BF16_REDUCE"]
    return " ".join(f"{k.split('SFC_')[1]}={os.environ.get(k, '0')}" for k in keys)


def bench():
    label = os.environ.get("BENCH_LABEL", "")
    print(f"=== {label} ===  [{_sfc_env()}]")
    print(f"threads={torch.get_num_threads()}  H={H} I={I} E={E} topk={TOPK}")

    w13, w2, w13_scale, w2_scale = make_experts()
    p13_o, p2_o = pack_onednn(w13.clone(), w2.clone())
    p13_x, p2_x, sc13_x, sc2_x = pack_sfc(w13, w2, w13_scale, w2_scale)

    print(f"{'M':>5} {'oneDNN_us':>10} {'libxsmm_us':>11} {'speedup':>8} {'cos':>7}")
    for M in M_LIST:
        x = (torch.randn(M, H, dtype=DT) * 0.1)
        topk_weights, topk_ids = make_routing(M)

        def run_onednn():
            return OPS.fused_experts_cpu(
                x, p13_o, p2_o, topk_weights, topk_ids,
                False, INT8_W8A8, w13_scale, w2_scale,
                None, None, None, True)

        def run_xsmm():
            return OPS.sfc_ca_int8_fused_experts(
                x, p13_x, p2_x, sc13_x, sc2_x,
                topk_weights, topk_ids, 0)

        out_o = run_onednn()
        out_x = run_xsmm()
        cos = torch.nn.functional.cosine_similarity(
            out_o.float().flatten(), out_x.float().flatten(), dim=0).item()

        t_o = time_op(run_onednn)
        t_x = time_op(run_xsmm)
        print(f"{M:>5} {t_o:>10.2f} {t_x:>11.2f} {t_o/t_x:>7.2f}x {cos:>7.4f}")


if __name__ == "__main__":
    bench()
