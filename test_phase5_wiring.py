"""Phase 5 sanity: verify the wired Llama chain produces bit-exact results vs flat path.

We construct a tiny RMSNorm and 2 linears (one with sfc_ca packed weight), simulate the
chain that LlamaDecoderLayer uses, with blocked-acts on and off, and compare outputs.
"""
import os
import sys
import torch

os.environ["SGLANG_USE_SFC_CA_GEMM"] = "1"

# Make sure we hit the workspace, not site-packages, for sglang
sys.path.insert(0, "/path/to/sglang_sfc_ca/sglang/python")

import sgl_kernel  # noqa: F401
from sglang.srt.layers.amx_utils import (
    use_sfc_ca_blocked_acts,
    sfc_ca_blocked_act_size,
)
from sglang.srt.layers import sfc_ca_blocked as sfb


class DummyRMSNorm:
    def __init__(self, weight, eps):
        self.weight = weight
        self.variance_epsilon = eps


class DummyLinear:
    """Mimics enough surface for sfc_ca_blocked.maybe_*: `weight` attr + use_sfc_ca_backend flag."""

    def __init__(self, weight):
        self.weight = weight
        self.use_sfc_ca_backend = True


def rmsnorm_ref(x, weight, eps):
    orig = x.dtype
    x32 = x.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(var + eps)
    return (x32 * weight.float()).to(orig)


def silu_and_mul_ref(x):
    d = x.shape[-1] // 2
    g, u = x[..., :d], x[..., d:]
    return (g.float().sigmoid() * g.float() * u.float()).to(x.dtype)


def main():
    torch.manual_seed(0)
    bm = sfc_ca_blocked_act_size()
    M, K, N = 64, 4096, 4096  # qkv_proj-like
    eps = 1e-5
    dtype = torch.bfloat16

    x = torch.randn(M, K, dtype=dtype) * 0.1
    residual = torch.randn(M, K, dtype=dtype) * 0.1
    w = torch.randn(K, dtype=dtype) * 0.1
    rmsn = DummyRMSNorm(w, eps)

    # Linear weight packed for sfc_ca
    W = (torch.randn(N, K, dtype=dtype) * 0.02).contiguous()
    W_packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(W.clone())
    layer = DummyLinear(W_packed)

    # ---- Reference (flat path) using same C++ kernels ----
    res_ref = residual.clone()
    x_ref = x.clone()
    # fused_add_rmsnorm_cpu: in-place updates residual += x, then x = rmsnorm(residual)
    torch.ops.sgl_kernel.fused_add_rmsnorm_cpu(x_ref, res_ref, w, eps)
    y_ref = torch.ops.sgl_kernel.sfc_ca_linear(x_ref, W_packed, None)

    # Just to verify silu chain reference too
    # (not part of this path)

    # ---- Blocked path: maybe_rmsnorm_blocked + linear.apply(4D input) ----
    # Force enable
    os.environ["SGLANG_SFC_CA_BLOCKED_ACT"] = "1"
    assert use_sfc_ca_blocked_acts(), "blocked acts not enabled"
    res_blk = residual.clone()
    x_in = x.clone()
    blocked = sfb.maybe_rmsnorm_blocked(rmsn, x_in, res_blk, layer)
    assert blocked is not None, "blocked path did not engage"
    x_blocked_4d, res_out = blocked
    assert x_blocked_4d.dim() == 4
    assert res_out is res_blk
    # Now dispatch the blocked linear directly (mimicking UnquantizedLinearMethod.apply)
    y_blk = torch.ops.sgl_kernel.sfc_ca_linear_blocked(
        x_blocked_4d, W_packed, None, True, False
    )

    # Compare residuals
    print("residual diff:", (res_blk.float() - res_ref.float()).abs().max().item())
    print("output  diff:", (y_blk.float() - y_ref.float()).abs().max().item())
    print("output shape match:", y_blk.shape == y_ref.shape, y_blk.shape)

    # ---- SiLU+Mul blocked chain ----
    g_up = torch.randn(M, 2 * 14336 // 4, dtype=dtype) * 0.1  # split-down for testing
    d = g_up.shape[-1] // 2
    # Need consumer linear that uses sfc_ca with K==d
    Wd = (torch.randn(K, d, dtype=dtype) * 0.02).contiguous()
    Wd_packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(Wd.clone())
    downl = DummyLinear(Wd_packed)
    silu_ref = silu_and_mul_ref(g_up)
    y_silu_ref = torch.ops.sgl_kernel.sfc_ca_linear(silu_ref, Wd_packed, None)
    blk = sfb.maybe_silu_and_mul_blocked(g_up, downl)
    assert blk is not None and blk.dim() == 4
    y_silu_blk = torch.ops.sgl_kernel.sfc_ca_linear_blocked(blk, Wd_packed, None, True, False)
    print("silu+mul chain diff:", (y_silu_blk.float() - y_silu_ref.float()).abs().max().item())


if __name__ == "__main__":
    main()
