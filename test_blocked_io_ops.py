"""Standalone test of blocked-IO ops vs flat reference."""
import os, sys
sys.path.insert(0, "/path/to/sglang_sfc_ca/sglang/python")
import torch
import sgl_kernel  # noqa


def block(x, bm, bk):
    M, K = x.shape
    Mb, Kb = M // bm, K // bk
    return x.view(Mb, bm, Kb, bk).permute(0, 2, 1, 3).contiguous()


def unblock(xb):
    Mb, Kb, bm, bk = xb.shape
    return xb.permute(0, 2, 1, 3).contiguous().view(Mb * bm, Kb * bk)


def test_rmsnorm_io():
    torch.manual_seed(0)
    M, K = 64, 4096
    bm, bk = 32, 32
    x = (torch.randn(M, K, dtype=torch.bfloat16) * 0.1).contiguous()
    w = (torch.randn(K, dtype=torch.bfloat16) * 0.1).contiguous()
    eps = 1e-5

    # Reference: flat rmsnorm_cpu, then block
    ref_flat = torch.ops.sgl_kernel.rmsnorm_cpu(x, w, eps)
    ref = block(ref_flat, bm, bk)

    # Blocked-IO
    xb = block(x, bm, bk)
    out = torch.ops.sgl_kernel.rmsnorm_blocked_io_cpu(xb, w, eps)
    diff = (out.float() - ref.float()).abs().max().item()
    print(f"rmsnorm_io: max diff = {diff} shape={out.shape}")
    assert diff == 0.0, f"mismatch: {diff}"


def test_fused_add_rmsnorm_io():
    torch.manual_seed(1)
    M, K = 64, 4096
    bm, bk = 32, 32
    x = (torch.randn(M, K, dtype=torch.bfloat16) * 0.1).contiguous()
    res = (torch.randn(M, K, dtype=torch.bfloat16) * 0.1).contiguous()
    w = (torch.randn(K, dtype=torch.bfloat16) * 0.1).contiguous()
    eps = 1e-5

    # Reference: flat fused_add_rmsnorm_cpu (in place on x, res), block output
    x_ref = x.clone(); res_ref = res.clone()
    torch.ops.sgl_kernel.fused_add_rmsnorm_cpu(x_ref, res_ref, w, eps)
    ref = block(x_ref, bm, bk)

    # Blocked-IO: input blocked, residual flat
    xb = block(x, bm, bk)
    res_blk = res.clone()
    out = torch.ops.sgl_kernel.fused_add_rmsnorm_blocked_io_cpu(xb, res_blk, w, eps)
    diff_out = (out.float() - ref.float()).abs().max().item()
    diff_res = (res_blk.float() - res_ref.float()).abs().max().item()
    print(f"fused_add_rmsnorm_io: out diff={diff_out}, residual diff={diff_res}")
    assert diff_out == 0.0 and diff_res == 0.0


def test_silu_io():
    torch.manual_seed(2)
    M, inter = 64, 14336
    bm, bk = 32, 32
    g_up = (torch.randn(M, 2 * inter, dtype=torch.bfloat16) * 0.1).contiguous()

    # Reference: flat silu_and_mul_cpu, then block
    ref_flat = torch.ops.sgl_kernel.silu_and_mul_cpu(g_up)
    ref = block(ref_flat, bm, bk)

    # Blocked-IO: block g_up first, then call silu_and_mul_blocked_io_cpu
    gb = block(g_up, bm, bk)  # [Mb, 2*Kb, bm, bk]
    out = torch.ops.sgl_kernel.silu_and_mul_blocked_io_cpu(gb)
    diff = (out.float() - ref.float()).abs().max().item()
    print(f"silu_and_mul_io: max diff = {diff} shape={out.shape}")
    assert diff == 0.0


if __name__ == "__main__":
    test_rmsnorm_io()
    test_fused_add_rmsnorm_io()
    test_silu_io()
    print("ALL PASS")
