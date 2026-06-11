"""Verify gemma blocked-IO ops vs gemma flat reference."""
import sys
sys.path.insert(0, "/path/to/sglang_sfc_ca/sglang/python")
import torch
import sgl_kernel  # noqa


def block(x, bm, bk):
    M, K = x.shape
    Mb, Kb = M // bm, K // bk
    return x.view(Mb, bm, Kb, bk).permute(0, 2, 1, 3).contiguous()


def test_gemma_rmsnorm_io():
    torch.manual_seed(0)
    M, K = 64, 2560  # qwen3.5-4b hidden
    bm, bk = 32, 32
    x = (torch.randn(M, K, dtype=torch.bfloat16) * 0.1).contiguous()
    w = (torch.randn(K, dtype=torch.bfloat16) * 0.1).contiguous()
    eps = 1e-5
    ref_flat = torch.ops.sgl_kernel.gemma_rmsnorm_cpu(x, w, eps)
    ref = block(ref_flat, bm, bk)
    xb = block(x, bm, bk)
    out = torch.ops.sgl_kernel.gemma_rmsnorm_blocked_io_cpu(xb, w, eps)
    diff = (out.float() - ref.float()).abs().max().item()
    print(f"gemma_rmsnorm_io: diff={diff}")
    assert diff == 0.0


def test_gemma_fused_add():
    torch.manual_seed(1)
    M, K = 64, 2560
    bm, bk = 32, 32
    x = (torch.randn(M, K, dtype=torch.bfloat16) * 0.1).contiguous()
    res = (torch.randn(M, K, dtype=torch.bfloat16) * 0.1).contiguous()
    w = (torch.randn(K, dtype=torch.bfloat16) * 0.1).contiguous()
    eps = 1e-5
    x_ref = x.clone(); res_ref = res.clone()
    torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_cpu(x_ref, res_ref, w, eps)
    ref = block(x_ref, bm, bk)
    xb = block(x, bm, bk)
    res_blk = res.clone()
    out = torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_blocked_io_cpu(xb, res_blk, w, eps)
    d1 = (out.float() - ref.float()).abs().max().item()
    d2 = (res_blk.float() - res_ref.float()).abs().max().item()
    print(f"gemma_fused_add_io: out_diff={d1} res_diff={d2}")
    assert d1 == 0.0 and d2 == 0.0


if __name__ == "__main__":
    test_gemma_rmsnorm_io()
    test_gemma_fused_add()
    print("ALL PASS")
