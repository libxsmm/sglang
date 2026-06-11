"""Standalone correctness check for sfc_ca_int8_fused_experts.

Compares the SFC-CA INT8 MoE op against a full-precision (dequantized-weight,
bf16-activation) reference. INT8 W8A8 is inherently approximate, so we assert
high cosine similarity + small relative error rather than exact equality.
"""
import torch
import sgl_kernel  # noqa: F401


def silu(x):
    return x * torch.sigmoid(x)


def ref_moe(x, w13_i8, w13_s, w2_i8, w2_s, topk_ids, topk_w):
    # Full-precision reference: dequant weights, bf16 activations.
    M, K = x.shape
    E = w13_i8.shape[0]
    I = w2_i8.shape[2]
    out = torch.zeros(M, K, dtype=torch.float32)
    xf = x.float()
    for t in range(M):
        for j in range(topk_ids.shape[1]):
            e = int(topk_ids[t, j])
            if e < 0:
                continue
            w = float(topk_w[t, j])
            w13 = (w13_i8[e].float() * w13_s[e].view(-1, 1))  # [2I, K]
            w2 = (w2_i8[e].float() * w2_s[e].view(-1, 1))     # [K, I]
            h = xf[t] @ w13.t()              # [2I]
            inter = silu(h[:I]) * h[I:]      # [I]
            o = inter @ w2.t()               # [K]
            out[t] += w * o
    return out


def run(M, K, I, E, topk):
    torch.manual_seed(0)
    twoI = 2 * I
    w13_i8 = torch.randint(-64, 64, (E, twoI, K), dtype=torch.int8)
    w2_i8 = torch.randint(-64, 64, (E, K, I), dtype=torch.int8)
    w13_s = (torch.rand(E, twoI, 1) * 0.01 + 0.005).float()
    w2_s = (torch.rand(E, K, 1) * 0.01 + 0.005).float()
    x = (torch.randn(M, K) * 0.5).bfloat16()

    topk_ids = torch.stack(
        [torch.randperm(E)[:topk] for _ in range(M)]
    ).int()
    topk_w = torch.rand(M, topk).float()
    topk_w = topk_w / topk_w.sum(dim=1, keepdim=True)

    # Prepack each expert.
    w13_packed, w2_packed, w13_scale, w2_scale = [], [], [], []
    for e in range(E):
        w13_packed.append(
            torch.ops.sgl_kernel.sfc_ca_convert_weight_packed_int8(
                w13_i8[e].contiguous(), w13_s[e].contiguous()
            )
        )
        w2_packed.append(
            torch.ops.sgl_kernel.sfc_ca_convert_weight_packed_int8(
                w2_i8[e].contiguous(), w2_s[e].contiguous()
            )
        )
        w13_scale.append(w13_s[e].view(-1).contiguous())
        w2_scale.append(w2_s[e].view(-1).contiguous())

    got = torch.ops.sgl_kernel.sfc_ca_int8_fused_experts(
        x, w13_packed, w2_packed, w13_scale, w2_scale, topk_w, topk_ids, 0
    ).float()

    ref = ref_moe(x, w13_i8, w13_s, w2_i8, w2_s, topk_ids, topk_w)

    cos = torch.nn.functional.cosine_similarity(
        got.flatten(), ref.flatten(), dim=0
    ).item()
    rel = (got - ref).norm().item() / (ref.norm().item() + 1e-9)
    print(f"M={M:>3} K={K} I={I} E={E} topk={topk} | "
          f"cos={cos:.5f} rel_err={rel:.4f}")
    assert cos > 0.99, f"cosine too low: {cos}"
    assert rel < 0.05, f"rel err too high: {rel}"


if __name__ == "__main__":
    run(M=1, K=256, I=128, E=8, topk=2)    # decode (gemv path)
    run(M=8, K=256, I=128, E=8, topk=2)    # prefill (brgemm path)
    run(M=32, K=512, I=256, E=16, topk=4)  # larger prefill
    print("ALL PASS")
