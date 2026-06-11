/******************************************************************************
 * SGLang SFC-CA blocked-activation layout helpers.
 *
 * Layout convention (sglang-native, M-outermost):
 *
 *   flat input  A : [M, K]              row-major, contig
 *   blocked A     : [Mb, Kb, bm, bk]    row-major, contig
 *                   bk innermost; A_blk[ib_m, ib_k, r, c] = A[ib_m*bm+r, ib_k*bk+c]
 *
 *   flat output C : [M, N]              row-major, contig
 *   blocked C     : [Mb, Nb, bm, bn]    row-major, contig
 *                   bn innermost; C_blk[ib_m, ib_n, r, c] = C[ib_m*bm+r, ib_n*bn+c]
 *
 * Caller is responsible for ensuring M % bm == 0 and K % bk == 0 (or N % bn).
 * Use `pick_blocked_bm(M, target)` (Python-side) to choose the largest bm <= target
 * such that M % bm == 0.
 ******************************************************************************/
#pragma once

#include <ATen/ATen.h>
#include <torch/all.h>

#include <cstring>
#include <cstdint>

namespace sgl_kernel {
namespace sfc_ca {

// flat [M, K] -> blocked [Mb, Kb, bm, bk]
template <typename T>
void block_activation_impl(const T* __restrict__ in,
                           T* __restrict__ out,
                           int64_t M, int64_t K,
                           int bm, int bk) {
  const int64_t Mb = M / bm;
  const int64_t Kb = K / bk;
  const int64_t blk_elems = (int64_t)bm * bk;
  const int64_t row_bytes = (int64_t)bk * sizeof(T);

#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t ib_m = 0; ib_m < Mb; ib_m++) {
    for (int64_t ib_k = 0; ib_k < Kb; ib_k++) {
      T* dst = out + (ib_m * Kb + ib_k) * blk_elems;
      const T* src_base = in + (int64_t)ib_m * bm * K + (int64_t)ib_k * bk;
      for (int r = 0; r < bm; r++) {
        std::memcpy(dst + (int64_t)r * bk,
                    src_base + (int64_t)r * K,
                    row_bytes);
      }
    }
  }
}

// blocked [Mb, Kb, bm, bk] -> flat [M, K]
template <typename T>
void unblock_activation_impl(const T* __restrict__ in,
                             T* __restrict__ out,
                             int64_t M, int64_t K,
                             int bm, int bk) {
  const int64_t Mb = M / bm;
  const int64_t Kb = K / bk;
  const int64_t blk_elems = (int64_t)bm * bk;
  const int64_t row_bytes = (int64_t)bk * sizeof(T);

#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t ib_m = 0; ib_m < Mb; ib_m++) {
    for (int64_t ib_k = 0; ib_k < Kb; ib_k++) {
      const T* src = in + (ib_m * Kb + ib_k) * blk_elems;
      T* dst_base = out + (int64_t)ib_m * bm * K + (int64_t)ib_k * bk;
      for (int r = 0; r < bm; r++) {
        std::memcpy(dst_base + (int64_t)r * K,
                    src + (int64_t)r * bk,
                    row_bytes);
      }
    }
  }
}

// Largest bm <= target such that M % bm == 0. Returns 1 as fallback.
inline int pick_blocked_bm(int64_t M, int target) {
  int bm = target;
  while (bm > 1 && (M % bm) != 0) --bm;
  return bm;
}

// ─── Torch op wrappers ─────────────────────────────────────────────────────

// Input:  [..., M, K] BF16/FP16 contig (leading dims flattened)
// Output: [Mb, Kb, bm, bk] BF16/FP16 contig
inline at::Tensor sfc_ca_block_activation(at::Tensor& input,
                                          int64_t bm, int64_t bk) {
  TORCH_CHECK(input.is_cpu(), "sfc_ca_block_activation: CPU tensor required");
  TORCH_CHECK(input.dtype() == at::kBFloat16 || input.dtype() == at::kHalf,
              "sfc_ca_block_activation: only BF16/FP16 supported");
  TORCH_CHECK(input.dim() >= 2, "sfc_ca_block_activation: ndim>=2 required");
  auto x = input.contiguous();
  const int64_t K = x.size(-1);
  const int64_t M = x.numel() / K;
  TORCH_CHECK(bm > 0 && bk > 0, "bm/bk must be positive");
  TORCH_CHECK(M % bm == 0, "M=", M, " not divisible by bm=", bm);
  TORCH_CHECK(K % bk == 0, "K=", K, " not divisible by bk=", bk);
  const int64_t Mb = M / bm;
  const int64_t Kb = K / bk;

  auto out = at::empty({Mb, Kb, bm, bk}, x.options());
  if (x.dtype() == at::kBFloat16) {
    block_activation_impl<at::BFloat16>(
        x.data_ptr<at::BFloat16>(),
        out.data_ptr<at::BFloat16>(),
        M, K, (int)bm, (int)bk);
  } else {
    block_activation_impl<at::Half>(
        x.data_ptr<at::Half>(),
        out.data_ptr<at::Half>(),
        M, K, (int)bm, (int)bk);
  }
  return out;
}

// Input:  [Mb, Kb, bm, bk] BF16/FP16 contig
// Output: [M, K] BF16/FP16 contig
inline at::Tensor sfc_ca_unblock_activation(at::Tensor& input) {
  TORCH_CHECK(input.is_cpu(), "sfc_ca_unblock_activation: CPU tensor required");
  TORCH_CHECK(input.dtype() == at::kBFloat16 || input.dtype() == at::kHalf,
              "sfc_ca_unblock_activation: only BF16/FP16 supported");
  TORCH_CHECK(input.dim() == 4,
              "sfc_ca_unblock_activation: input must be 4D [Mb,Kb,bm,bk]");
  auto x = input.contiguous();
  const int64_t Mb = x.size(0);
  const int64_t Kb = x.size(1);
  const int  bm   = (int)x.size(2);
  const int  bk   = (int)x.size(3);
  const int64_t M = Mb * bm;
  const int64_t K = Kb * bk;

  auto out = at::empty({M, K}, x.options());
  if (x.dtype() == at::kBFloat16) {
    unblock_activation_impl<at::BFloat16>(
        x.data_ptr<at::BFloat16>(),
        out.data_ptr<at::BFloat16>(),
        M, K, bm, bk);
  } else {
    unblock_activation_impl<at::Half>(
        x.data_ptr<at::Half>(),
        out.data_ptr<at::Half>(),
        M, K, bm, bk);
  }
  return out;
}

// Python helper: pick the largest bm <= target that divides M.
inline int64_t sfc_ca_pick_blocked_bm(int64_t M, int64_t target) {
  return (int64_t)pick_blocked_bm(M, (int)target);
}

}  // namespace sfc_ca
}  // namespace sgl_kernel
