/******************************************************************************
 * SGLang SFC-CA GEMM backend: INT8 (W8A8) dispatch.
 *
 * Step-by-step port (Phase 1): mirror the baseline sglang CPU INT8 path's
 * numeric recipe but route the [M, N, K] = uint8 x int8 -> int32 GEMM
 * through SFC-CA AMX BRGEMM (with K_layers/kbf SFC traversal from the BF16
 * planner). Compared to the previous (broken) signed-signed attempt:
 *
 *   - AMX BRGEMM is u8 x s8 -> i32 via LIBXSMM_GEMM_FLAG_B_UNSIGNED.
 *     (libxsmm operand `A`=weight is signed int8; operand `B`=activation
 *     is uint8 after the +128 shift from baseline quantize_row_int8.)
 *   - Activation: baseline quantize_row_int8<BFloat16> ->
 *     uint8[M,K] (a_real/scale + 128) + scale[M] f32.
 *   - Weight: VNNI-4 blocked [Nb][Kb][bk/4][bn][4] (same SFC blocking as
 *     BF16 path) + a separate per-channel compensation buffer
 *     comp[N] = 128 * sum_k(W[n,k]) int32, mirroring baseline `s8s8_compensation`.
 *   - Dequant: baseline `scale_C` recipe inlined as AVX-512
 *     bf16( (Ctile[m,n] - comp[n]) * As[m] * Ws[n] [+ bias[n]] ).
 *   - Tile sizes: BM = BN = 32, BK = 64 (BK forced by AMX VNNI=4 for int8).
 *
 * Layouts:
 *   weight     : packed [Nb, Kb, bk/4, bn, 4] int8 (VNNI factor 4)
 *   w_scale    : [N]  float32 (per-channel, symmetric)
 *   w_comp     : [N]  int32   (128 * sum_k(W[n,k]))
 *   act_u8     : [M, K] uint8 (per-token quantized, +128 shifted)
 *   act_scale  : [M]  float32 (per-token)
 *   bias (opt) : [N]  float32 (pre-converted from bf16 by the caller)
 *   output     : [M, N] bfloat16
 ******************************************************************************/

#pragma once

#include "libxsmm_gemm_dispatch.hpp"
#include "../vec.h"  // baseline quantize_row_int8<BFloat16>

namespace sgl_kernel {
namespace sfc_ca {

// ---------------------------------------------------------------------------
// INT8 tile sizes (defaults: BM=BN=32, BK=64).
//   BK = 64: AMX inner-K = 4 (VNNI), tile A = 16 rows x 64 cols i8 = 1 KB.
//   BM = BN = 32: 2x2 = 4 C tile slots (each 16x16 i32 = 1 KB) fit in 4
//   of AMX's 8 tile registers (with 2 A + 2 B = 8 total). BN=64 was
//   tried and overflows the tile-register file -> partial writes.
//
// Env vars: SGLANG_SFC_BM_I8, SGLANG_SFC_BN_I8, SGLANG_SFC_BK_I8
//   Must be multiples of 32 (BM, BN) or 64 (BK), and BK must be multiple
//   of VNNI_I8=4.  BN must be a multiple of 32 for AVX-512 store alignment.
// ---------------------------------------------------------------------------
static constexpr int VNNI_I8 = 4;
static const int SFC_BM_I8 = env2int("SGLANG_SFC_BM_I8", 32);
static const int SFC_BN_I8 = env2int("SGLANG_SFC_BN_I8", 32);
static const int SFC_BK_I8 = env2int("SGLANG_SFC_BK_I8", 64);

// Max tile dimensions for stack-allocated buffers (VLA not allowed in OMP).
static constexpr int MAX_BM_I8 = 64;
static constexpr int MAX_BN_I8 = 128;

// ===========================================================================
// PrepackedWeightInt8
// ===========================================================================
struct PrepackedWeightInt8 {
  at::Tensor blocked;     // int8 storage [Nb, Kb, bk/4, bn, 4], shape view [N,K]
  at::Tensor w_scale;     // [N] float32, contiguous (per-channel sym scale)
  at::Tensor w_comp;      // [N] int32, contiguous (128 * sum_k W[n,k])
  int64_t K, N;           // K is padded (multiple of bk), N is padded (multiple of bn)
  int64_t K_orig, N_orig; // original dimensions before padding
  int bk, bn;
  int64_t Kb, Nb;

  // Fast 1-entry kernel cache: avoid global hash lookups in steady state.
  // In steady-state decode M is constant (=1) so this hits ~100%.
  mutable struct {
    int64_t M = -1;
    bool blocked_input = false;
    libxsmm_gemmfunction brgemm = nullptr;
    libxsmm_tilecfgfunction tilecfg = nullptr;
    libxsmm_tilecfgfunction tilerelease = nullptr;
  } fast_cache;
};

// ===========================================================================
// VNNI-4 packing for INT8 signed weights.
//   in : [K, N] int8 contiguous
//   out: [Nb, Kb, bk/4, bn, 4] int8 (LIBXSMM A-operand layout, VNNI-A)
// ===========================================================================
inline void pack_vnni4_int8(const int8_t* __restrict__ src,
                            int8_t* __restrict__ dst,
                            int64_t K, int64_t N, int bk, int bn) {
  const int64_t Nb = N / bn;
  const int64_t Kb = K / bk;
  const int vnni = VNNI_I8;
  const int bk_v = bk / vnni;

  at::parallel_for(0, Nb * Kb, 0, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t nb = idx / Kb;
      const int64_t kb = idx % Kb;
      int8_t* tile = dst + ((nb * Kb + kb) * bk_v * bn * vnni);
      const int8_t* src_blk = src + (kb * bk) * N + nb * bn;
      // Interleave VNNI=4 elements along K within each (bn) column.
      for (int kv = 0; kv < bk_v; ++kv) {
        for (int n = 0; n < bn; ++n) {
          for (int v = 0; v < vnni; ++v) {
            tile[(kv * bn + n) * vnni + v] = src_blk[(kv * vnni + v) * N + n];
          }
        }
      }
    }
  });
}

inline PrepackedWeightInt8 prepack_weight_int8(
    const at::Tensor& weight_kn_i8,    // [K, N] int8 contiguous
    const at::Tensor& w_scale_n_f32) { // [N] float32 contiguous
  TORCH_CHECK(weight_kn_i8.dim() == 2 && weight_kn_i8.is_contiguous(),
              "prepack_weight_int8: expect 2D contiguous [K,N] int8");
  TORCH_CHECK(weight_kn_i8.scalar_type() == at::kChar,
              "prepack_weight_int8: weight must be int8 (kChar)");
  const int64_t K = weight_kn_i8.size(0);
  const int64_t N = weight_kn_i8.size(1);
  const int bk = SFC_BK_I8, bn = SFC_BN_I8;
  TORCH_CHECK(bn % 32 == 0 && bn <= MAX_BN_I8,
              "prepack_weight_int8: SGLANG_SFC_BN_I8=", bn,
              " must be multiple of 32 and <= ", MAX_BN_I8);
  TORCH_CHECK(SFC_BM_I8 % 16 == 0 && SFC_BM_I8 <= MAX_BM_I8,
              "prepack_weight_int8: SGLANG_SFC_BM_I8=", SFC_BM_I8,
              " must be multiple of 16 and <= ", MAX_BM_I8);
  TORCH_CHECK(bk % VNNI_I8 == 0,
              "prepack_weight_int8: SGLANG_SFC_BK_I8=", bk,
              " must be multiple of ", VNNI_I8);
  TORCH_CHECK(N % bn == 0,
              "prepack_weight_int8: N=", N,
              " must be divisible by bn=", bn);
  TORCH_CHECK(w_scale_n_f32.numel() == N &&
                  w_scale_n_f32.scalar_type() == at::kFloat,
              "prepack_weight_int8: scale must be float32 [N=", N, "]");

  // Pad K to next multiple of bk if needed (zero-fill extra rows).
  const int64_t K_orig = K;
  const int64_t K_padded = (K % bk == 0) ? K : ((K / bk) + 1) * bk;
  at::Tensor weight_padded;
  if (K_padded != K) {
    weight_padded = at::zeros({K_padded, N}, weight_kn_i8.options());
    weight_padded.slice(0, 0, K).copy_(weight_kn_i8);
  } else {
    weight_padded = weight_kn_i8;
  }

  PrepackedWeightInt8 pw;
  pw.K = K_padded; pw.N = N;
  pw.K_orig = K_orig; pw.N_orig = N;
  pw.bk = bk; pw.bn = bn;
  pw.Kb = K_padded / bk; pw.Nb = N / bn;

  pw.blocked = at::empty({K_padded * N}, weight_padded.options());
  pack_vnni4_int8(weight_padded.data_ptr<int8_t>(),
                  pw.blocked.data_ptr<int8_t>(), K_padded, N, bk, bn);

  pw.w_scale = w_scale_n_f32.is_contiguous()
                  ? w_scale_n_f32
                  : w_scale_n_f32.contiguous();

  // Compute per-channel compensation: comp[n] = 128 * sum_k W[n,k] (int32).
  // This mirrors baseline s8s8_compensation: subtracting it from the
  // (u8 + 128) x s8 accumulator recovers (a_real/scale) x W exactly.
  pw.w_comp = at::empty({N}, weight_kn_i8.options().dtype(at::kInt));
  {
    const int8_t* src = weight_kn_i8.data_ptr<int8_t>();  // [K, N] row-major
    int32_t* comp = pw.w_comp.data_ptr<int32_t>();
    at::parallel_for(0, N, 0, [&](int64_t nb_b, int64_t nb_e) {
      for (int64_t n = nb_b; n < nb_e; ++n) {
        int32_t s = 0;
        for (int64_t k = 0; k < K; ++k) s += (int32_t)src[k * N + n];
        comp[n] = 128 * s;
      }
    });
  }
  return pw;
}

// ===========================================================================
// AMX BRGEMM u8 x s8 -> i32 dispatch (LIBXSMM_GEMM_FLAG_B_UNSIGNED).
//   libxsmm A operand = weight = int8 signed.
//   libxsmm B operand = activation = uint8 (baseline quant adds +128).
//   The compensation 128 * sum_k(W[n,k]) is subtracted at dequant time.
// ===========================================================================
struct Int8KernelKey {
  int64_t bm, bn, bk;
  int64_t lda;          // input row stride (in int8 elements)
  int64_t ldc;          // output row stride (in int32 elements; e.g. bn)
  int64_t brcount;
  bool beta0;
  bool blocked_input;
  bool operator==(const Int8KernelKey& o) const {
    return bm == o.bm && bn == o.bn && bk == o.bk && lda == o.lda &&
           ldc == o.ldc && brcount == o.brcount && beta0 == o.beta0 &&
           blocked_input == o.blocked_input;
  }
};
struct Int8KernelKeyHash {
  size_t operator()(const Int8KernelKey& k) const {
    size_t h = 0;
    auto mix = [&](size_t x) { h ^= x + 0x9e3779b9 + (h << 6) + (h >> 2); };
    mix(std::hash<int64_t>{}(k.bm));
    mix(std::hash<int64_t>{}(k.bn));
    mix(std::hash<int64_t>{}(k.bk));
    mix(std::hash<int64_t>{}(k.lda));
    mix(std::hash<int64_t>{}(k.ldc));
    mix(std::hash<int64_t>{}(k.brcount));
    mix(std::hash<bool>{}(k.beta0));
    mix(std::hash<bool>{}(k.blocked_input));
    return h;
  }
};

struct Int8CachedKernels {
  libxsmm_gemmfunction brgemm = nullptr;
  libxsmm_tilecfgfunction tilecfg = nullptr;
  libxsmm_tilecfgfunction tilerelease = nullptr;
};

// Internal dispatch helpers (each JITs one libxsmm kernel; expensive).
inline libxsmm_gemmfunction dispatch_int8_brgemm(
    const Int8KernelKey& k) {
  libxsmm_gemm_shape s;
  memset(&s, 0, sizeof(s));
  // Same M<->N swap as BF16 path (libxsmm is col-major; we feed A=weight,
  // B=activation since weight is VNNI-A).
  s.m = k.bn;
  s.n = k.bm;
  s.k = k.bk;
  s.lda = k.bn;
  s.ldb = k.lda;
  s.ldc = k.ldc;
  s.a_in_type = LIBXSMM_DATATYPE_I8;
  s.b_in_type = LIBXSMM_DATATYPE_I8;
  s.out_type  = LIBXSMM_DATATYPE_I32;
  s.comp_type = LIBXSMM_DATATYPE_I32;

  unsigned int flags = LIBXSMM_GEMM_FLAG_VNNI_A
                     | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG
                     | LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG
                     | LIBXSMM_GEMM_FLAG_B_UNSIGNED;  // tdpbusd: A=s8, B=u8
  if (k.beta0) flags |= LIBXSMM_GEMM_FLAG_BETA_0;

  libxsmm_gemm_batch_reduce_config br;
  memset(&br, 0, sizeof(br));
  br.br_type = LIBXSMM_GEMM_BATCH_REDUCE_STRIDE;
  br.br_stride_a_hint = k.bk * k.bn * (libxsmm_blasint)sizeof(int8_t);
  br.br_stride_b_hint = (k.blocked_input ? k.bm * k.bk : k.bk) *
                        (libxsmm_blasint)sizeof(int8_t);
  br.br_unroll_hint = std::min((int)k.brcount, 16);
  libxsmm_gemmfunction fn =
      libxsmm_dispatch_brgemm(s, flags, LIBXSMM_GEMM_PREFETCH_NONE, br);
  TORCH_CHECK(fn != nullptr,
              "libxsmm_dispatch_brgemm (int8 u8s8->i32) returned NULL "
              "bm=", k.bm, " bn=", k.bn, " bk=", k.bk,
              " lda=", k.lda, " ldc=", k.ldc, " brcount=", k.brcount,
              " beta0=", k.beta0, " blocked_input=", k.blocked_input);
  return fn;
}

inline libxsmm_tilecfgfunction dispatch_int8_tilecfg(int64_t bm, int64_t bn,
                                                     int64_t bk, int64_t lda,
                                                     int64_t ldc) {
  libxsmm_gemm_shape s;
  memset(&s, 0, sizeof(s));
  s.m = bn; s.n = bm; s.k = bk;
  s.lda = bn; s.ldb = lda; s.ldc = ldc;
  s.a_in_type = LIBXSMM_DATATYPE_I8;
  s.b_in_type = LIBXSMM_DATATYPE_I8;
  s.out_type  = LIBXSMM_DATATYPE_I32;
  s.comp_type = LIBXSMM_DATATYPE_I32;
  unsigned int tc_flags =
      LIBXSMM_GEMM_FLAG_VNNI_A | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG;
  return libxsmm_dispatch_tilecfg_gemm(s, tc_flags);
}
inline libxsmm_tilecfgfunction dispatch_int8_tilerel(int64_t bm, int64_t bn,
                                                     int64_t bk, int64_t lda,
                                                     int64_t ldc) {
  libxsmm_gemm_shape s;
  memset(&s, 0, sizeof(s));
  s.m = bn; s.n = bm; s.k = bk;
  s.lda = bn; s.ldb = lda; s.ldc = ldc;
  s.a_in_type = LIBXSMM_DATATYPE_I8;
  s.b_in_type = LIBXSMM_DATATYPE_I8;
  s.out_type  = LIBXSMM_DATATYPE_I32;
  s.comp_type = LIBXSMM_DATATYPE_I32;
  unsigned int tr_flags =
      LIBXSMM_GEMM_FLAG_VNNI_A | LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
  return libxsmm_dispatch_tilecfg_gemm(s, tr_flags);
}

// ===========================================================================
// Global INT8 kernel cache.
//
// Holds the BRGEMM/tilecfg/tilerelease triple per (bm, bn, bk, ...) key.
// Dequant is done inline with hand-AVX-512 (see scale_and_store_bf16), so
// no meqn dispatch is cached here.
// ===========================================================================
class Int8KernelCache {
 public:
  static Int8KernelCache& instance() {
    static Int8KernelCache c;
    return c;
  }
  const Int8CachedKernels& get_brgemm(const Int8KernelKey& k) {
    {
      std::shared_lock<std::shared_mutex> rl(mu_brgemm_);
      auto it = brgemm_.find(k);
      if (it != brgemm_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wl(mu_brgemm_);
    auto it = brgemm_.find(k);
    if (it != brgemm_.end()) return it->second;
    Int8CachedKernels v;
    v.brgemm      = dispatch_int8_brgemm(k);
    v.tilecfg     = dispatch_int8_tilecfg(k.bm, k.bn, k.bk, k.lda, k.ldc);
    v.tilerelease = dispatch_int8_tilerel(k.bm, k.bn, k.bk, k.lda, k.ldc);
    auto [ins, _] = brgemm_.emplace(k, v);
    return ins->second;
  }

 private:
  std::unordered_map<Int8KernelKey, Int8CachedKernels, Int8KernelKeyHash>
      brgemm_;
  std::shared_mutex mu_brgemm_;
};

// ===========================================================================
// scale_and_store_bf16(): dequant int32 tile to bf16 output.
//
//   out[m, 0..bn) = bf16( (Cint32[m, 0..bn) - comp[0..bn)) *
//                          As[m] * Ws[0..bn) [+ bias[0..bn)] )
//
// Cint32 is the BRGEMM accumulator tile with row stride bn.
// out is the bf16 model output with row stride N.
// bn must be a multiple of 32.
// ===========================================================================
template <bool has_bias>
inline void scale_and_store_bf16(
    const int32_t* __restrict__ Ctile,    // [bm_use, bn] int32 (row stride bn)
    int bm_use, int bn,
    const float* __restrict__ As,          // pointer to AS[row_off]
    const float* __restrict__ Ws,          // pointer to WS[i_nb*bn]
    const int32_t* __restrict__ comp,      // pointer to Comp[i_nb*bn]
    const float* __restrict__ bias_n,      // pointer to bias[i_nb*bn] or nullptr
    at::BFloat16* __restrict__ out,        // pointer to Y[row_off*N + i_nb*bn]
    int64_t N) {
  for (int m = 0; m < bm_use; ++m) {
    const __m512 vas = _mm512_set1_ps(As[m]);
    for (int nc = 0; nc < bn; nc += 32) {
      __m512i vc0 = _mm512_loadu_si512((const __m512i*)(Ctile + m * bn + nc));
      __m512i vc1 = _mm512_loadu_si512((const __m512i*)(Ctile + m * bn + nc + 16));
      __m512i vcomp0 = _mm512_loadu_si512((const __m512i*)(comp + nc));
      __m512i vcomp1 = _mm512_loadu_si512((const __m512i*)(comp + nc + 16));
      __m512 vf0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc0, vcomp0));
      __m512 vf1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc1, vcomp1));
      __m512 vws0 = _mm512_loadu_ps(Ws + nc);
      __m512 vws1 = _mm512_loadu_ps(Ws + nc + 16);
      if constexpr (has_bias) {
        __m512 vbias0 = _mm512_loadu_ps(bias_n + nc);
        __m512 vbias1 = _mm512_loadu_ps(bias_n + nc + 16);
        vf0 = _mm512_fmadd_ps(_mm512_mul_ps(vf0, vas), vws0, vbias0);
        vf1 = _mm512_fmadd_ps(_mm512_mul_ps(vf1, vas), vws1, vbias1);
      } else {
        vf0 = _mm512_mul_ps(_mm512_mul_ps(vf0, vas), vws0);
        vf1 = _mm512_mul_ps(_mm512_mul_ps(vf1, vas), vws1);
      }
      __m512i vout = (__m512i)_mm512_cvtne2ps_pbh(vf1, vf0);
      _mm512_storeu_si512((__m512i*)(out + m * N + nc), vout);
    }
  }
}

// ===========================================================================
// Per-token activation quantization (BF16 -> uint8, +128 shifted).
//   AVX-512 vectorized: processes 32 bf16 per iteration.
//     amax_m  = max_k |x[m,k]|
//     scale_m = max(amax_m / 127, 1e-7)
//     x_u8[m,k] = uint8_t(round(x[m,k] / scale_m)) + 128
//
//   K must be a multiple of 32 (always true for our INT8 tile BK=64).
//   Output uint8 is the libxsmm B operand; comp[n] absorbs the +128 bias.
// ===========================================================================
inline void quantize_act_per_token_bf16_to_u8(
    const at::BFloat16* __restrict__ x,
    uint8_t* __restrict__ x_u8,
    float* __restrict__ scale,
    int64_t M, int64_t K) {
  const __m512 signBit = _mm512_set1_ps(-0.0f);
  const __m512i off = _mm512_set1_epi32(128);

  at::parallel_for(0, M, 0, [&](int64_t mb, int64_t me) {
    for (int64_t m = mb; m < me; ++m) {
      const at::BFloat16* x_row = x + m * K;
      uint8_t* dst = x_u8 + m * K;

      // Pass 1: vectorized amax reduction over full row.
      __m512 vamax0 = _mm512_setzero_ps();
      __m512 vamax1 = _mm512_setzero_ps();
      for (int64_t k = 0; k < K; k += 32) {
        __m512i va = _mm512_loadu_si512((const void*)(x_row + k));
        __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 0));
        __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 1));
        vamax0 = _mm512_max_ps(vamax0, _mm512_andnot_ps(signBit, va0));
        vamax1 = _mm512_max_ps(vamax1, _mm512_andnot_ps(signBit, va1));
      }
      float amax = _mm512_reduce_max_ps(_mm512_max_ps(vamax0, vamax1));
      amax = std::max(amax, 1e-7f);
      scale[m] = amax / 127.0f;
      const __m512 vd = _mm512_set1_ps(127.0f / amax);

      // Pass 2: vectorized quantize + store (flat layout).
      for (int64_t k = 0; k < K; k += 32) {
        __m512i va = _mm512_loadu_si512((const void*)(x_row + k));
        __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 0));
        __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 1));
        va0 = _mm512_mul_ps(va0, vd);
        va1 = _mm512_mul_ps(va1, vd);
        va0 = _mm512_roundscale_ps(va0, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        va1 = _mm512_roundscale_ps(va1, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m128i i0 = _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(va0), off));
        __m128i i1 = _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(va1), off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_set_m128i(i1, i0));
      }
    }
  });
}

// ===========================================================================
// Per-token activation quantization with BLOCKED output layout.
//   AVX-512 vectorized: same arithmetic as flat path, writes into
//   [Mb][Kb][bm][bk] tiled layout. K and bk must be multiples of 32.
//
//   Layout semantics:
//     output[i_mb][i_kb][i_m][i_k] = quantize(x[i_mb*bm + i_m, i_kb*bk + i_k])
//
//   This matches the libxsmm BRGEMM B-operand format for blocked input:
//     ldb = bk  (contiguous rows within the [bm, bk] tile)
//     br_stride_b = bm * bk  (stride between consecutive K-block tiles)
// ===========================================================================
inline void quantize_act_per_token_bf16_to_u8_blocked(
    const at::BFloat16* __restrict__ x,  // [M, K] row-major
    uint8_t* __restrict__ x_u8_blocked,  // [Mb, Kb, bm, bk] output
    float* __restrict__ scale,           // [M] per-token scale
    int64_t M, int64_t K, int bm, int bk) {
  const int64_t Kb = K / bk;
  const __m512 signBit = _mm512_set1_ps(-0.0f);
  const __m512i off = _mm512_set1_epi32(128);

  at::parallel_for(0, M, 0, [&](int64_t m_begin, int64_t m_end) {
    for (int64_t m = m_begin; m < m_end; ++m) {
      const at::BFloat16* x_row = x + m * K;

      // Pass 1: vectorized amax reduction over full row.
      __m512 vamax0 = _mm512_setzero_ps();
      __m512 vamax1 = _mm512_setzero_ps();
      for (int64_t k = 0; k < K; k += 32) {
        __m512i va = _mm512_loadu_si512((const void*)(x_row + k));
        __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 0));
        __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 1));
        vamax0 = _mm512_max_ps(vamax0, _mm512_andnot_ps(signBit, va0));
        vamax1 = _mm512_max_ps(vamax1, _mm512_andnot_ps(signBit, va1));
      }
      float amax = _mm512_reduce_max_ps(_mm512_max_ps(vamax0, vamax1));
      amax = std::max(amax, 1e-7f);
      scale[m] = amax / 127.0f;
      const __m512 vd = _mm512_set1_ps(127.0f / amax);

      // Pass 2: vectorized quantize + store in blocked layout.
      // Within each [bm, bk] tile, row i_m is contiguous for bk elements,
      // so we can use full-width vector stores exactly as in the flat path.
      const int64_t i_mb = m / bm;
      const int64_t i_m  = m % bm;
      for (int64_t i_kb = 0; i_kb < Kb; ++i_kb) {
        uint8_t* dst = x_u8_blocked +
                       (i_mb * Kb + i_kb) * (int64_t)bm * bk +
                       i_m * bk;
        const at::BFloat16* src = x_row + i_kb * bk;
        // bk is a multiple of 32 (typically 64): process 32 bf16 per iter.
        for (int kk = 0; kk < bk; kk += 32) {
          __m512i va = _mm512_loadu_si512((const void*)(src + kk));
          __m512 va0 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 0));
          __m512 va1 = CVT_BF16_TO_FP32(_mm512_extracti32x8_epi32(va, 1));
          va0 = _mm512_mul_ps(va0, vd);
          va1 = _mm512_mul_ps(va1, vd);
          va0 = _mm512_roundscale_ps(va0, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
          va1 = _mm512_roundscale_ps(va1, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
          __m128i i0 = _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(va0), off));
          __m128i i1 = _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(va1), off));
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + kk), _mm256_set_m128i(i1, i0));
        }
      }
    }
  });
}

// ===========================================================================
// sfc_ca_int8_gemv_vnni — AVX-512 VNNI GEMV for small M (M<=4).
//
// Uses _mm512_dpbusd_epi32 (u8 × s8 dot-product) directly on the sfc_ca
// prepacked weight [Nb, Kb, bk/4, bn, 4].  No AMX tile configuration.
//
// Templated on BN so inner loop counts are constexpr and the compiler fully
// unrolls them (same strategy as default sglang's Unroll<N> template).
// ===========================================================================
template <int BN>
inline void sfc_ca_int8_gemv_vnni_impl(
    const uint8_t* __restrict__ X,      // [M, K] uint8 row-major
    const float* __restrict__ AS,       // [M] per-token act scales
    const PrepackedWeightInt8& pw,
    const float* __restrict__ bias_f32, // [N] or nullptr
    at::BFloat16* __restrict__ Y,       // [M, N] output
    int64_t M,
    const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers) {
  static_assert(BN % 32 == 0 && BN >= 32 && BN <= 128,
                "BN must be 32, 64, 96, or 128");
  constexpr int N_REGS = BN / 16;   // compile-time: 2, 4, 6, or 8

  // GEMV walks the prepacked weight with a flat K stride (independent of bk-tiling).
  // We index ONLY the original K bytes — the K-padded zero tail is skipped, so the
  // activation doesn't need to be padded for the GEMV path. The nb_stride uses
  // the padded K (the actual physical layout stride between Nb blocks).
  const int64_t N = pw.N;
  const int64_t K_orig = pw.K_orig;     // logical K (no zero pad)
  const int64_t K_phys = pw.K;          // physical K stride in prepacked weight
  const int64_t Nb = pw.Nb;
  const int8_t*  W    = pw.blocked.data_ptr<int8_t>();
  const float*   WS   = pw.w_scale.data_ptr<float>();
  const int32_t* COMP = pw.w_comp.data_ptr<int32_t>();

  const int64_t K4 = K_orig / VNNI_I8;
  const int64_t nb_stride = K_phys * BN;

  // Static partitioning (same as bf16 tinygemm_m1): avoids omp-for overhead.
#pragma omp parallel
  {
    const int nth = omp_get_num_threads();
    const int ith = omp_get_thread_num();
    const int64_t block_n = (Nb + nth - 1) / nth;
    const int64_t nb0 = ith * block_n;
    const int64_t nb1 = std::min(Nb, nb0 + block_n);

    for (int64_t i_nb = nb0; i_nb < nb1; ++i_nb) {
      for (int64_t m = 0; m < M; ++m) {
        const uint8_t* Arow = X + m * K_orig;

        // Accumulators — constexpr size, compiler keeps in registers.
        __m512i acc[N_REGS];
        for (int r = 0; r < N_REGS; ++r)
          acc[r] = _mm512_setzero_si512();

        // Flat K loop — inner body fully unrolled by compiler (N_REGS is constexpr).
        const int8_t* Wblock = W + i_nb * nb_stride;
        for (int64_t k4 = 0; k4 < K4; ++k4) {
          const __m512i va = _mm512_set1_epi32(
              *reinterpret_cast<const int32_t*>(Arow + k4 * VNNI_I8));
          const int8_t* Wk = Wblock + k4 * BN * VNNI_I8;
          for (int r = 0; r < N_REGS; ++r) {
            acc[r] = _mm512_dpbusd_epi32(acc[r], va,
                _mm512_loadu_si512((const __m512i*)(Wk + r * 64)));
          }
        }

        // Dequant: (acc - comp) * As * Ws [+ bias] -> bf16, 32 cols at a time.
        const int64_t n_off = i_nb * BN;
        const __m512 vas = _mm512_set1_ps(AS[m]);
        for (int nc = 0; nc < BN; nc += 32) {
          const int r0 = nc / 16;
          __m512i vcomp0 = _mm512_loadu_si512((const __m512i*)(COMP + n_off + nc));
          __m512i vcomp1 = _mm512_loadu_si512((const __m512i*)(COMP + n_off + nc + 16));
          __m512 vf0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r0], vcomp0));
          __m512 vf1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r0 + 1], vcomp1));
          __m512 vws0 = _mm512_loadu_ps(WS + n_off + nc);
          __m512 vws1 = _mm512_loadu_ps(WS + n_off + nc + 16);
          if (bias_f32) {
            vf0 = _mm512_fmadd_ps(_mm512_mul_ps(vf0, vas), vws0,
                                   _mm512_loadu_ps(bias_f32 + n_off + nc));
            vf1 = _mm512_fmadd_ps(_mm512_mul_ps(vf1, vas), vws1,
                                   _mm512_loadu_ps(bias_f32 + n_off + nc + 16));
          } else {
            vf0 = _mm512_mul_ps(_mm512_mul_ps(vf0, vas), vws0);
            vf1 = _mm512_mul_ps(_mm512_mul_ps(vf1, vas), vws1);
          }
          _mm512_storeu_si512((__m512i*)(Y + m * N + n_off + nc),
                              (__m512i)_mm512_cvtne2ps_pbh(vf1, vf0));
        }
      }

      // Apply post-ops for this nb block (output hot in L1).
      if (!post_op_ids.empty()) {
        const int64_t n_base = i_nb * BN;
        int buf_idx = 0;
        for (int64_t op : post_op_ids) {
          const auto& f = PostOpCache::instance().get(
              M, BN, N, BN, LIBXSMM_DATATYPE_BF16, op);
          if (!f.valid()) continue;
          void* c_out = (void*)(Y + n_base);
          if (f.type == FusedPostOp::BINARY_ADD ||
              f.type == FusedPostOp::BINARY_MUL) {
            const void* buf_ptr = nullptr;
            if (buf_idx < (int)post_op_buffers.size()) {
              const at::Tensor& buf = post_op_buffers[buf_idx];
              if (buf.is_contiguous() && buf.numel() >= M * N) {
                buf_ptr = (const char*)buf.data_ptr() + n_base * sizeof(at::BFloat16);
              }
            }
            apply_fused_postop(f, c_out, M, BN, sizeof(at::BFloat16), buf_ptr);
            buf_idx++;
          } else {
            apply_fused_postop(f, c_out, M, BN, sizeof(at::BFloat16), nullptr);
          }
        }
      }
    }
  } // end omp parallel
}

// Dispatcher: runtime bn → compile-time BN template instantiation.
inline void sfc_ca_int8_gemv_vnni(
    const uint8_t* __restrict__ X,
    const float* __restrict__ AS,
    const PrepackedWeightInt8& pw,
    const float* __restrict__ bias_f32,
    at::BFloat16* __restrict__ Y,
    int64_t M,
    const std::vector<int64_t>& post_op_ids = {},
    const std::vector<at::Tensor>& post_op_buffers = {}) {
  switch (pw.bn) {
    case 32:  sfc_ca_int8_gemv_vnni_impl<32>(X, AS, pw, bias_f32, Y, M, post_op_ids, post_op_buffers);  break;
    case 64:  sfc_ca_int8_gemv_vnni_impl<64>(X, AS, pw, bias_f32, Y, M, post_op_ids, post_op_buffers);  break;
    case 96:  sfc_ca_int8_gemv_vnni_impl<96>(X, AS, pw, bias_f32, Y, M, post_op_ids, post_op_buffers);  break;
    case 128: sfc_ca_int8_gemv_vnni_impl<128>(X, AS, pw, bias_f32, Y, M, post_op_ids, post_op_buffers); break;
    default:  assert(false && "Unsupported BN_I8 for GEMV (must be 32/64/96/128)"); break;
  }
}

// ===========================================================================
// sfc_ca_gemm_execute_int8  (SFC-CA traversal, mirrors FP sfc_ca_gemm_execute)
//
//   Inputs:
//     x_i8       [M, K]  int8 contiguous
//     act_scale  [M]     float32
//     pw         PrepackedWeightInt8 (with w_scale[N])
//     bias_bf16  [N] bf16 or empty
//     out_bf16   [M, N]  bfloat16 (preallocated)
//
//   Structure (verbatim port of FP sfc_ca_gemm_execute, INT8 specialised):
//
//     plan : Mb x Nb tile grid, K split into K_layers (env), brcount=Kb_per_layer
//     SFC traversal : SfcIndexMapCache::get(Mb, Nb)  -> Gilbert SFC order
//
//     #pragma omp parallel
//       tilecfg once
//       for i_k = 0 .. Kb_per_layer step brcount     (single iter for kbf=1)
//         #pragma omp for nowait  over  i_sfc = 0 .. Mb*Nb*K_layers
//           i_kl  = i_sfc / (Mb*Nb)
//           s_idx = i_sfc % (Mb*Nb)
//           i_mb  = sfc_map.m_indices[s_idx]
//           i_nb  = sfc_map.n_indices[s_idx]
//           c_tgt = (K_layers == 1) ? per-thread stack int32 Ctile
//                                   : scratch_i32[i_kl][row_off*N + i_nb*bn]
//           BRGEMM s8xs8 -> i32 (beta0 if i_k==0)
//           if (K_layers == 1 && last i_k for this layer)
//             dequant TPP : i32 * act_scale[m] * w_scale[n] -> bf16 Y[row, col]
//       tilerelease
//
//     if (K_layers > 1):
//       #pragma omp parallel for collapse(2)  over (i_mb, i_nb)
//         sum K_layers int32 tiles into a per-thread int32 tile
//         dequant TPP -> bf16 Y[row, col]
//
// Notes:
//   - kbf is forced to 1 (brcount = Kb_per_layer); env SGLANG_SFC_KBF
//     overrides via SGLANG_SFC_KBF=K (then brcount = Kb_per_layer / K).
//   - K_layers from env SGLANG_SFC_KLAYERS (default 1).
//   - bm_full and bm_rem are dispatched as separate kernels; tilecfg is
//     hoisted for the dominant case and swapped in-place when entering
//     the other (mirrors FP path's all_rem / is_rem swap).
// ===========================================================================
inline void sfc_ca_gemm_execute_int8(
    const uint8_t* __restrict__ x_u8_ptr,  // [M, K] or [Mb,Kb,bm,bk] contig u8
    const float* __restrict__ act_scale_ptr,  // [M] fp32
    int64_t M, int64_t K,                  // explicit shape (avoid Tensor)
    const PrepackedWeightInt8& pw,
    const float* bias_f32,               // [N] fp32 bias or nullptr
    at::BFloat16* __restrict__ out_bf16_ptr,  // [M, N] bf16
    bool blocked_input = false,
    const std::vector<int64_t>& post_op_ids = {},
    const std::vector<at::Tensor>& post_op_buffers = {}) {
  (void)0;  // (was: TORCH_CHECK on Tensor layout — caller now ensures it)
  TORCH_CHECK((uintptr_t)x_u8_ptr != 0 && (uintptr_t)act_scale_ptr != 0 &&
                  (uintptr_t)out_bf16_ptr != 0,
              "sfc_ca_int8: null pointer arg");

  // M and K passed explicitly. Validate against pw.
  const int64_t N = pw.N;
  TORCH_CHECK(K == pw.K, "sfc_ca_int8: K mismatch x=", K, " vs pw=", pw.K);

  const int bm_full = SFC_BM_I8, bn = pw.bn, bk = pw.bk;
  const int64_t Nb = pw.Nb, Kb = pw.Kb;

  // ---- Plan: M-banding, K-layering, brcount --------------------------------
  const int64_t Mb_full = M / bm_full;
  const int64_t bm_rem  = blocked_input ? 0 : (M % bm_full);
  const int64_t Mb      = Mb_full + (bm_rem > 0 ? 1 : 0);
  if (blocked_input) {
    TORCH_CHECK(M % bm_full == 0,
                "sfc_ca_int8: blocked_input requires M % bm == 0 (M=",
                M, ", bm=", bm_full, ")");
  }

  // K-layers / kbf: kNN (or roofline) prediction, mirrors FP path planner.
  //   - Small-M shortcut (M<=4): K_layers=1, kbf=1.
  //   - Otherwise: predict_config_knn(N, M, K, &pred_kbf, &pred_K_layers).
  //     (Note: predictor takes (N, M, K) order, same as FP planner call.)
  //   - Env overrides SGLANG_SFC_KLAYERS / SGLANG_SFC_KBF (>0 wins).
  int pred_kbf = 1, pred_K_layers = 1;
  if (M <= 4) {
    pred_kbf = 1; pred_K_layers = 1;
  } else if (USE_ROOFLINE) {
    predict_config_roofline_simple((long long)N, (long long)M, (long long)K,
                                   &pred_kbf, &pred_K_layers);
  } else {
    predict_config_knn((int)N, (int)M, (int)K, &pred_kbf, &pred_K_layers);
  }
  static const int kl_over_i8  = env2int("SGLANG_SFC_KLAYERS", 0);
  static const int kbf_over_i8 = env2int("SGLANG_SFC_KBF", 0);
  int K_layers = (kl_over_i8 > 0) ? kl_over_i8 : pred_K_layers;
  int kbf      = (kbf_over_i8 > 0) ? kbf_over_i8 : pred_kbf;
  K_layers = (int)std::min<int64_t>(std::max(1, K_layers),
                                    std::max<int64_t>(1, Kb));
  K_layers = std::min(K_layers, MAX_K_LAYERS);
  if (kbf < 1) kbf = 1;
  const int64_t Kb_per_layer  = (Kb + K_layers - 1) / K_layers;
  const int64_t Kb_last_layer = Kb - (K_layers - 1) * Kb_per_layer;
  const int64_t brcount = std::max<int64_t>(
      1, (Kb_per_layer + kbf - 1) / kbf);
  const bool single_iter = (brcount >= Kb_per_layer);

  // BF16 reduce variant: when K_layers > 1, use per-thread Ctile (beta=0)
  // + immediate dequant to bf16 scratch.  Halves scratch memory and reduces
  // bandwidth during the reduction pass.  Controlled by env knob.
  static const int bf16_reduce_env = env2int("SGLANG_SFC_I8_BF16_REDUCE", 0);
  const bool bf16_reduce = (bf16_reduce_env != 0) && (K_layers > 1);

  static const int verbose_i8 = env2int("SGLANG_SFC_VERBOSE", 0);
  if (verbose_i8) {
    fprintf(stderr,
            "[sfc_ca_int8] plan M=%lld N=%lld K=%lld bm=%d bn=%d bk=%d -> "
            "K_layers=%d kbf=%d brcount=%lld (Mb_full=%lld bm_rem=%lld)"
            " bf16_reduce=%d\n",
            (long long)M, (long long)N, (long long)K, bm_full, bn, bk,
            K_layers, kbf, (long long)brcount,
            (long long)Mb_full, (long long)bm_rem, (int)bf16_reduce);
  }

  const uint8_t* X     = x_u8_ptr;
  const float*   AS    = act_scale_ptr;
  const float*   WS    = pw.w_scale.data_ptr<float>();
  const int32_t* COMP  = pw.w_comp.data_ptr<int32_t>();
  const int8_t*  W     = pw.blocked.data_ptr<int8_t>();
  at::BFloat16*  Y     = out_bf16_ptr;
  const bool has_bias  = (bias_f32 != nullptr);

  // ---- SFC index map (Gilbert curve over Mb x Nb) --------------------------
  const auto& sfc_map = SfcIndexMapCache::instance().get((uint32_t)Mb, (uint32_t)Nb);

  // ---- Kernel fetch: full-bm and rem-bm bands ------------------------------
  // We need:
  //   beta0 kernel : first i_k in a layer (clears the accumulator tile)
  //   beta1 kernel : subsequent i_k (accumulates into the tile)
  // For kbf=1 (single_iter), beta1 is never invoked; we still dispatch it
  // lazily only when needed.
  //
  // When blocked_input: lda=bk (row stride within [bm,bk] tile),
  //                     br_stride_b = bm*bk (stride between K-blocks).
  // When flat input:    lda=K, br_stride_b = bk.
  const int64_t lda_eff = blocked_input ? (int64_t)bk : K;
  auto fetch_int8 = [&](int bm_use, int64_t br_use, bool beta0)
      -> const Int8CachedKernels& {
    Int8KernelKey kkey{bm_use, bn, bk, /*lda=*/lda_eff, /*ldc=*/bn,
                       br_use, beta0, blocked_input};
    return Int8KernelCache::instance().get_brgemm(kkey);
  };
  // Variable-brcount kernel for partial layer-tail (last i_k of last layer
  // when Kb_per_layer doesn't divide evenly into brcount).
  // For the common case (kbf=1, single layer, Kb % brcount == 0) the
  // partial kernels are never dispatched.

  const Int8CachedKernels* kf_b0 = nullptr;
  const Int8CachedKernels* kf_b1 = nullptr;
  const Int8CachedKernels* kr_b0 = nullptr;
  const Int8CachedKernels* kr_b1 = nullptr;
  if (Mb_full > 0) {
    kf_b0 = &fetch_int8(bm_full, brcount, /*beta0=*/true);
    if (!single_iter) kf_b1 = &fetch_int8(bm_full, brcount, /*beta0=*/false);
  }
  if (bm_rem > 0) {
    kr_b0 = &fetch_int8((int)bm_rem, brcount, /*beta0=*/true);
    if (!single_iter) kr_b1 = &fetch_int8((int)bm_rem, brcount, /*beta0=*/false);
  }

  const bool all_rem = (Mb_full == 0 && bm_rem > 0);
  const Int8CachedKernels* k_hoisted = all_rem ? kr_b0 : kf_b0;

  // ---- K-layer scratch (only when K_layers > 1) ----------------------------
  //   bf16_reduce=false: int32 scratch, layout [K_layers][Mb][Nb][bm_full][bn]
  //   bf16_reduce=true:  bf16 scratch, same tile layout but sizeof(BFloat16)
  //                      BRGEMM always uses beta=0 -> per-thread Ctile,
  //                      dequant inline to bf16 and accumulate into scratch.
  void* scratch_base = nullptr;
  const int64_t tile_size = (int64_t)bm_full * bn;            // elements per tile
  const int64_t layer_step = Mb * Nb * tile_size;             // elements per layer
  if (K_layers > 1) {
    size_t elem_bytes = bf16_reduce ? sizeof(at::BFloat16) : sizeof(int32_t);
    size_t bytes = (size_t)K_layers * (size_t)layer_step * elem_bytes;
    scratch_base = ScratchPool::instance().get(bytes);
  }

  // ---- Main BRGEMM pass: ONE omp parallel, ONE tilecfg per thread ----------
  const bool prof_enabled = GemmProfiler::instance().enabled();
  const double t0_prof = prof_enabled ? omp_get_wtime() : 0.0;

#pragma omp parallel
  {
    if (k_hoisted && k_hoisted->tilecfg) k_hoisted->tilecfg(nullptr);

    // Per-thread INT32 tile: used for BRGEMM output (always beta=0 when
    // bf16_reduce, or when K_layers==1; beta0/beta1 for legacy int32 path).
    alignas(64) int32_t Ctile[SFC_BM_I8 * SFC_BN_I8];

    // Static partitioning — avoids omp-for overhead on nowait loops.
    const int nth = omp_get_num_threads();
    const int ith = omp_get_thread_num();
    const int64_t total_sfc = Mb * Nb * K_layers;
    const int64_t block_sfc = (total_sfc + nth - 1) / nth;
    const int64_t sfc0 = ith * block_sfc;
    const int64_t sfc1 = std::min(total_sfc, sfc0 + block_sfc);

    for (int64_t i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
      for (int64_t i_sfc = sfc0; i_sfc < sfc1; ++i_sfc) {
        const int64_t i_kl  = i_sfc / (Mb * Nb);
        const int64_t s_idx = i_sfc % (Mb * Nb);
        const int64_t i_mb  = sfc_map.m_indices[s_idx];
        const int64_t i_nb  = sfc_map.n_indices[s_idx];

        const bool is_rem    = (bm_rem > 0 && i_mb == Mb_full);
        const int   bm_use   = is_rem ? (int)bm_rem : bm_full;
        const int64_t row_off = is_rem ? (Mb_full * bm_full) : (i_mb * bm_full);
        const Int8CachedKernels* k_b0 = is_rem ? kr_b0 : kf_b0;
        const Int8CachedKernels* k_b1 = is_rem ? kr_b1 : kf_b1;

        const int64_t Kb_this = (i_kl == K_layers - 1)
                                    ? Kb_last_layer
                                    : Kb_per_layer;
        int64_t br_use = std::min<int64_t>(brcount, Kb_this - i_k);
        if (br_use <= 0) continue;

        // C destination:
        //   bf16_reduce (any K_layers) or K_layers==1 -> per-thread Ctile
        //   legacy int32 path, K_layers>1             -> int32 scratch
        int32_t* c_block;
        if (bf16_reduce || K_layers == 1) {
          c_block = Ctile;
        } else {
          c_block = (int32_t*)scratch_base +
                    i_kl * layer_step +
                    (i_mb * Nb + i_nb) * tile_size;
        }

        // Swap tilecfg if entering a band that needs a different config.
        if (!all_rem && is_rem && k_b0 && k_b0->tilecfg)
          k_b0->tilecfg(nullptr);

        // BRGEMM u8×s8 -> i32.
        //   bf16_reduce: always beta=0 (each partial goes to stack Ctile).
        //   legacy:      beta0 on first i_k, beta1 on subsequent.
        libxsmm_gemm_param gp;
        unsigned long long count_ull = (unsigned long long)br_use;
        gp.op.tertiary = &count_ull;
        gp.a.primary = (void*)(W + (i_nb * Kb + i_kl * Kb_per_layer + i_k)
                               * bk * bn);
        const int64_t kb_off = i_kl * Kb_per_layer + i_k;
        gp.b.primary = blocked_input
            ? (void*)(X + (i_mb * Kb + kb_off) * bm_full * bk)
            : (void*)(X + row_off * K + kb_off * bk);
        gp.c.primary = (void*)c_block;

        if (bf16_reduce || (K_layers == 1 && !single_iter)) {
          // Always beta=0: fresh Ctile per BRGEMM call (consumed immediately).
          if (br_use == brcount) {
            k_b0->brgemm(&gp);
          } else {
            const auto& kt = fetch_int8(bm_use, br_use, /*beta0=*/true);
            kt.brgemm(&gp);
          }
        } else {
          if (br_use == brcount) {
            if (i_k == 0) k_b0->brgemm(&gp);
            else          k_b1->brgemm(&gp);
          } else {
            const auto& kt = fetch_int8(bm_use, br_use, /*beta0=*/(i_k == 0));
            kt.brgemm(&gp);
          }
        }

        // Restore hoisted tilecfg if we swapped above.
        if (!all_rem && is_rem && k_hoisted && k_hoisted->tilecfg)
          k_hoisted->tilecfg(nullptr);

        // ---- Post-BRGEMM dequant / accumulate ----
        if (bf16_reduce) {
          // Dequant Ctile (int32) → fp32, then store/accumulate to bf16 scratch.
          // No comp subtraction here — comp is over full K and must be applied
          // exactly once in the final reduction pass.  No bias either.
          at::BFloat16* sc_tile = (at::BFloat16*)scratch_base +
              i_kl * layer_step + (i_mb * Nb + i_nb) * tile_size;

          for (int m = 0; m < bm_use; ++m) {
            const __m512 vas = _mm512_set1_ps(AS[row_off + m]);
            at::BFloat16* dst = sc_tile + m * bn;
            for (int nc = 0; nc < bn; nc += 32) {
              __m512i vc0 = _mm512_load_si512((const __m512i*)(Ctile + m * bn + nc));
              __m512i vc1 = _mm512_load_si512((const __m512i*)(Ctile + m * bn + nc + 16));
              __m512 vws0 = _mm512_loadu_ps(WS + i_nb * bn + nc);
              __m512 vws1 = _mm512_loadu_ps(WS + i_nb * bn + nc + 16);
              __m512 vf0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(vc0), vas), vws0);
              __m512 vf1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(vc1), vas), vws1);

              if (i_k == 0) {
                __m512i vout = (__m512i)_mm512_cvtne2ps_pbh(vf1, vf0);
                _mm512_storeu_si512((__m512i*)(dst + nc), vout);
              } else {
                __m512i existing = _mm512_loadu_si512((const __m512i*)(dst + nc));
                __m512 ex0 = _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(existing, 0));
                __m512 ex1 = _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(existing, 1));
                vf0 = _mm512_add_ps(vf0, ex0);
                vf1 = _mm512_add_ps(vf1, ex1);
                __m512i vout = (__m512i)_mm512_cvtne2ps_pbh(vf1, vf0);
                _mm512_storeu_si512((__m512i*)(dst + nc), vout);
              }
            }
          }
        } else if (K_layers == 1 && !single_iter) {
          // KBF>1 bf16-accumulate: dequant each partial (beta=0) to bf16,
          // accumulate across i_k iterations in the output buffer directly.
          // Compensation and bias applied only on the final i_k.
          const bool last_ik = (i_k + brcount >= Kb_per_layer);
          at::BFloat16* out_tile = Y + row_off * N + i_nb * bn;

          for (int m = 0; m < bm_use; ++m) {
            const __m512 vas = _mm512_set1_ps(AS[row_off + m]);
            at::BFloat16* dst = out_tile + m * N;
            for (int nc = 0; nc < bn; nc += 32) {
              __m512i vc0 = _mm512_load_si512((const __m512i*)(Ctile + m * bn + nc));
              __m512i vc1 = _mm512_load_si512((const __m512i*)(Ctile + m * bn + nc + 16));
              __m512 vws0 = _mm512_loadu_ps(WS + i_nb * bn + nc);
              __m512 vws1 = _mm512_loadu_ps(WS + i_nb * bn + nc + 16);
              __m512 vf0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(vc0), vas), vws0);
              __m512 vf1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(vc1), vas), vws1);

              if (i_k == 0) {
                // First partial: store directly (no accumulate).
                __m512i vout = (__m512i)_mm512_cvtne2ps_pbh(vf1, vf0);
                _mm512_storeu_si512((__m512i*)(dst + nc), vout);
              } else {
                // Accumulate with existing bf16 output.
                __m512i existing = _mm512_loadu_si512((const __m512i*)(dst + nc));
                __m512 ex0 = _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(existing, 0));
                __m512 ex1 = _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(existing, 1));
                vf0 = _mm512_add_ps(vf0, ex0);
                vf1 = _mm512_add_ps(vf1, ex1);
                if (last_ik) {
                  // Final iteration: subtract comp, add bias.
                  __m512 vcomp0 = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                      (const __m512i*)(COMP + i_nb * bn + nc)));
                  __m512 vcomp1 = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                      (const __m512i*)(COMP + i_nb * bn + nc + 16)));
                  vf0 = _mm512_sub_ps(vf0, _mm512_mul_ps(vas, _mm512_mul_ps(vcomp0, vws0)));
                  vf1 = _mm512_sub_ps(vf1, _mm512_mul_ps(vas, _mm512_mul_ps(vcomp1, vws1)));
                  if (has_bias) {
                    vf0 = _mm512_add_ps(vf0, _mm512_loadu_ps(bias_f32 + i_nb * bn + nc));
                    vf1 = _mm512_add_ps(vf1, _mm512_loadu_ps(bias_f32 + i_nb * bn + nc + 16));
                  }
                }
                __m512i vout = (__m512i)_mm512_cvtne2ps_pbh(vf1, vf0);
                _mm512_storeu_si512((__m512i*)(dst + nc), vout);
              }
            }
          }
          // Post-ops only after final accumulation.
          if (last_ik && !post_op_ids.empty()) {
            int buf_idx = 0;
            for (int64_t op : post_op_ids) {
              const auto& f = PostOpCache::instance().get(
                  bm_use, bn, N, bn, LIBXSMM_DATATYPE_BF16, op);
              if (!f.valid()) continue;
              void* c_out = (void*)(Y + row_off * N + i_nb * bn);
              if (f.type == FusedPostOp::BINARY_ADD ||
                  f.type == FusedPostOp::BINARY_MUL) {
                const void* buf_ptr = nullptr;
                if (buf_idx < (int)post_op_buffers.size()) {
                  const at::Tensor& buf = post_op_buffers[buf_idx];
                  if (buf.is_contiguous() && buf.numel() >= M * N) {
                    buf_ptr = (const char*)buf.data_ptr() +
                              (row_off * N + i_nb * bn) * sizeof(at::BFloat16);
                  }
                }
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), buf_ptr);
                buf_idx++;
              } else {
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), nullptr);
              }
            }
          }
        } else if (K_layers == 1 && (i_k + brcount >= Kb_per_layer)) {
          // Legacy path: inline dequant to output (block hot in L1).
          if (has_bias) {
            scale_and_store_bf16<true>(
                c_block, bm_use, bn,
                AS + row_off, WS + i_nb * bn, COMP + i_nb * bn,
                bias_f32 + i_nb * bn,
                Y + row_off * N + i_nb * bn, N);
          } else {
            scale_and_store_bf16<false>(
                c_block, bm_use, bn,
                AS + row_off, WS + i_nb * bn, COMP + i_nb * bn,
                nullptr,
                Y + row_off * N + i_nb * bn, N);
          }
          // Post-ops inline (output block hot in L1).
          if (!post_op_ids.empty()) {
            int buf_idx = 0;
            for (int64_t op : post_op_ids) {
              const auto& f = PostOpCache::instance().get(
                  bm_use, bn, N, bn, LIBXSMM_DATATYPE_BF16, op);
              if (!f.valid()) continue;
              void* c_out = (void*)(Y + row_off * N + i_nb * bn);
              if (f.type == FusedPostOp::BINARY_ADD ||
                  f.type == FusedPostOp::BINARY_MUL) {
                const void* buf_ptr = nullptr;
                if (buf_idx < (int)post_op_buffers.size()) {
                  const at::Tensor& buf = post_op_buffers[buf_idx];
                  if (buf.is_contiguous() && buf.numel() >= M * N) {
                    buf_ptr = (const char*)buf.data_ptr() +
                              (row_off * N + i_nb * bn) * sizeof(at::BFloat16);
                  }
                }
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), buf_ptr);
                buf_idx++;
              } else {
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), nullptr);
              }
            }
          }
        }
      }
    }
    if (k_hoisted && k_hoisted->tilerelease) k_hoisted->tilerelease(nullptr);
  }

  // ---- K-layer reduction (only when K_layers > 1) ---------------------------
  if (K_layers > 1) {
    if (bf16_reduce) {
      // BF16 reduction: sum bf16 scratch across K_layers, subtract comp,
      // add bias → output.  Comp is applied here (once) because it covers
      // the full K dimension and cannot be split across layers.
#pragma omp parallel
      {
        const int nth = omp_get_num_threads();
        const int ith = omp_get_thread_num();
        const int64_t total_tiles = Mb * Nb;
        const int64_t block_t = (total_tiles + nth - 1) / nth;
        const int64_t t0 = ith * block_t;
        const int64_t t1 = std::min(total_tiles, t0 + block_t);

        for (int64_t t = t0; t < t1; ++t) {
          const int64_t i_mb = t / Nb;
          const int64_t i_nb = t % Nb;
          const bool is_rem  = (bm_rem > 0 && i_mb == Mb_full);
          const int  bm_use  = is_rem ? (int)bm_rem : bm_full;
          const int64_t row_off = is_rem ? (Mb_full * bm_full)
                                          : (i_mb * bm_full);

          assert(bn % 32 == 0 && "bf16 reduction requires bn multiple of 32");

          at::BFloat16* out_row = Y + row_off * N + i_nb * bn;
          const at::BFloat16* sc0 = (const at::BFloat16*)scratch_base +
                                    (i_mb * Nb + i_nb) * tile_size;

          for (int mm = 0; mm < bm_use; ++mm) {
            const __m512 vas = _mm512_set1_ps(AS[row_off + mm]);
            for (int nc = 0; nc < bn; nc += 32) {
              const at::BFloat16* src = sc0 + mm * bn + nc;
              // Precompute comp * Ws for this 32-col chunk.
              const __m512 vcomp_f0 = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                  (const __m512i*)(COMP + i_nb * bn + nc)));
              const __m512 vcomp_f1 = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                  (const __m512i*)(COMP + i_nb * bn + nc + 16)));
              const __m512 vws0 = _mm512_loadu_ps(WS + i_nb * bn + nc);
              const __m512 vws1 = _mm512_loadu_ps(WS + i_nb * bn + nc + 16);

              // Load first layer's bf16 → fp32.
              __m512i raw0 = _mm512_loadu_si512((const __m512i*)src);
              __m512 acc0 = _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(raw0, 0));
              __m512 acc1 = _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(raw0, 1));
              // Sum remaining layers.
              for (int kl = 1; kl < K_layers; ++kl) {
                const at::BFloat16* p = src + kl * layer_step;
                __m512i raw = _mm512_loadu_si512((const __m512i*)p);
                acc0 = _mm512_add_ps(acc0,
                    _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(raw, 0)));
                acc1 = _mm512_add_ps(acc1,
                    _mm512_cvtpbh_ps((__m256bh)_mm512_extracti32x8_epi32(raw, 1)));
              }
              // Subtract comp * As[m] * Ws[n], add bias, store bf16.
              acc0 = _mm512_sub_ps(acc0, _mm512_mul_ps(vas, _mm512_mul_ps(vcomp_f0, vws0)));
              acc1 = _mm512_sub_ps(acc1, _mm512_mul_ps(vas, _mm512_mul_ps(vcomp_f1, vws1)));
              if (has_bias) {
                acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(bias_f32 + i_nb * bn + nc));
                acc1 = _mm512_add_ps(acc1, _mm512_loadu_ps(bias_f32 + i_nb * bn + nc + 16));
              }
              __m512i vout = (__m512i)_mm512_cvtne2ps_pbh(acc1, acc0);
              _mm512_storeu_si512((__m512i*)(out_row + mm * N + nc), vout);
            }
          }
          // Post-ops for this tile (output hot in L1).
          if (!post_op_ids.empty()) {
            int buf_idx = 0;
            for (int64_t op : post_op_ids) {
              const auto& f = PostOpCache::instance().get(
                  bm_use, bn, N, bn, LIBXSMM_DATATYPE_BF16, op);
              if (!f.valid()) continue;
              void* c_out = (void*)out_row;
              if (f.type == FusedPostOp::BINARY_ADD ||
                  f.type == FusedPostOp::BINARY_MUL) {
                const void* buf_ptr = nullptr;
                if (buf_idx < (int)post_op_buffers.size()) {
                  const at::Tensor& buf = post_op_buffers[buf_idx];
                  if (buf.is_contiguous() && buf.numel() >= M * N) {
                    buf_ptr = (const char*)buf.data_ptr() +
                              (row_off * N + i_nb * bn) * sizeof(at::BFloat16);
                  }
                }
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), buf_ptr);
                buf_idx++;
              } else {
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), nullptr);
              }
            }
          }
        }
      }
    } else {
      // Legacy INT32 reduction: sum int32 across K_layers, then dequant.
#pragma omp parallel
      {
        const int nth = omp_get_num_threads();
        const int ith = omp_get_thread_num();
        const int64_t total_tiles = Mb * Nb;
        const int64_t block_t = (total_tiles + nth - 1) / nth;
        const int64_t t0 = ith * block_t;
        const int64_t t1 = std::min(total_tiles, t0 + block_t);

        for (int64_t t = t0; t < t1; ++t) {
          const int64_t i_mb = t / Nb;
          const int64_t i_nb = t % Nb;
            const bool is_rem  = (bm_rem > 0 && i_mb == Mb_full);
            const int  bm_use  = is_rem ? (int)bm_rem : bm_full;
            const int64_t row_off = is_rem ? (Mb_full * bm_full)
                                            : (i_mb * bm_full);

            const int32_t* sc0 = (const int32_t*)scratch_base +
                                 (i_mb * Nb + i_nb) * tile_size;
            assert(bn % 32 == 0 && "fused reduction requires bn multiple of 32");

            at::BFloat16* out_row = Y + row_off * N + i_nb * bn;
            for (int mm = 0; mm < bm_use; ++mm) {
              const __m512 vas = _mm512_set1_ps(AS[row_off + mm]);
              for (int nc = 0; nc < bn; nc += 32) {
                const int32_t* src_row = sc0 + mm * bn + nc;
                __m512i a0 = _mm512_load_si512((const __m512i*)(src_row));
                __m512i a1 = _mm512_load_si512((const __m512i*)(src_row + 16));
                for (int kl = 1; kl < K_layers; ++kl) {
                  const int32_t* p = src_row + kl * layer_step;
                  a0 = _mm512_add_epi32(a0, _mm512_load_si512((const __m512i*)(p)));
                  a1 = _mm512_add_epi32(a1, _mm512_load_si512((const __m512i*)(p + 16)));
                }
                const __m512i vcomp0 = _mm512_loadu_si512(
                    (const __m512i*)(COMP + i_nb * bn + nc));
                const __m512i vcomp1 = _mm512_loadu_si512(
                    (const __m512i*)(COMP + i_nb * bn + nc + 16));
                __m512 vf0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0, vcomp0));
                __m512 vf1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1, vcomp1));
                const __m512 vws0 = _mm512_loadu_ps(WS + i_nb * bn + nc);
                const __m512 vws1 = _mm512_loadu_ps(WS + i_nb * bn + nc + 16);
                if (has_bias) {
                  __m512 vbias0 = _mm512_loadu_ps(bias_f32 + i_nb * bn + nc);
                  __m512 vbias1 = _mm512_loadu_ps(bias_f32 + i_nb * bn + nc + 16);
                  vf0 = _mm512_fmadd_ps(_mm512_mul_ps(vf0, vas), vws0, vbias0);
                  vf1 = _mm512_fmadd_ps(_mm512_mul_ps(vf1, vas), vws1, vbias1);
                } else {
                  vf0 = _mm512_mul_ps(_mm512_mul_ps(vf0, vas), vws0);
                  vf1 = _mm512_mul_ps(_mm512_mul_ps(vf1, vas), vws1);
                }
                __m512i vout = (__m512i)_mm512_cvtne2ps_pbh(vf1, vf0);
                _mm512_storeu_si512((__m512i*)(out_row + mm * N + nc), vout);
              }
            }
          // Post-ops for this tile.
          if (!post_op_ids.empty()) {
            int buf_idx = 0;
            for (int64_t op : post_op_ids) {
              const auto& f = PostOpCache::instance().get(
                  bm_use, bn, N, bn, LIBXSMM_DATATYPE_BF16, op);
              if (!f.valid()) continue;
              void* c_out = (void*)out_row;
              if (f.type == FusedPostOp::BINARY_ADD ||
                  f.type == FusedPostOp::BINARY_MUL) {
                const void* buf_ptr = nullptr;
                if (buf_idx < (int)post_op_buffers.size()) {
                  const at::Tensor& buf = post_op_buffers[buf_idx];
                  if (buf.is_contiguous() && buf.numel() >= M * N) {
                    buf_ptr = (const char*)buf.data_ptr() +
                              (row_off * N + i_nb * bn) * sizeof(at::BFloat16);
                  }
                }
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), buf_ptr);
                buf_idx++;
              } else {
                apply_fused_postop(f, c_out, bm_use, bn,
                                   sizeof(at::BFloat16), nullptr);
              }
            }
          }
          }
        }
      }
  }

  if (prof_enabled) {
    const double elapsed = omp_get_wtime() - t0_prof;
    // INT8: read A_u8[M,K] + read W_s8[N,K] + write Y_bf16[M,N]
    const int64_t bytes_per_call =
        (int64_t)M * K * 1 + (int64_t)N * K * 1 + (int64_t)M * N * 2;
    GemmProfiler::instance().record(M, N, K, elapsed, K_layers, kbf,
                                    bytes_per_call,
                                    blocked_input, /*blocked_output=*/false);
  }
}

// ===========================================================================
// sfc_ca_gemm_execute_int8_only  (GEMM-only: u8 × s8 → i32, no quant/dequant)
//
//   Same SFC-CA traversal and BRGEMM as sfc_ca_gemm_execute_int8 but:
//     - Input is already uint8 (no per-token quantization)
//     - Output is int32 (no dequant / scale_and_store_bf16)
//     - K-layer reduction is performed in int32 (sum across layers)
//
//   Use for bare GEMM throughput measurement.
// ===========================================================================
inline void sfc_ca_gemm_execute_int8_only(
    const at::Tensor& x_u8,
    const PrepackedWeightInt8& pw,
    at::Tensor& out_i32,
    bool blocked_input = false) {
  if (blocked_input) {
    TORCH_CHECK(x_u8.is_contiguous() && x_u8.dim() == 4,
                "sfc_ca_int8_gemm_only: blocked_input requires 4D contiguous "
                "uint8 [Mb,Kb,bm,bk]");
  } else {
    TORCH_CHECK(x_u8.is_contiguous() && x_u8.dim() == 2,
                "sfc_ca_int8_gemm_only: x must be 2D contiguous uint8");
  }
  TORCH_CHECK(x_u8.scalar_type() == at::kByte,
              "sfc_ca_int8_gemm_only: x must be uint8");
  TORCH_CHECK(out_i32.scalar_type() == at::kInt,
              "sfc_ca_int8_gemm_only: out must be int32");

  int64_t M, K;
  if (blocked_input) {
    M = x_u8.size(0) * x_u8.size(2);
    K = x_u8.size(1) * x_u8.size(3);
  } else {
    M = x_u8.size(0);
    K = x_u8.size(1);
  }
  const int64_t N = pw.N;
  TORCH_CHECK(K == pw.K, "sfc_ca_int8_gemm_only: K mismatch x=", K,
              " vs pw=", pw.K);

  const int bm_full = SFC_BM_I8, bn = pw.bn, bk = pw.bk;
  const int64_t Nb = pw.Nb, Kb = pw.Kb;

  const int64_t Mb_full = M / bm_full;
  const int64_t bm_rem  = blocked_input ? 0 : (M % bm_full);
  const int64_t Mb      = Mb_full + (bm_rem > 0 ? 1 : 0);
  if (blocked_input) {
    TORCH_CHECK(M % bm_full == 0,
                "sfc_ca_int8_gemm_only: blocked_input requires M % bm == 0 "
                "(M=", M, ", bm=", bm_full, ")");
  }

  // K-layers / kbf config (same logic as full path).
  int pred_kbf = 1, pred_K_layers = 1;
  if (M <= 4) {
    pred_kbf = 1; pred_K_layers = 1;
  } else if (USE_ROOFLINE) {
    predict_config_roofline_simple((long long)N, (long long)M, (long long)K,
                                   &pred_kbf, &pred_K_layers);
  } else {
    predict_config_knn((int)N, (int)M, (int)K, &pred_kbf, &pred_K_layers);
  }
  static const int kl_over  = env2int("SGLANG_SFC_KLAYERS", 0);
  static const int kbf_over = env2int("SGLANG_SFC_KBF", 0);
  int K_layers = (kl_over > 0) ? kl_over : pred_K_layers;
  int kbf      = (kbf_over > 0) ? kbf_over : pred_kbf;
  K_layers = (int)std::min<int64_t>(std::max(1, K_layers),
                                    std::max<int64_t>(1, Kb));
  K_layers = std::min(K_layers, MAX_K_LAYERS);
  if (kbf < 1) kbf = 1;
  const int64_t Kb_per_layer  = (Kb + K_layers - 1) / K_layers;
  const int64_t Kb_last_layer = Kb - (K_layers - 1) * Kb_per_layer;
  const int64_t brcount = std::max<int64_t>(
      1, (Kb_per_layer + kbf - 1) / kbf);
  const bool single_iter = (brcount >= Kb_per_layer);

  const uint8_t* X = x_u8.data_ptr<uint8_t>();
  const int8_t*  W = pw.blocked.data_ptr<int8_t>();
  int32_t*       Y = out_i32.data_ptr<int32_t>();

  // SFC index map.
  const auto& sfc_map = SfcIndexMapCache::instance().get((uint32_t)Mb, (uint32_t)Nb);

  // Kernel fetch.
  const int64_t lda_eff = blocked_input ? (int64_t)bk : K;
  auto fetch_int8 = [&](int bm_use, int64_t br_use, bool beta0)
      -> const Int8CachedKernels& {
    Int8KernelKey kkey{bm_use, bn, bk, /*lda=*/lda_eff, /*ldc=*/bn,
                       br_use, beta0, blocked_input};
    return Int8KernelCache::instance().get_brgemm(kkey);
  };

  const Int8CachedKernels* kf_b0 = nullptr;
  const Int8CachedKernels* kf_b1 = nullptr;
  const Int8CachedKernels* kr_b0 = nullptr;
  const Int8CachedKernels* kr_b1 = nullptr;
  if (Mb_full > 0) {
    kf_b0 = &fetch_int8(bm_full, brcount, true);
    if (!single_iter) kf_b1 = &fetch_int8(bm_full, brcount, false);
  }
  if (bm_rem > 0) {
    kr_b0 = &fetch_int8((int)bm_rem, brcount, true);
    if (!single_iter) kr_b1 = &fetch_int8((int)bm_rem, brcount, false);
  }
  const bool all_rem = (Mb_full == 0 && bm_rem > 0);
  const Int8CachedKernels* k_hoisted = all_rem ? kr_b0 : kf_b0;

  // K-layer scratch.
  void* scratch_base = nullptr;
  const int64_t tile_size = (int64_t)bm_full * bn;
  const int64_t layer_step = Mb * Nb * tile_size;
  if (K_layers > 1) {
    size_t bytes = (size_t)K_layers * (size_t)layer_step * sizeof(int32_t);
    scratch_base = ScratchPool::instance().get(bytes);
  }

  // Main BRGEMM pass.
#pragma omp parallel
  {
    if (k_hoisted && k_hoisted->tilecfg) k_hoisted->tilecfg(nullptr);

    alignas(64) int32_t Ctile[MAX_BM_I8 * MAX_BN_I8];

    for (int64_t i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
#pragma omp for nowait schedule(static)
      for (int64_t i_sfc = 0; i_sfc < Mb * Nb * K_layers; ++i_sfc) {
        const int64_t i_kl  = i_sfc / (Mb * Nb);
        const int64_t s_idx = i_sfc % (Mb * Nb);
        const int64_t i_mb  = sfc_map.m_indices[s_idx];
        const int64_t i_nb  = sfc_map.n_indices[s_idx];

        const bool is_rem    = (bm_rem > 0 && i_mb == Mb_full);
        const int   bm_use   = is_rem ? (int)bm_rem : bm_full;
        const int64_t row_off = is_rem ? (Mb_full * bm_full) : (i_mb * bm_full);
        const Int8CachedKernels* k_b0 = is_rem ? kr_b0 : kf_b0;
        const Int8CachedKernels* k_b1 = is_rem ? kr_b1 : kf_b1;

        const int64_t Kb_this = (i_kl == K_layers - 1)
                                    ? Kb_last_layer : Kb_per_layer;
        int64_t br_use = std::min<int64_t>(brcount, Kb_this - i_k);
        if (br_use <= 0) continue;

        int32_t* c_block;
        bool use_stack = (K_layers == 1);
        if (use_stack) {
          c_block = Ctile;
        } else {
          c_block = (int32_t*)scratch_base +
                    i_kl * layer_step +
                    (i_mb * Nb + i_nb) * tile_size;
        }

        if (!all_rem && is_rem && k_b0 && k_b0->tilecfg)
          k_b0->tilecfg(nullptr);

        libxsmm_gemm_param gp;
        unsigned long long count_ull = (unsigned long long)br_use;
        gp.op.tertiary = &count_ull;
        gp.a.primary = (void*)(W + (i_nb * Kb + i_kl * Kb_per_layer + i_k)
                               * bk * bn);
        const int64_t kb_off = i_kl * Kb_per_layer + i_k;
        gp.b.primary = blocked_input
            ? (void*)(X + (i_mb * Kb + kb_off) * bm_full * bk)
            : (void*)(X + row_off * K + kb_off * bk);
        gp.c.primary = (void*)c_block;

        if (br_use == brcount) {
          if (i_k == 0) k_b0->brgemm(&gp);
          else          k_b1->brgemm(&gp);
        } else {
          const auto& kt = fetch_int8(bm_use, br_use, (i_k == 0));
          kt.brgemm(&gp);
        }

        if (!all_rem && is_rem && k_hoisted && k_hoisted->tilecfg)
          k_hoisted->tilecfg(nullptr);

        // K_layers==1: store tile directly to output (row-major, stride N).
        if (K_layers == 1 && (i_k + brcount >= Kb_per_layer)) {
          for (int m = 0; m < bm_use; ++m) {
            memcpy(Y + (row_off + m) * N + i_nb * bn,
                   Ctile + m * bn, bn * sizeof(int32_t));
          }
        }
      }
    }
    if (k_hoisted && k_hoisted->tilerelease) k_hoisted->tilerelease(nullptr);
  }

  // K-layer reduction (int32 sum across layers → output int32).
  if (K_layers > 1) {
#pragma omp parallel for schedule(static) collapse(2)
    for (int64_t i_mb = 0; i_mb < Mb; ++i_mb) {
      for (int64_t i_nb = 0; i_nb < Nb; ++i_nb) {
        const bool is_rem  = (bm_rem > 0 && i_mb == Mb_full);
        const int  bm_use  = is_rem ? (int)bm_rem : bm_full;
        const int64_t row_off = is_rem ? (Mb_full * bm_full)
                                        : (i_mb * bm_full);
        const int32_t* sc0 = (const int32_t*)scratch_base +
                             (i_mb * Nb + i_nb) * tile_size;
        for (int mm = 0; mm < bm_use; ++mm) {
          const int32_t* src_row = sc0 + mm * bn;
          int32_t* dst = Y + (row_off + mm) * N + i_nb * bn;
          __m512i a0 = _mm512_load_si512((const __m512i*)(src_row));
          __m512i a1 = _mm512_load_si512((const __m512i*)(src_row + 16));
          for (int kl = 1; kl < K_layers; ++kl) {
            const int32_t* p = src_row + kl * layer_step;
            a0 = _mm512_add_epi32(a0, _mm512_load_si512((const __m512i*)(p)));
            a1 = _mm512_add_epi32(a1, _mm512_load_si512((const __m512i*)(p + 16)));
          }
          _mm512_storeu_si512((__m512i*)(dst), a0);
          _mm512_storeu_si512((__m512i*)(dst + 16), a1);
        }
      }
    }
  }
}

}  // namespace sfc_ca
}  // namespace sgl_kernel
