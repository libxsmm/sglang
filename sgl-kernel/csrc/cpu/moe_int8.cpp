#include "common.h"
#include "gemm.h"
#include "moe.h"
#include "sfc_ca/moe_libxsmm_int8.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {

// Region-level wall-clock TFLOPS profiler hooks (phase 3.6). All no-ops when
// the SFC-CA backend is not compiled in. region_begin/region_end run on the
// main thread around each parallel_2d GEMM region; add_flops runs per tile
// (both the libxsmm and oneDNN baseline paths) so the baseline is profiled
// with the exact same machinery.
inline void moe_profile_region_begin() {
#ifdef SGL_KERNEL_HAS_SFC_CA
  sgl_kernel::sfc_ca::moe::MoeGemmProfiler::instance().region_begin();
#endif
}

inline void moe_profile_region_end(int stage) {
#ifdef SGL_KERNEL_HAS_SFC_CA
  sgl_kernel::sfc_ca::moe::MoeGemmProfiler::instance().region_end(stage);
#else
  (void)stage;
#endif
}

inline void moe_profile_add_flops(int64_t M, int64_t N, int64_t K) {
#ifdef SGL_KERNEL_HAS_SFC_CA
  sgl_kernel::sfc_ca::moe::MoeGemmProfiler::instance().add_flops(M, N, K);
#else
  (void)M;
  (void)N;
  (void)K;
#endif
}

// ---------------------------------------------------------------------------
// INT8 tile BRGEMM dispatch: LIBXSMM (SFC-CA backend) or oneDNN/AMX (default).
//
// The default VNNI-4 packed weight layout ([K/4][BLOCK_N][4] int8, leading
// dim BLOCK_N) is bit-compatible with LIBXSMM's VNNI-A operand, so no
// re-packing is needed. LIBXSMM is used only for full BLOCK_N tiles (always
// true here: pack_vnni<int8_t> requires N == BLOCK_N). Both produce the same
// u8 x s8 -> i32 accumulator consumed by silu_and_mul / scale_C.
// ---------------------------------------------------------------------------
inline void moe_tile_brgemm_i8(
    int64_t M, int64_t N, int64_t K, int64_t lda, int64_t ldb, int64_t ldc,
    const uint8_t* __restrict__ A, const int8_t* __restrict__ B,
    int32_t* __restrict__ C, bool use_xsmm) {
  moe_profile_add_flops(M, N, K);
#ifdef SGL_KERNEL_HAS_SFC_CA
  if (use_xsmm && N == block_size_n()) {
    sgl_kernel::sfc_ca::moe::moe_int8_brgemm(M, N, K, /*ld_act=*/lda, ldc, A, B, C);
    return;
  }
#endif
  at::native::cpublas::brgemm(M, N, K, lda, ldb, ldc, /*add_C=*/false, A, B, C);
}

inline bool moe_libxsmm_enabled() {
#ifdef SGL_KERNEL_HAS_SFC_CA
  return sgl_kernel::sfc_ca::moe::use_libxsmm_moe();
#else
  return false;
#endif
}

// Upfront single-threaded JIT/cache warmup of every tile shape a stage will
// dispatch (m_size in [1, BLOCK_M], fixed n/K/ldb/ldc). Mirrors the dense INT8
// path resolving all kernel pointers before its parallel region: no kernel is
// JITed concurrently from OMP workers and the global cache is warm before the
// loop, so each worker's first lock-free-memo fill is a pure read. No-op on the
// oneDNN path.
inline void moe_brgemm_prewarm(
    bool use_xsmm, int64_t n, int64_t K, int64_t ldb, int64_t ldc,
    int64_t m_lo, int64_t m_hi) {
#ifdef SGL_KERNEL_HAS_SFC_CA
  if (use_xsmm) {
    sgl_kernel::sfc_ca::moe::moe_int8_prewarm(n, K, ldb, ldc, m_lo, m_hi);
  }
#else
  (void)use_xsmm; (void)n; (void)K; (void)ldb; (void)ldc; (void)m_lo; (void)m_hi;
#endif
}

// End-of-parallel-region AMX tile-config release. On the libxsmm path this
// releases the cached tile-config configured by phase 3.2 (no-op when tile
// config caching is disabled). On the oneDNN path it releases oneDNN's tiles.
inline void moe_brgemm_region_end(bool use_xsmm) {
#ifdef SGL_KERNEL_HAS_SFC_CA
  if (use_xsmm) {
    sgl_kernel::sfc_ca::moe::moe_int8_region_end();
    return;
  }
#endif
  at::native::cpublas::brgemm_release();
}

// Whether to use the Gilbert SFC inner tile-traversal on the SFC-CA path. When
// off (SGLANG_SFC_CA_MOE_SFC_TRAVERSAL=0) the gather-free loops fall back to
// plain row-major loop_2d order (the same the default oneDNN/AMX path uses),
// while STILL using the libxsmm BRGEMM and the stage-1 pre-gather hoist. This
// isolates whether the SFC traversal + index-map lookup is a bottleneck.
inline bool moe_sfc_traversal_enabled(bool use_xsmm) {
#ifdef SGL_KERNEL_HAS_SFC_CA
  return use_xsmm && sgl_kernel::sfc_ca::moe::moe_use_sfc() &&
         sgl_kernel::sfc_ca::moe::moe_use_sfc_traversal();
#else
  (void)use_xsmm;
  return false;
#endif
}

// Whether to take the experimental fused_experts stage-1 SFC path. Stage 1
// normally gathers routed activation rows into a thread-local buffer per mb
// (relying on loop_2d's mb-major order). When this is on, we instead pre-gather
// all rows into a sorted [num_tokens_post_pad, K] buffer in one upfront
// parallel pass, making stage 1 gather-free and thus SFC-eligible like stage 2.
// Requires both SFC and the stage-1 opt-in. Default off (see header toggle).
inline bool moe_sfc_stage1_enabled(bool use_xsmm) {
#ifdef SGL_KERNEL_HAS_SFC_CA
  return use_xsmm && sgl_kernel::sfc_ca::moe::moe_use_sfc() &&
         sgl_kernel::sfc_ca::moe::moe_use_sfc_stage1();
#else
  (void)use_xsmm;
  return false;
#endif
}

template <typename scalar_t, int BLOCK_N>
inline void silu_and_mul(
    scalar_t* __restrict__ C,
    const int32_t* __restrict__ C0,  // x: x0, x1
    const int32_t* __restrict__ C1,  // y: y0, y1
    const float* __restrict__ As,
    const float* __restrict__ Bs0,
    const float* __restrict__ Bs1,
    const int32_t* __restrict__ Bcomp0,
    const int32_t* __restrict__ Bcomp1,
    int64_t m_size,
    int64_t N) {
#if defined(CPU_CAPABILITY_AVX512)
  constexpr int COLS = BLOCK_N / 16;
  static_assert(COLS % 2 == 0);

  __m512 vc0[COLS];
  __m512 vc1[COLS];
  __m512i vcomp0[COLS];
  __m512i vcomp1[COLS];
  __m512 vas;
  __m512 vbs0[COLS];
  __m512 vbs1[COLS];

  auto load_scale_and_comp = [&](auto col) {
    vcomp0[col] = _mm512_loadu_si512(Bcomp0 + col * 16);
    vcomp1[col] = _mm512_loadu_si512(Bcomp1 + col * 16);
    vbs0[col] = _mm512_loadu_ps(Bs0 + col * 16);
    vbs1[col] = _mm512_loadu_ps(Bs1 + col * 16);
  };
  Unroll<COLS>{}(load_scale_and_comp);

  auto scalec = [&](auto col, int64_t m) {
    // update As
    vas = _mm512_set1_ps(As[m]);
    // C = As * (C - Bcomp) * Bs
    __m512i vc32_0 = _mm512_loadu_si512(C0 + m * BLOCK_N + col * 16);
    __m512i vc32_1 = _mm512_loadu_si512(C1 + m * BLOCK_N + col * 16);
    vc0[col] = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc32_0, vcomp0[col]));
    vc1[col] = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc32_1, vcomp1[col]));
    vc0[col] = _mm512_mul_ps(_mm512_mul_ps(vc0[col], vas), vbs0[col]);
    vc1[col] = _mm512_mul_ps(_mm512_mul_ps(vc1[col], vas), vbs1[col]);
  };

  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  const fVec one = fVec(1.f);
  auto silu_and_mul = [&](auto col) {
    fVec x = fVec(vc0[col]);
    fVec y = fVec(vc1[col]);
    x = x / (one + x.neg().exp_u20());
    vc0[col] = x * y;
  };

  auto storec = [&](auto col, int64_t m) {
    if constexpr (col % 2 == 0) {
      fVec x0 = fVec(vc0[col + 0]);
      fVec x1 = fVec(vc0[col + 1]);
      bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
      out_vec.store(C + m * N + col * 16);
    }
  };

  for (int64_t m = 0; m < m_size; ++m) {
    Unroll<COLS>{}(scalec, m);
    Unroll<COLS>{}(silu_and_mul);
    Unroll<COLS>{}(storec, m);
  }
#else
  TORCH_CHECK(false, "silu_and_mul: scalar path not implemented!");
#endif
}

template <int BLOCK_N>
inline void scale_C(
    float* __restrict__ C,
    const int32_t* __restrict__ Ctmp,
    const float* __restrict__ As,
    const float* __restrict__ Bs,
    const int32_t* __restrict__ Bcomp,
    int64_t m_size) {
#if defined(CPU_CAPABILITY_AVX512)
  constexpr int COLS = BLOCK_N / 16;
  static_assert(COLS % 2 == 0);

  __m512 vc[COLS];
  __m512i vcomp[COLS];
  __m512 vas;
  __m512 vbs[COLS];

  auto load_scale_and_comp = [&](auto col) {
    vcomp[col] = _mm512_loadu_si512(Bcomp + col * 16);
    vbs[col] = _mm512_loadu_ps(Bs + col * 16);
  };
  Unroll<COLS>{}(load_scale_and_comp);

  auto scalec = [&](auto col, int64_t m) {
    // update As
    vas = _mm512_set1_ps(As[m]);
    // C = As * (C - Bcomp) * Bs
    __m512i vc32 = _mm512_loadu_si512(Ctmp + m * BLOCK_N + col * 16);
    vc[col] = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc32, vcomp[col]));
    vc[col] = _mm512_mul_ps(_mm512_mul_ps(vc[col], vas), vbs[col]);
    _mm512_storeu_ps(C + m * BLOCK_N + col * 16, vc[col]);
  };

  for (int64_t m = 0; m < m_size; ++m) {
    Unroll<COLS>{}(scalec, m);
  }
#else
  TORCH_CHECK(false, "scale_C: scalar path not implemented!");
#endif
}

/// gemm for w13
template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_vnni {
  static inline void apply(
      const uint8_t* __restrict__ A,
      const int8_t* __restrict__ B0,
      const int8_t* __restrict__ B1,
      scalar_t* __restrict__ C,
      const float* __restrict__ As,
      const float* __restrict__ Bs0,
      const float* __restrict__ Bs1,
      const int32_t* __restrict__ Bcomp0,
      const int32_t* __restrict__ Bcomp1,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_vnni<at::BFloat16, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const uint8_t* __restrict__ A,
      const int8_t* __restrict__ B0,
      const int8_t* __restrict__ B1,
      at::BFloat16* __restrict__ C,
      const float* __restrict__ As,
      const float* __restrict__ Bs0,
      const float* __restrict__ Bs1,
      const int32_t* __restrict__ Bcomp0,
      const int32_t* __restrict__ Bcomp1,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;
    static_assert(COLS % 2 == 0);

    __m512i va;
    __m512i vb0[COLS];
    __m512i vb1[COLS];
    __m512i vc0[ROWS * COLS];
    __m512i vc1[ROWS * COLS];
    __m512i vcomp0[COLS];
    __m512i vcomp1[COLS];
    __m512 vas;
    __m512 vbs0[COLS];
    __m512 vbs1[COLS];

    auto loadc = [&](auto i) {
      vc0[i] = _mm512_set1_epi32(0);
      vc1[i] = _mm512_set1_epi32(0);
    };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t K4 = K >> 2;
    const int64_t lda4 = lda >> 2;
    const int64_t ldb4 = ldb;  // ldb * 4 >> 2;
    const int32_t* a_ptr = reinterpret_cast<const int32_t*>(A);
    const int32_t* b0_ptr = reinterpret_cast<const int32_t*>(B0);
    const int32_t* b1_ptr = reinterpret_cast<const int32_t*>(B1);

    auto compute = [&](auto i, int64_t k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = _mm512_set1_epi32(a_ptr[row * lda4 + k]);
      }
      if constexpr (row == 0) {
        vb0[col] = _mm512_loadu_si512(b0_ptr + k * ldb4 + col * 16);
        vb1[col] = _mm512_loadu_si512(b1_ptr + k * ldb4 + col * 16);
      }
      vc0[i] = _mm512_dpbusd_epi32(vc0[i], va, vb0[col]);
      vc1[i] = _mm512_dpbusd_epi32(vc1[i], va, vb1[col]);
    };
    for (int64_t k = 0; k < K4; ++k) {
      Unroll<ROWS * COLS>{}(compute, k);
    }

    auto scalec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      // load a scale
      if constexpr (col == 0) {
        vas = _mm512_set1_ps(As[row]);
      }
      // load b scale and vcomp
      if constexpr (row == 0) {
        vbs0[col] = _mm512_loadu_ps(Bs0 + col * 16);
        vbs1[col] = _mm512_loadu_ps(Bs1 + col * 16);
        vcomp0[col] = _mm512_loadu_si512(Bcomp0 + col * 16);
        vcomp1[col] = _mm512_loadu_si512(Bcomp1 + col * 16);
      }
      __m512 c0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc0[i], vcomp0[col]));
      __m512 c1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc1[i], vcomp1[col]));
      vc0[i] = _mm512_castps_si512(_mm512_mul_ps(_mm512_mul_ps(c0, vas), vbs0[col]));
      vc1[i] = _mm512_castps_si512(_mm512_mul_ps(_mm512_mul_ps(c1, vas), vbs1[col]));
    };
    Unroll<ROWS * COLS>{}(scalec);

    using Vec = at::vec::Vectorized<float>;
    const Vec one = Vec(1.f);
    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;
      // for COLS = 2, 4 use 512bit store
      if constexpr (col % 2 == 0) {
        Vec x0 = _mm512_castsi512_ps(vc0[row * COLS + col + 0]);
        Vec x1 = _mm512_castsi512_ps(vc0[row * COLS + col + 1]);
        Vec y0 = _mm512_castsi512_ps(vc1[row * COLS + col + 0]);
        Vec y1 = _mm512_castsi512_ps(vc1[row * COLS + col + 1]);
        // silu
        x0 = x0 / (one + x0.neg().exp_u20());
        x1 = x1 / (one + x1.neg().exp_u20());
        // mul
        x0 = x0 * y0;
        x1 = x1 * y1;

        _mm512_storeu_si512(
            reinterpret_cast<__m512i*>((C + row * ldc + col * 16)),
            (__m512i)(_mm512_cvtne2ps_pbh(__m512(x1), __m512(x0))));
      }
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_VNNI(MB_SIZE, NB_SIZE)      \
  tinygemm_kernel_vnni<scalar_t, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                  \
      B0 + nb_start * 4,                                   \
      B1 + nb_start * 4,                                   \
      C + mb_start * ldc + nb_start,                       \
      As + mb_start,                                       \
      Bs0 + nb_start,                                      \
      Bs1 + nb_start,                                      \
      Bcomp0 + nb_start,                                   \
      Bcomp1 + nb_start,                                   \
      K,                                                   \
      lda,                                                 \
      ldb,                                                 \
      ldc);

template <typename scalar_t>
void tinygemm_kernel(
    const uint8_t* __restrict__ A,
    const int8_t* __restrict__ B0,
    const int8_t* __restrict__ B1,
    scalar_t* __restrict__ C,
    const float* __restrict__ As,
    const float* __restrict__ Bs0,
    const float* __restrict__ Bs1,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  const int32_t* Bcomp0 = reinterpret_cast<const int32_t*>(B0 + block_size_n() * K);
  const int32_t* Bcomp1 = reinterpret_cast<const int32_t*>(B1 + block_size_n() * K);

  // pattern: 1-(2+2)-(8+8)
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 32;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (mb_size << 4 | nb_size >> 4) {
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_VNNI(1, 32);
          break;
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_VNNI(2, 32);
          break;
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_VNNI(3, 32);
          break;
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_VNNI(4, 32);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", "nb_size");
      }
    }
  }
}

/// gemm for w2
template <typename scalar_t, int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_vnni2 {
  static inline void apply(
      const uint8_t* __restrict__ A,
      const int8_t* __restrict__ B,
      float* __restrict__ C,
      const float* __restrict__ As,
      const float* __restrict__ Bs,
      const int32_t* __restrict__ Bcomp,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    TORCH_CHECK(false, "tinygemm_kernel_nn: scalar path not implemented!");
  }
};

#if defined(CPU_CAPABILITY_AVX512)
template <int BLOCK_M, int BLOCK_N>
struct tinygemm_kernel_vnni2<at::BFloat16, BLOCK_M, BLOCK_N> {
  static inline void apply(
      const uint8_t* __restrict__ A,
      const int8_t* __restrict__ B,
      float* __restrict__ C,
      const float* __restrict__ As,
      const float* __restrict__ Bs,
      const int32_t* __restrict__ Bcomp,
      int64_t K,
      int64_t lda,
      int64_t ldb,
      int64_t ldc) {
    constexpr int ROWS = BLOCK_M;
    constexpr int COLS = BLOCK_N / 16;
    static_assert(COLS % 2 == 0);

    __m512i va;
    __m512i vb[COLS];
    __m512i vc[ROWS * COLS];
    __m512i vcomp[COLS];
    __m512 vas;
    __m512 vbs[COLS];

    auto loadc = [&](auto i) { vc[i] = _mm512_set1_epi32(0); };
    Unroll<ROWS * COLS>{}(loadc);

    const int64_t K4 = K >> 2;
    const int64_t lda4 = lda >> 2;
    const int64_t ldb4 = ldb;  // ldb * 4 >> 2;
    const int32_t* a_ptr = reinterpret_cast<const int32_t*>(A);
    const int32_t* b_ptr = reinterpret_cast<const int32_t*>(B);

    auto compute = [&](auto i, int64_t k) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      if constexpr (col == 0) {
        va = _mm512_set1_epi32(a_ptr[row * lda4 + k]);
      }
      if constexpr (row == 0) {
        vb[col] = _mm512_loadu_si512(b_ptr + k * ldb4 + col * 16);
      }
      vc[i] = _mm512_dpbusd_epi32(vc[i], va, vb[col]);
    };
    for (int64_t k = 0; k < K4; ++k) {
      Unroll<ROWS * COLS>{}(compute, k);
    }

    auto storec = [&](auto i) {
      constexpr int row = i / COLS;
      constexpr int col = i % COLS;

      // load a scale
      if constexpr (col == 0) {
        vas = _mm512_set1_ps(As[row]);
      }
      // load b scale and vcomp per 2 vectors
      // also load bias if any
      if constexpr (row == 0) {
        if constexpr (col % 2 == 0) {
          vbs[col + 0] = _mm512_loadu_ps(Bs + col * 16);
          vbs[col + 1] = _mm512_loadu_ps(Bs + col * 16 + 16);
          vcomp[col + 0] = _mm512_loadu_si512(Bcomp + col * 16);
          vcomp[col + 1] = _mm512_loadu_si512(Bcomp + col * 16 + 16);
        }
      }
      __m512 x = _mm512_cvtepi32_ps(_mm512_sub_epi32(vc[i], vcomp[col]));
      x = _mm512_mul_ps(_mm512_mul_ps(x, vas), vbs[col]);
      _mm512_storeu_ps(reinterpret_cast<__m512*>(C + row * ldc + col * 16), x);
    };
    Unroll<ROWS * COLS>{}(storec);
  }
};
#endif

#define LAUNCH_TINYGEMM_KERNEL_VNNI2(MB_SIZE, NB_SIZE)      \
  tinygemm_kernel_vnni2<scalar_t, MB_SIZE, NB_SIZE>::apply( \
      A + mb_start * lda,                                   \
      B + nb_start * 4,                                     \
      C + mb_start * ldc + nb_start,                        \
      As + mb_start,                                        \
      Bs + nb_start,                                        \
      Bcomp + nb_start,                                     \
      K,                                                    \
      lda,                                                  \
      ldb,                                                  \
      ldc);

template <typename scalar_t>
void tinygemm_kernel(
    const uint8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ As,
    const float* __restrict__ Bs,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc) {
  // B compensation
  const int32_t* Bcomp = reinterpret_cast<const int32_t*>(B + block_size_n() * K);

  // pattern: 1-4-16
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 64;
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);
  for (int64_t mb = 0; mb < MB; ++mb) {
    int64_t mb_start = mb * BLOCK_M;
    int64_t mb_size = std::min(BLOCK_M, M - mb_start);
    for (int64_t nb = 0; nb < NB; ++nb) {
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      switch (mb_size << 4 | nb_size >> 4) {
        case 0x12:
          LAUNCH_TINYGEMM_KERNEL_VNNI2(1, 32);
          break;
        case 0x22:
          LAUNCH_TINYGEMM_KERNEL_VNNI2(2, 32);
          break;
        case 0x32:
          LAUNCH_TINYGEMM_KERNEL_VNNI2(3, 32);
          break;
        case 0x42:
          LAUNCH_TINYGEMM_KERNEL_VNNI2(4, 32);
          break;
        default:
          TORCH_CHECK(false, "Unexpected block size, ", mb_size, "x", "nb_size");
      }
    }
  }
}

}  // anonymous namespace

template <typename scalar_t>
void fused_experts_int8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    uint8_t* __restrict__ A_tmp,
    float* __restrict__ C_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    const scalar_t* __restrict__ input,
    const int8_t* __restrict__ packed_w1,
    const int8_t* __restrict__ packed_w2,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad) {
  // handle 2 tiles per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  // stage 1 constants (needed early for the optional fused pre-gather)
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  // strides for w1: [E, 2N, K]
  TORCH_CHECK(N % BLOCK_N == 0, "Fixme when N is not multiples of ", BLOCK_N);

  // K and N are packed for int8
  const int64_t packed_K = get_row_size<int8_t>(K);
  const int64_t packed_N = get_row_size<int8_t>(N);

  const int64_t stride_e = 2 * N * packed_K;
  const int64_t stride_n = packed_K;

  int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<int8_t>(avg_M);
  const bool use_xsmm = moe_libxsmm_enabled();
  // Experimental: SFC-traverse stage 1. We make stage 1 gather-free by laying
  // activations out in sorted/offset order (like stage 2). Rather than a
  // separate gather pass over Aq_tmp, we FUSE the gather into stage-0 input
  // quantization: each input row is quantized exactly once and the result
  // (bytes + scale) is scattered to all topk sorted slots it routes to. This
  // replaces stage 0 on this path and avoids materializing/re-reading Aq_tmp.
  // Only on the brgemm path; tinygemm keeps the per-mb thread-local gather.
  const bool sfc_stage1 = use_brgemm && moe_sfc_stage1_enabled(use_xsmm);

  // Single scratch allocation for the SFC stage-1 pre-gather, carved into three
  // 64-byte-aligned regions instead of three separate at::empty calls (one
  // malloc/free per forward instead of three). Each region is padded to 64-byte
  // alignment to match what at::empty gave before (required by the AMX BRGEMM):
  //   [ inv : int32[M*topk] | As_sorted : float[num_tokens_post_pad] |
  //     A_sorted : uint8[num_tokens_post_pad * K] ]
  at::Tensor sfc_scratch;
  uint8_t* __restrict__ A_sorted = nullptr;
  float* __restrict__ As_sorted = nullptr;

  if (sfc_stage1) {
    // One-shot confirmation that this branch actually runs (only triggers when
    // avg_M = M*topk/E > 4, i.e. a prefill chunk larger than ~E/topk tokens).
    // Guarded by env so it never fires on perf runs. Prints once per process.
    if (std::getenv("SGLANG_SFC_CA_MOE_STAGE1_DEBUG")) {
      static std::atomic<bool> announced{false};
      bool expected = false;
      if (announced.compare_exchange_strong(expected, true)) {
        std::fprintf(stderr,
                     "[SFC-CA] stage-1 pre-gather ACTIVE: M=%ld topk=%ld E=%ld "
                     "avg_M=%ld num_tokens_post_pad=%ld\n",
                     (long)M, (long)topk, (long)E, (long)avg_M, (long)num_tokens_post_pad);
      }
    }
    // Each region must stay 64-byte aligned to match what three separate
    // at::empty calls used to give (PyTorch's CPU allocator aligns to 64).
    // The AMX/AVX512 BRGEMM reads A (and the streaming-A path in particular)
    // with aligned tile loads, so a misaligned A_sorted base yields garbage.
    constexpr int64_t kAlign = 64;
    auto align_up = [](int64_t x) { return (x + kAlign - 1) / kAlign * kAlign; };
    const int64_t inv_off = 0;
    const int64_t as_off = align_up(inv_off + M * topk * (int64_t)sizeof(int32_t));
    const int64_t a_off = align_up(as_off + num_tokens_post_pad * (int64_t)sizeof(float));
    const int64_t total_bytes = a_off + num_tokens_post_pad * K;  // uint8, 1 byte each
    sfc_scratch = at::empty({total_bytes}, at::TensorOptions().dtype(at::kByte));
    uint8_t* __restrict__ base_ptr = sfc_scratch.data_ptr<uint8_t>();
    int32_t* __restrict__ inv = reinterpret_cast<int32_t*>(base_ptr + inv_off);
    As_sorted = reinterpret_cast<float*>(base_ptr + as_off);
    A_sorted = base_ptr + a_off;

    // inverse map: original routed index (token*topk + j) -> compacted sorted row
    at::parallel_for(0, MB, 0, [&](int64_t begin, int64_t end) {
      for (int64_t mb = begin; mb < end; ++mb) {
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        const int64_t base = offsets[mb];
        const int64_t m_size = offsets[mb + 1] - offsets[mb];
        for (int64_t m = 0; m < m_size; ++m) {
          inv[A_ids[m]] = static_cast<int32_t>(base + m);
        }
      }
    });

    // fused stage 0 + pre-gather: quantize each input row once into its first
    // sorted slot (which doubles as the quantization scratch), then copy the
    // quantized bytes + scale to the remaining topk-1 slots it routes to.
    at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        const int32_t row0 = inv[m * topk + 0];
        quantize_row_int8<scalar_t>(A_sorted + row0 * K, As_sorted[row0], input + m * K, K);
        const float s = As_sorted[row0];
        for (int64_t j = 1; j < topk; ++j) {
          const int32_t row = inv[m * topk + j];
          copy_stub(A_sorted + row * K, A_sorted + row0 * K, K);
          As_sorted[row] = s;
        }
      }
    });
  } else {
    // stage 0: quantize input to uint8, [M, K]
    at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        quantize_row_int8<scalar_t>(Aq_tmp + m * K, As_tmp[m], input + m * K, K);
      }
    });
  }

  // here we only parallel on half of 2N to fuse silu_and_mul with gemm
  moe_profile_region_begin();
  // Pre-resolve every stage-1 tile kernel single-threaded (m_size in [1,BLOCK_M],
  // fixed n=BLOCK_N, K, ld_act=K, ldc=BLOCK_N) before the parallel region.
  if (use_brgemm)
    moe_brgemm_prewarm(use_xsmm, /*n=*/BLOCK_N, /*K=*/K, /*ld_act=*/K,
                       /*ldc=*/BLOCK_N, /*m_lo=*/1, /*m_hi=*/BLOCK_M);
  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    // get local pointers
    int tid = get_thread_num();
    uint8_t* __restrict__ A_local = A_tmp + tid * BLOCK_M * K;
    int32_t* __restrict__ C0 = reinterpret_cast<int32_t*>(C_tmp) + tid * 2 * BLOCK_M * BLOCK_N;
    int32_t* __restrict__ C1 = C0 + BLOCK_M * BLOCK_N;

    alignas(64) float As_local[BLOCK_M];

    // Per-tile body. On the SFC path A/As are gather-free pointers into the
    // pre-gathered sorted buffers; otherwise A is the thread-local gather
    // buffer filled once per mb (when nb_offset == 0, i.e. the first nb tile).
    auto body = [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      // nb_upper from top half and nb_lower from bottom half
      int64_t nb_upper = nb, nb_lower = nb + NB;
      int64_t n_size = std::min(N - nb * BLOCK_N, BLOCK_N);

      // B shape [K, n_size] in vnni format
      int32_t expert_id = expert_ids[mb];
      const int8_t* __restrict__ B0 = packed_w1 + expert_id * stride_e + nb_upper * BLOCK_N * stride_n;
      const int8_t* __restrict__ B1 = packed_w1 + expert_id * stride_e + nb_lower * BLOCK_N * stride_n;
      const float* __restrict__ Bs0 = w1s + expert_id * 2 * N + nb_upper * BLOCK_N;
      const float* __restrict__ Bs1 = w1s + expert_id * 2 * N + nb_lower * BLOCK_N;

      int64_t m_size = offsets[mb + 1] - offsets[mb];

      const uint8_t* __restrict__ A;
      const float* __restrict__ As;
      if (sfc_stage1) {
        A = A_sorted + offsets[mb] * K;
        As = As_sorted + offsets[mb];
      } else {
        A = A_local;
        As = As_local;
        if (nb_offset == 0) {
          // 1.a load A
          const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
          for (int64_t m = 0; m < m_size; ++m) {
            int32_t index = A_ids[m] / topk;
            copy_stub(A_local + m * K, Aq_tmp + index * K, K);
            As_local[m] = As_tmp[index];
          }
        }
      }

      if (use_brgemm) {
        // 1.b gemm: C0 = A @ B0
        moe_tile_brgemm_i8(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* A     */ A,
            /* B     */ B0,
            /* C     */ C0,
            use_xsmm);

        // 1.c gemm: C1 = A @ B1
        moe_tile_brgemm_i8(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* A     */ A,
            /* B     */ B1,
            /* C     */ C1,
            use_xsmm);

        const int32_t* Bcomp0 = reinterpret_cast<const int32_t*>(B0 + block_size_n() * K);
        const int32_t* Bcomp1 = reinterpret_cast<const int32_t*>(B1 + block_size_n() * K);

        // 1.d silu and mul
        const int64_t offset = offsets[mb];
        silu_and_mul<scalar_t, BLOCK_N>(
            ic1 + offset * N + nb * BLOCK_N, C0, C1, As, Bs0, Bs1, Bcomp0, Bcomp1, m_size, N);
      } else {
        // fused 1.bcd: silu_and_mul(A @ B0, A @ B1)
        const int64_t offset = offsets[mb];
        tinygemm_kernel(
            /* A     */ A,
            /* B0    */ B0,
            /* B1    */ B1,
            /* C     */ ic1 + offset * N + nb * BLOCK_N,
            /* As    */ As,
            /* Bs0   */ Bs0,
            /* Bs1   */ Bs1,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ N);
      }
    };

    if (sfc_stage1) {
#ifdef SGL_KERNEL_HAS_SFC_CA
      if (moe_sfc_traversal_enabled(use_xsmm)) {
        sgl_kernel::sfc_ca::moe::loop_2d_sfc(
            mb0, mb1, nb0, nb1,
            [&](int64_t mb, int64_t nb) { body(mb, nb, /*nb_offset=*/0); });
      } else {
        // Row-major order over the pre-gathered sorted buffer (still gather-
        // free: body ignores nb_offset on the sfc_stage1 path).
        loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2,
                        [&](int64_t mb, int64_t nb, int64_t nb_offset) {
                          body(mb, nb, nb_offset);
                        });
      }
#endif
    } else {
      loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2, body);
    }

    if (use_brgemm) {
      moe_brgemm_region_end(use_xsmm);
    }
  });
  moe_profile_region_end(1);  // w13 (gate/up) GEMM region

  // stage 1.5: quantize ic1 to uint8, [M * topk, N]
  at::parallel_for(0, M * topk, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_int8<scalar_t>(Aq_tmp + m * N, As_tmp[m], ic1 + m * N, N);
    }
  });

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  //   w2 : [E, K, N] as [E, OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t stride_e2 = OC * packed_N;
  const int64_t stride_oc = packed_N;

  // parallel on [MB2, NB2]
  moe_profile_region_begin();
  // Pre-resolve every stage-2 tile kernel single-threaded (m_size in [1,BLOCK_M],
  // fixed n=BLOCK_N, K=IC, ld_act=IC, ldc=BLOCK_N) before the parallel region.
  if (use_brgemm)
    moe_brgemm_prewarm(use_xsmm, /*n=*/BLOCK_N, /*K=*/IC, /*ld_act=*/IC,
                       /*ldc=*/BLOCK_N, /*m_lo=*/1, /*m_hi=*/BLOCK_M);
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    // get local pointers
    int tid = get_thread_num();
    float* __restrict__ C = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
    int32_t* __restrict__ C32 = reinterpret_cast<int32_t*>(C + BLOCK_M * BLOCK_N);

    // Per-tile body. Output rows/cols are disjoint per (mb, nb) and the A/B
    // pointers are derived from (mb, nb) with no per-mb activation copy, so the
    // tile visit order is free: we use Gilbert SFC (phase 3.3) when enabled.
    auto body = [&](int64_t mb, int64_t nb) {
      int64_t m_size = offsets[mb + 1] - offsets[mb];
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // A ptr from ic1 of [M * topk, N] in sorted order
      // so as to avoid copy A to tmp buffer again
      const uint8_t* __restrict__ A = Aq_tmp + offsets[mb] * N;
      const float* __restrict__ As = As_tmp + offsets[mb];
      const int32_t* A_ids = sorted_ids + mb * BLOCK_M;

      // B shape [IC, n_size] in vnni format
      int32_t expert_id = expert_ids[mb];
      const int8_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
      const float* __restrict__ Bs = w2s + expert_id * K + nb * BLOCK_N;

      // 2.a gemm: C = A @ B
      if (use_brgemm) {
        moe_tile_brgemm_i8(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* A     */ A,
            /* B     */ B,
            /* C     */ C32,
            use_xsmm);

        // apply scales
        const int32_t* Bcomp = reinterpret_cast<const int32_t*>(B + block_size_n() * IC);
        scale_C<BLOCK_N>(C, C32, As, Bs, Bcomp, m_size);
      } else {
        tinygemm_kernel<scalar_t>(
            /* A     */ A,
            /* B     */ B,
            /* C     */ C,
            /* As    */ As,
            /* Bs    */ Bs,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N);
      }

      // 2.b copy from C to ic2 in original order
      //   and also mul topk_weights in float32
      for (int64_t m = 0; m < m_size; ++m) {
        int32_t index = A_ids[m];
        float weight = topk_weights[index];
        copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C + m * BLOCK_N, weight, n_size);
      }
    };

    if (moe_sfc_traversal_enabled(use_xsmm)) {
#ifdef SGL_KERNEL_HAS_SFC_CA
      sgl_kernel::sfc_ca::moe::loop_2d_sfc(mb0, mb1, nb0, nb1, body);
#endif
    } else {
      loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC,
                      [&](int64_t mb, int64_t nb, int64_t /*nb_offset*/) { body(mb, nb); });
    }

    if (use_brgemm) {
      moe_brgemm_region_end(use_xsmm);
    }
  });
  moe_profile_region_end(2);  // w2 (down) GEMM region

  // stage 3: out = intermediate_cache2.sum(dim=1)
  //   from [M, topk, K] to [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

#define INSTANTIATE_MOE_INT8_TEMPLATE(TYPE)           \
  template void fused_experts_int8_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                      \
      TYPE* __restrict__ ic1,                         \
      TYPE* __restrict__ ic2,                         \
      uint8_t* __restrict__ A_tmp,                    \
      float* __restrict__ C_tmp,                      \
      uint8_t* __restrict__ Aq_tmp,                   \
      float* __restrict__ As_tmp,                     \
      const TYPE* __restrict__ input,                 \
      const int8_t* __restrict__ packed_w1,           \
      const int8_t* __restrict__ packed_w2,           \
      const float* __restrict__ w1s,                  \
      const float* __restrict__ w2s,                  \
      const float* __restrict__ topk_weights,         \
      const int32_t* __restrict__ sorted_ids,         \
      const int32_t* __restrict__ expert_ids,         \
      const int32_t* __restrict__ offsets,            \
      int64_t M,                                      \
      int64_t N,                                      \
      int64_t K,                                      \
      int64_t E,                                      \
      int64_t topk,                                   \
      int64_t num_tokens_post_pad)

INSTANTIATE_MOE_INT8_TEMPLATE(at::BFloat16);
INSTANTIATE_MOE_INT8_TEMPLATE(at::Half);

template <typename scalar_t>
void shared_expert_int8_kernel_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic1,
    float* __restrict__ C_tmp,
    uint8_t* __restrict__ Aq_tmp,
    float* __restrict__ As_tmp,
    const scalar_t* __restrict__ input,
    const int8_t* __restrict__ packed_w1,
    const int8_t* __restrict__ packed_w2,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    const scalar_t* __restrict__ fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K) {
  // handle 2 tiles per block
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  // stage 0: quantize input to uint8, [M, K]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_int8<scalar_t>(Aq_tmp + m * K, As_tmp[m], input + m * K, K);
    }
  });

  // stage 1: intermediate_cache1 = silu(hidden_states @ w1)
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(N, BLOCK_N);

  TORCH_CHECK(N % BLOCK_N == 0, "Fixme when N is not multiples of ", BLOCK_N);

  // K and N are packed for int8
  const int64_t packed_K = get_row_size<int8_t>(K);
  const int64_t packed_N = get_row_size<int8_t>(N);
  const int64_t stride_n = packed_K;

  const bool use_brgemm = can_use_brgemm<int8_t>(M);
  const bool use_xsmm = moe_libxsmm_enabled();
  const bool apply_scaling_factor = fused_experts_out != nullptr;

  // here we only parallel on half of 2N to fuse silu_and_mul with gemm
  moe_profile_region_begin();
  // Pre-resolve every stage-1 tile kernel single-threaded before parallel.
  if (use_brgemm)
    moe_brgemm_prewarm(use_xsmm, /*n=*/BLOCK_N, /*K=*/K, /*ld_act=*/K,
                       /*ldc=*/BLOCK_N, /*m_lo=*/1, /*m_hi=*/BLOCK_M);
  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    // get local pointers
    int tid = get_thread_num();
    int32_t* __restrict__ C0 = reinterpret_cast<int32_t*>(C_tmp) + tid * 2 * BLOCK_M * BLOCK_N;
    int32_t* __restrict__ C1 = C0 + BLOCK_M * BLOCK_N;

    // gather-free: A = Aq_tmp + mb*BLOCK_M*K (no per-mb copy), so any tile
    // visit order is correct -> Gilbert SFC (phase 3.3) when enabled.
    auto body = [&](int64_t mb, int64_t nb) {
      // nb_upper from top half and nb_lower from bottom half
      int64_t nb_upper = nb, nb_lower = nb + NB;
      int64_t n_size = std::min(N - nb * BLOCK_N, BLOCK_N);
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);

      // A shape [m_size, K]
      const uint8_t* A = Aq_tmp + mb * BLOCK_M * K;
      const float* As = As_tmp + mb * BLOCK_M;

      // B shape [K, n_size] in vnni format
      const int8_t* __restrict__ B0 = packed_w1 + nb_upper * BLOCK_N * stride_n;
      const int8_t* __restrict__ B1 = packed_w1 + nb_lower * BLOCK_N * stride_n;
      const float* __restrict__ Bs0 = w1s + nb_upper * BLOCK_N;
      const float* __restrict__ Bs1 = w1s + nb_lower * BLOCK_N;

      if (use_brgemm) {
        // 1.b gemm: C0 = A @ B0
        moe_tile_brgemm_i8(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* A     */ A,
            /* B     */ B0,
            /* C     */ C0,
            use_xsmm);

        // 1.c gemm: C1 = A @ B1
        moe_tile_brgemm_i8(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* A     */ A,
            /* B     */ B1,
            /* C     */ C1,
            use_xsmm);

        const int32_t* Bcomp0 = reinterpret_cast<const int32_t*>(B0 + block_size_n() * K);
        const int32_t* Bcomp1 = reinterpret_cast<const int32_t*>(B1 + block_size_n() * K);

        // 1.d silu and mul
        silu_and_mul<scalar_t, BLOCK_N>(
            ic1 + mb * BLOCK_M * N + nb * BLOCK_N, C0, C1, As, Bs0, Bs1, Bcomp0, Bcomp1, m_size, N);
      } else {
        // fused 1.bcd: silu_and_mul(A @ B0, A @ B1)
        tinygemm_kernel(
            /* A     */ A,
            /* B0    */ B0,
            /* B1    */ B1,
            /* C     */ ic1 + mb * BLOCK_M * N + nb * BLOCK_N,
            /* As    */ As,
            /* Bs0   */ Bs0,
            /* Bs1   */ Bs1,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ K,
            /* lda   */ K,
            /* ldb   */ n_size,
            /* ldc   */ N);
      }
    };

    if (moe_sfc_traversal_enabled(use_xsmm)) {
#ifdef SGL_KERNEL_HAS_SFC_CA
      sgl_kernel::sfc_ca::moe::loop_2d_sfc(mb0, mb1, nb0, nb1, body);
#endif
    } else {
      loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2,
                      [&](int64_t mb, int64_t nb, int64_t /*nb_offset*/) { body(mb, nb); });
    }

    if (use_brgemm) {
      moe_brgemm_region_end(use_xsmm);
    }
  });
  moe_profile_region_end(11);  // shared-expert w13 GEMM region

  // stage 1.5: quantize ic1 to uint8, [M * topk, N]
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      quantize_row_int8<scalar_t>(Aq_tmp + m * N, As_tmp[m], ic1 + m * N, N);
    }
  });

  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  //   w2 : [K, N] as [OC, IC]
  const int64_t OC = K;  // rename K as OC
  const int64_t IC = N;  // rename N as IC
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t stride_oc = packed_N;

  // parallel on [MB2, NB2]
  moe_profile_region_begin();
  // Pre-resolve every stage-2 tile kernel single-threaded before parallel.
  if (use_brgemm)
    moe_brgemm_prewarm(use_xsmm, /*n=*/BLOCK_N, /*K=*/IC, /*ld_act=*/IC,
                       /*ldc=*/BLOCK_N, /*m_lo=*/1, /*m_hi=*/BLOCK_M);
  parallel_2d(MB2, NB2, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    // get local pointers
    int tid = get_thread_num();
    float* __restrict__ C = C_tmp + tid * 2 * BLOCK_M * BLOCK_N;
    int32_t* __restrict__ C32 = reinterpret_cast<int32_t*>(C + BLOCK_M * BLOCK_N);

    // gather-free: A = Aq_tmp + mb*BLOCK_M*N, outputs disjoint per tile -> SFC.
    auto body = [&](int64_t mb, int64_t nb) {
      int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
      int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);

      // A shape [m_size, IC]
      const uint8_t* __restrict__ A = Aq_tmp + mb * BLOCK_M * N;
      const float* __restrict__ As = As_tmp + mb * BLOCK_M;

      // B shape [IC, n_size] in vnni format
      const int8_t* __restrict__ B = packed_w2 + nb * BLOCK_N * stride_oc;
      const float* __restrict__ Bs = w2s + nb * BLOCK_N;

      if (use_brgemm) {
        moe_tile_brgemm_i8(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N,
            /* A     */ A,
            /* B     */ B,
            /* C     */ C32,
            use_xsmm);

        // apply scales
        const int32_t* Bcomp = reinterpret_cast<const int32_t*>(B + block_size_n() * IC);
        scale_C<BLOCK_N>(C, C32, As, Bs, Bcomp, m_size);
      } else {
        // 2.a gemm: C = A @ B
        tinygemm_kernel<scalar_t>(
            /* A     */ A,
            /* B     */ B,
            /* C     */ C,
            /* As    */ As,
            /* Bs    */ Bs,
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ IC,
            /* lda   */ IC,
            /* ldb   */ n_size,
            /* ldc   */ BLOCK_N);
      }

      // 2.b copy from C to output and add fused_experts_out
      scalar_t* __restrict__ out = output + mb * BLOCK_M * K + nb * BLOCK_N;
      const scalar_t* __restrict__ fused_out =
          apply_scaling_factor ? fused_experts_out + mb * BLOCK_M * K + nb * BLOCK_N : nullptr;
      for (int64_t m = 0; m < m_size; ++m) {
        const scalar_t* __restrict__ fused_out_row = apply_scaling_factor ? (fused_out + m * K) : nullptr;
        add_mul_stub(out + m * K, C + m * BLOCK_N, fused_out_row, routed_scaling_factor, n_size);
      }
    };

    if (moe_sfc_traversal_enabled(use_xsmm)) {
#ifdef SGL_KERNEL_HAS_SFC_CA
      sgl_kernel::sfc_ca::moe::loop_2d_sfc(mb0, mb1, nb0, nb1, body);
#endif
    } else {
      loop_2d<int8_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC,
                      [&](int64_t mb, int64_t nb, int64_t /*nb_offset*/) { body(mb, nb); });
    }

    if (use_brgemm) {
      moe_brgemm_region_end(use_xsmm);
    }
  });
  moe_profile_region_end(12);  // shared-expert w2 (down) GEMM region
}

#define INSTANTIATE_SHARED_EXPERT_INT8_TEMPLATE(TYPE) \
  template void shared_expert_int8_kernel_impl<TYPE>( \
      TYPE* __restrict__ output,                      \
      TYPE* __restrict__ ic1,                         \
      float* __restrict__ C_tmp,                      \
      uint8_t* __restrict__ Aq_tmp,                   \
      float* __restrict__ As_tmp,                     \
      const TYPE* __restrict__ input,                 \
      const int8_t* __restrict__ packed_w1,           \
      const int8_t* __restrict__ packed_w2,           \
      const float* __restrict__ w1s,                  \
      const float* __restrict__ w2s,                  \
      const TYPE* __restrict__ fused_experts_out,     \
      float routed_scaling_factor,                    \
      int64_t M,                                      \
      int64_t N,                                      \
      int64_t K)

INSTANTIATE_SHARED_EXPERT_INT8_TEMPLATE(at::BFloat16);
INSTANTIATE_SHARED_EXPERT_INT8_TEMPLATE(at::Half);
