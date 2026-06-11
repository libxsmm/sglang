/******************************************************************************
 * SGLang SFC-CA GEMM backend: torch op wrappers + registration.
 *
 * Exposed ops (registered into the sgl_kernel torch library):
 *
 *   sfc_ca_convert_weight_packed(weight: Tensor) -> Tensor
 *     Prepacks an nn.Linear weight (shape [N, K]) into LIBXSMM VNNI-blocked
 *     layout. Returns a tensor whose sizes/strides match the input [N, K]
 *     but whose data points at the blocked storage. Designed to be a
 *     drop-in for `convert_weight_packed`; SGLang's load-time hook
 *     `process_weights_after_loading` invokes it.
 *
 *   sfc_ca_linear(input, weight_packed, bias?) -> Tensor
 *     C[..., N] = input[..., K] @ W_blocked + bias. The leading dimensions
 *     of `input` are flattened to 2D internally.
 *
 * The backend is x86_64-only and requires libxsmm. When neither is present
 * the build emits stub ops that raise a clear runtime error.
 ******************************************************************************/

#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>

#ifdef SGL_KERNEL_HAS_SFC_CA

#include "libxsmm_gemm_dispatch.hpp"
#include "sfc_ca_int8.hpp"
#include "block_act.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace sgl_kernel {
namespace sfc_ca {

// Compile-time unroll template — mirrors common.h's Unroll exactly.
// Generates fully-unrolled code with compile-time indices via
// std::integral_constant, enabling the same instruction scheduling as AMX.
#ifndef ALWAYS_INLINE
#define ALWAYS_INLINE __attribute__((always_inline)) inline
#endif

template <int n>
struct Unroll {
  template <typename Func, typename... Args>
  ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
    Unroll<n - 1>{}(f, args...);
    f(std::integral_constant<int, n - 1>{}, args...);
  }
};

template <>
struct Unroll<1> {
  template <typename Func, typename... Args>
  ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
    f(std::integral_constant<int, 0>{}, args...);
  }
};

// Template-based tinygemm for M=1 decode, mirroring AMX's tinygemm_kernel_nn.
// Uses Unroll<COLS> for compile-time unrolled inner loop.
template <int BLOCK_N>
struct sfc_tinygemm_m1 {
  static ALWAYS_INLINE void apply(
      const at::BFloat16* __restrict__ A,
      const at::BFloat16* __restrict__ B,
      at::BFloat16* __restrict__ C,
      const at::BFloat16* __restrict__ bias,
      int64_t K) {
    constexpr int COLS = BLOCK_N / 16;

    __m512bh va;
    __m512bh vb[COLS];
    __m512 vc[COLS];

    auto loadc = [&](auto i) {
      constexpr int col = decltype(i)::value;
      if (bias) {
        __m256i bv = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(bias + col * 16));
        vc[col] = _mm512_cvtpbh_ps((__m256bh)bv);
      } else {
        vc[col] = _mm512_setzero_ps();
      }
    };
    Unroll<COLS>{}(loadc);

    const int64_t K2 = K >> 1;
    constexpr int64_t ldb2 = BLOCK_N;  // compile-time constant stride
    const float* a_ptr = reinterpret_cast<const float*>(A);
    const float* b_ptr = reinterpret_cast<const float*>(B);

    auto compute = [&](auto i, int64_t k) {
      constexpr int col = decltype(i)::value;
      if constexpr (col == 0) {
        va = (__m512bh)(_mm512_set1_ps(a_ptr[k]));
      }
      vb[col] = (__m512bh)(_mm512_loadu_si512(b_ptr + k * ldb2 + col * 16));
      vc[col] = _mm512_dpbf16_ps(vc[col], va, vb[col]);
    };
    for (int64_t k = 0; k < K2; ++k) {
      Unroll<COLS>{}(compute, k);
    }

    auto storec = [&](auto i) {
      constexpr int col = decltype(i)::value;
      if constexpr (COLS % 2 == 0) {
        if constexpr (col % 2 == 0) {
          _mm512_storeu_si512(
              reinterpret_cast<__m512i*>(C + col * 16),
              (__m512i)(_mm512_cvtne2ps_pbh(vc[col + 1], vc[col])));
        }
      } else {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(C + col * 16),
            (__m256i)(_mm512_cvtneps_pbh(vc[col])));
      }
    };
    Unroll<COLS>{}(storec);
  }
};

// In-process timer for `sfc_ca_linear` (and its post-op fused variants).
// Enabled by env var SGLANG_SFC_CA_LINEAR_TIMING=1. Mirror of the AMX
// timer in gemm.cpp; on process exit prints total ns + call count.
namespace {
struct SfcCaLinearTimer {
  std::atomic<uint64_t> total_ns{0};
  std::atomic<uint64_t> calls{0};
  bool enabled = false;
  SfcCaLinearTimer() {
    const char* e = std::getenv("SGLANG_SFC_CA_LINEAR_TIMING");
    enabled = (e && e[0] == '1');
  }
  ~SfcCaLinearTimer() {
    if (!enabled) return;
    uint64_t ns = total_ns.load();
    uint64_t n = calls.load();
    if (n == 0) return;
    std::fprintf(stderr,
                 "[SFC_CA_LINEAR_TIMING] calls=%lu total=%.3f ms avg=%.3f us\n",
                 (unsigned long)n, ns / 1.0e6,
                 (double)ns / (double)n / 1000.0);
  }
};
static SfcCaLinearTimer g_sfc_ca_linear_timer;
}  // namespace

// ----------------------------------------------------------------------------
// Sidecar registry: maps a prepacked tensor's data_ptr -> PrepackedWeight.
// The prepacked tensor that we hand back to Python has sizes [N, K] (the
// original nn.Linear shape) backed by the VNNI-blocked storage. On every
// linear call we look up the metadata here (K, N, bk, bn) without having
// to re-derive blocking.
// ----------------------------------------------------------------------------
static std::unordered_map<void*, PrepackedWeight> g_pw_registry;
static std::shared_mutex g_pw_mu;

// Fast 1-entry cache: avoids shared_mutex + hash map on every GEMM call.
// In steady-state, torch.compile generates a fixed op sequence so the same
// weight pointers repeat.  A direct pointer comparison is ~1 ns vs ~200 ns
// for the full lookup path.
static thread_local struct {
  void* key = nullptr;
  const PrepackedWeight* pw = nullptr;
} g_pw_fast_cache;

static const PrepackedWeight* lookup_pw(const at::Tensor& t) {
  void* ptr = t.data_ptr();
  if (g_pw_fast_cache.key == ptr && g_pw_fast_cache.pw != nullptr)
    return g_pw_fast_cache.pw;
  std::shared_lock<std::shared_mutex> rl(g_pw_mu);
  auto it = g_pw_registry.find(ptr);
  if (it != g_pw_registry.end()) {
    g_pw_fast_cache.key = ptr;
    g_pw_fast_cache.pw = &it->second;
    return &it->second;
  }
  return nullptr;
}

static void register_pw(void* key, PrepackedWeight pw) {
  std::unique_lock<std::shared_mutex> wl(g_pw_mu);
  g_pw_registry[key] = std::move(pw);
  // Invalidate fast cache since map may have rehashed.
  g_pw_fast_cache.key = nullptr;
  g_pw_fast_cache.pw = nullptr;
}

// ----------------------------------------------------------------------------
// sfc_ca_convert_weight_packed
// ----------------------------------------------------------------------------
at::Tensor sfc_ca_convert_weight_packed(at::Tensor& weight) {
  TORCH_CHECK(weight.dim() == 2,
              "sfc_ca_convert_weight_packed: expected 2D weight, got dim=",
              weight.dim());
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16 ||
                  weight.scalar_type() == at::kFloat,
              "sfc_ca_convert_weight_packed: only BF16/FP32 supported, got ",
              weight.scalar_type());

  // nn.Linear: weight is [N, K]. Internal SFC-CA pack expects [K, N].
  at::Tensor weight_kn = weight.t().contiguous();
  PrepackedWeight pw = prepack_weight(weight_kn, SFC_BK, SFC_BN);

  // Build a plain contiguous [N, K] view of the blocked storage. The blocked
  // tensor has numel == N*K (same as the original), so a chained view yields
  // a tensor that LOOKS like the original [N, K] (sizes, strides, storage
  // offset = 0, storage size = N*K elements) without going through
  // `at::as_strided`. Avoiding as_strided is important for torch.compile
  // freezing: when the weight is a frozen Parameter with non-trivial
  // storage_offset / strides, inductor inserts an `aten.as_strided` op at
  // every call, adding ~50 us per linear in decode.
  at::Tensor result = pw.blocked.view({weight.numel()}).view(weight.sizes());

  register_pw(result.data_ptr(), pw);
  // Also register under the original tensor's data_ptr in case the model
  // holds a reference to the original Parameter elsewhere.
  register_pw(weight.data_ptr(), pw);
  return result;
}

// ----------------------------------------------------------------------------
// sfc_ca_linear  (+ post-op fused variants)
// ----------------------------------------------------------------------------
static at::Tensor sfc_ca_linear_impl(
    at::Tensor& mat1, at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers,
    bool blocked_input = false,
    bool blocked_output = false) {
  // =========================================================================
  // Ultra-lean decode fast path: M <= 4, 2D BF16 input, no post-ops.
  // Derives weight metadata directly from tensor shapes — no lookup_pw,
  // no TORCH_CHECK, no shared_lock. Matches weight_packed_linear overhead.
  // Disabled when SGLANG_SFC_FORCE_BRGEMM=1 to route decode through BRGEMM.
  // =========================================================================
  static const bool force_brgemm = []() {
    const char* v = std::getenv("SGLANG_SFC_FORCE_BRGEMM");
    return v && v[0] == '1';
  }();
  if (!force_brgemm && C10_LIKELY(mat1.dim() == 2 && mat1.size(0) <= 4 &&
      mat1.scalar_type() == at::kBFloat16 &&
      !blocked_input && !blocked_output && post_op_ids.empty())) {
    const int64_t M = mat1.size(0);
    const int64_t K = mat1.size(1);
    const int64_t N = mat2.size(0);
    const int bn = SFC_BN;   // 32
    const int64_t Nb = N / bn;
    const int COLS = bn / 16;  // 2

    at::Tensor out = at::empty({M, N}, mat1.options());

    const at::BFloat16* A_bf16 = (const at::BFloat16*)mat1.data_ptr();
    const at::BFloat16* B_bf16 = (const at::BFloat16*)mat2.data_ptr();
    at::BFloat16* C_bf16 = (at::BFloat16*)out.data_ptr();

    // Bias: no bias in typical decode (compiled graph passes None).
    const at::BFloat16* bias_bf16 = nullptr;
    at::Tensor bias_t;
    if (C10_UNLIKELY(bias.has_value() && bias->defined() && bias->numel() > 0)) {
      bias_t = (bias->scalar_type() != at::kBFloat16)
                   ? bias->to(at::kBFloat16) : *bias;
      bias_bf16 = (const at::BFloat16*)bias_t.data_ptr();
    }

    // Template-based AVX-512 BF16 VNNI kernel — mirrors AMX's tinygemm_kernel_nn
    // exactly (Unroll<COLS>{} pattern) for identical code generation quality.
    // Uses manual thread dispatch (like AMX parallel_2d) instead of omp parallel for.

    const int nth = omp_get_max_threads();
#pragma omp parallel num_threads(nth)
    {
      const int ith = omp_get_thread_num();
      const int64_t block_n = (Nb + nth - 1) / nth;
      const int64_t nb0 = ith * block_n;
      const int64_t nb1 = std::min(Nb, nb0 + block_n);

      for (int64_t i_nb = nb0; i_nb < nb1; i_nb++) {
        for (int64_t m = 0; m < M; m++) {
          const at::BFloat16* A_row = A_bf16 + m * K;
          const at::BFloat16* B_block = B_bf16 + i_nb * K * bn;
          at::BFloat16* C_out = C_bf16 + m * N + i_nb * bn;
          const at::BFloat16* bias_block = bias_bf16 ? bias_bf16 + i_nb * bn : nullptr;
          switch (bn) {
            case 16: sfc_tinygemm_m1<16>::apply(A_row, B_block, C_out, bias_block, K); break;
            case 32: sfc_tinygemm_m1<32>::apply(A_row, B_block, C_out, bias_block, K); break;
            case 48: sfc_tinygemm_m1<48>::apply(A_row, B_block, C_out, bias_block, K); break;
            case 64: sfc_tinygemm_m1<64>::apply(A_row, B_block, C_out, bias_block, K); break;
            default: sfc_tinygemm_m1<32>::apply(A_row, B_block, C_out, bias_block, K); break;
          }
        }
      }
    }

    return out;
  }

  // =========================================================================
  // General path: full validation, lookup_pw, timing, and sfc_ca_gemm_execute.
  // =========================================================================
  // RAII timer (no-op when SGLANG_SFC_CA_LINEAR_TIMING is unset).
  struct _TimingGuard {
    std::chrono::steady_clock::time_point t0;
    bool on;
    _TimingGuard() : on(g_sfc_ca_linear_timer.enabled) {
      if (on) t0 = std::chrono::steady_clock::now();
    }
    ~_TimingGuard() {
      if (!on) return;
      auto t1 = std::chrono::steady_clock::now();
      uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        t1 - t0).count();
      g_sfc_ca_linear_timer.total_ns.fetch_add(ns, std::memory_order_relaxed);
      g_sfc_ca_linear_timer.calls.fetch_add(1, std::memory_order_relaxed);
    }
  } _tg;
  TORCH_CHECK(mat1.scalar_type() == mat2.scalar_type(),
              "sfc_ca_linear: dtype mismatch ", mat1.scalar_type(), " vs ",
              mat2.scalar_type());
  TORCH_CHECK(mat1.scalar_type() == at::kBFloat16 ||
                  mat1.scalar_type() == at::kFloat,
              "sfc_ca_linear: only BF16/FP32 supported");
  TORCH_CHECK(mat2.dim() == 2, "sfc_ca_linear: weight must be 2D");
  TORCH_CHECK(!(blocked_output && !post_op_ids.empty()),
              "sfc_ca_linear: post-op fusion is not supported with "
              "blocked_output");

  // Flat 'higher-rank' reshape only applies to flat input AND flat output.
  const bool higher = !blocked_input && !blocked_output && mat1.dim() > 2;
  at::Tensor input_2d;  // flat path: [M,K]; blocked path: [Mb,Kb,bm,bk]
  int64_t M;
  int64_t bm_out;  // bm used for the output tile (only relevant if blocked_output)
  if (blocked_input) {
    TORCH_CHECK(mat1.dim() == 4,
                "sfc_ca_linear_blocked: input must be 4D "
                "[Mb,Kb,bm,bk], got ", mat1.dim(), "D");
    input_2d = mat1.is_contiguous() ? mat1 : mat1.contiguous();
    M = input_2d.size(0) * input_2d.size(2);
    bm_out = input_2d.size(2);
  } else {
    input_2d = higher
        ? mat1.reshape({-1, mat1.size(-1)}).contiguous()
        : (mat1.is_contiguous() ? mat1 : mat1.contiguous());
    M = input_2d.size(0);
    bm_out = SFC_BM;
    if (blocked_output) {
      TORCH_CHECK(M % bm_out == 0,
                  "sfc_ca_linear_blocked: blocked_output with flat input "
                  "requires M % SFC_BM == 0 (M=", M, ", SFC_BM=", bm_out, ")");
    }
  }

  const PrepackedWeight* pw_ptr = lookup_pw(mat2);
  PrepackedWeight pw_local;
  if (!pw_ptr) {
    at::Tensor w_kn = mat2.t().contiguous();
    pw_local = prepack_weight(w_kn, SFC_BK, SFC_BN);
    register_pw(mat2.data_ptr(), pw_local);
    pw_ptr = &pw_local;
  }
  const PrepackedWeight& pw = *pw_ptr;

  if (blocked_input) {
    TORCH_CHECK(input_2d.size(1) * input_2d.size(3) == pw.K,
                "sfc_ca_linear_blocked: K mismatch input ",
                input_2d.size(1) * input_2d.size(3), " vs ", pw.K);
    TORCH_CHECK(input_2d.size(3) == pw.bk,
                "sfc_ca_linear_blocked: bk mismatch input ",
                input_2d.size(3), " vs packed weight bk=", pw.bk);
  } else {
    TORCH_CHECK(input_2d.size(1) == pw.K,
                "sfc_ca_linear: K mismatch input ", input_2d.size(1),
                " vs ", pw.K);
  }
  at::Tensor out_2d;
  if (blocked_output) {
    const int64_t Mb_out = M / bm_out;
    const int64_t bn = pw.bn;
    const int64_t Nb_out = pw.Nb;
    out_2d = at::empty({Mb_out, Nb_out, bm_out, bn}, input_2d.options());
  } else {
    out_2d = at::empty({M, pw.N}, input_2d.options());
  }

  at::Tensor bias_t;
  if (bias.has_value() && bias->defined() && bias->numel() > 0) {
    TORCH_CHECK(bias->dim() == 1 && bias->numel() == pw.N,
                "sfc_ca_linear: bias must be 1D of size N=", pw.N);
    bias_t = (bias->scalar_type() != input_2d.scalar_type())
                 ? bias->to(input_2d.scalar_type())
                 : *bias;
  }

  // Normalise post-op buffers so the kernel always sees 2D [M_flat, N]
  // contiguous tensors. Callers (e.g. fused_linear_sigmoid_mul) may pass
  // [B, M, N]-shaped tensors that match the un-flattened mat1.
  std::vector<at::Tensor> buf_flat;
  buf_flat.reserve(post_op_buffers.size());
  for (auto& b : post_op_buffers) {
    if (!b.defined()) {
      buf_flat.emplace_back();
      continue;
    }
    at::Tensor bb = b;
    if (bb.dim() != 2)
      bb = bb.reshape({-1, bb.size(-1)});
    if (!bb.is_contiguous()) bb = bb.contiguous();
    if (bb.scalar_type() != input_2d.scalar_type())
      bb = bb.to(input_2d.scalar_type());
    buf_flat.push_back(bb);
  }

  sfc_ca_gemm_execute(input_2d, pw, bias_t, out_2d, post_op_ids, buf_flat,
                      blocked_input, blocked_output);

  if (higher) {
    auto sizes = mat1.sizes().vec();
    sizes.back() = pw.N;
    return out_2d.view(sizes);
  }
  return out_2d;
}

at::Tensor sfc_ca_linear(at::Tensor& mat1, at::Tensor& mat2,
                         const std::optional<at::Tensor>& bias) {
  return sfc_ca_linear_impl(mat1, mat2, bias, {}, {});
}

at::Tensor sfc_ca_linear_blocked_input(at::Tensor& mat1, at::Tensor& mat2,
                                       const std::optional<at::Tensor>& bias) {
  return sfc_ca_linear_impl(mat1, mat2, bias, {}, {},
                            /*blocked_input=*/true,
                            /*blocked_output=*/false);
}

at::Tensor sfc_ca_linear_blocked(at::Tensor& mat1, at::Tensor& mat2,
                                 const std::optional<at::Tensor>& bias,
                                 bool blocked_input, bool blocked_output) {
  return sfc_ca_linear_impl(mat1, mat2, bias, {}, {},
                            blocked_input, blocked_output);
}

at::Tensor sfc_ca_linear_silu(at::Tensor& mat1, at::Tensor& mat2,
                              const std::optional<at::Tensor>& bias) {
  return sfc_ca_linear_impl(mat1, mat2, bias, {POST_OP_SILU}, {});
}

// out = sigmoid(linear(mat1, mat2, bias)) * post_mul_mat
// Drop-in semantic match for torch.ops.sgl_kernel.fused_linear_sigmoid_mul.
at::Tensor sfc_ca_fused_linear_sigmoid_mul(
    at::Tensor& mat1, at::Tensor& mat2,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& post_mul_mat) {
  return sfc_ca_linear_impl(mat1, mat2, bias,
                            {POST_OP_SIGMOID, POST_OP_MUL},
                            {post_mul_mat});
}

// ----------------------------------------------------------------------------
// GEMM profiler control ops
// ----------------------------------------------------------------------------
void sfc_ca_print_gemm_profile() { GemmProfiler::instance().print_stats(); }
void sfc_ca_reset_gemm_profile() { GemmProfiler::instance().reset(); }

// In-process linear-op timer accessors (enabled by SGLANG_SFC_CA_LINEAR_TIMING=1).
// Returned as (total_ns, calls). When the timer is disabled both are 0.
std::tuple<int64_t, int64_t> sfc_ca_linear_get_timing() {
  return {(int64_t)g_sfc_ca_linear_timer.total_ns.load(),
          (int64_t)g_sfc_ca_linear_timer.calls.load()};
}
void sfc_ca_linear_reset_timing() {
  g_sfc_ca_linear_timer.total_ns.store(0);
  g_sfc_ca_linear_timer.calls.store(0);
}

// ============================================================================
// INT8 (W8A8) ops
// ----------------------------------------------------------------------------
// sfc_ca_convert_weight_packed_int8(weight_i8[N,K], scale[N,1]_or_[N]) -> Tensor
//   Returns an [N,K]-shaped view of the VNNI-4 packed int8 storage. The
//   PrepackedWeightInt8 (including w_scale[N]) is stashed in the sidecar
//   registry, keyed by both the original and the returned tensor's data_ptr.
//
// sfc_ca_int8_linear(x_bf16, packed_w, w_scale_f32, bias?) -> Tensor[bf16]
//   Per-token quantizes activation, runs s8s8->i32 BRGEMM, dequant fused
//   inline (block hot in L1). Bias added in BF16 after dequant.
// ============================================================================

static std::unordered_map<void*, PrepackedWeightInt8> g_pw_int8_registry;
static std::shared_mutex g_pw_int8_mu;

// Thread-local direct-mapped cache for lookup_pw_int8.
//
// Decode rotates through ~128 distinct weight tensors per step (4 GEMMs x
// 32 layers). A 1-slot or small-LRU cache misses every call under this
// round-robin pattern. A direct-mapped table sized larger than the working
// set hits ~100% (collisions only when two pointers hash to the same slot).
//
// Capacity must be power-of-two for fast AND-masking. 256 is comfortably
// larger than the ~128 working set on 70B/TP=3 (also fits 8B).
static constexpr size_t PW_I8_CACHE_BITS = 8;        // 256 slots
static constexpr size_t PW_I8_CACHE_SIZE = 1u << PW_I8_CACHE_BITS;
static constexpr size_t PW_I8_CACHE_MASK = PW_I8_CACHE_SIZE - 1;
struct PwInt8Slot {
  void* key = nullptr;
  const PrepackedWeightInt8* pw = nullptr;
};
static thread_local PwInt8Slot g_pw_int8_tl_cache[PW_I8_CACHE_SIZE];
// Monotonic generation token bumped on every registration; resets the TLS
// cache lazily (no need to walk other threads' arrays).
static std::atomic<uint64_t> g_pw_int8_gen{0};
static thread_local uint64_t g_pw_int8_tl_gen = 0;

static inline size_t pw_int8_slot_idx(void* ptr) {
  // ptr is typically a 16/64-byte aligned heap address. Shift out the low
  // bits to spread entropy, then mask.
  return (reinterpret_cast<uintptr_t>(ptr) >> 6) & PW_I8_CACHE_MASK;
}

// ---- Activation buffer pool for INT8 quantized activations -----------------
// Avoids re-allocating x_u8 [M,K] (or [Mb,Kb,bm,bk]) and act_scale [M]
// on every GEMM call. Grows-only, reused across invocations.
static struct {
  at::Tensor x_u8;
  at::Tensor act_scale;
  int64_t x_u8_numel = 0;
  int64_t scale_numel = 0;

  at::Tensor get_x_u8(at::IntArrayRef sizes, const at::TensorOptions& opts) {
    int64_t n = 1;
    for (auto s : sizes) n *= s;
    if (n > x_u8_numel || !x_u8.defined()) {
      x_u8 = at::empty({n}, opts.dtype(at::kByte));
      x_u8_numel = n;
    }
    return x_u8.slice(0, 0, n).view(sizes);
  }
  at::Tensor get_scale(int64_t M, const at::TensorOptions& opts) {
    if (M > scale_numel || !act_scale.defined()) {
      act_scale = at::empty({M}, opts.dtype(at::kFloat));
      scale_numel = M;
    }
    return act_scale.slice(0, 0, M);
  }
  // Raw-pointer fast accessors for the M=1 hot path: skip slice/view tensor
  // construction. Assumes opts is bf16 device-aligned (CPU).
  inline uint8_t* get_x_u8_raw(int64_t n, const at::TensorOptions& opts) {
    if (n > x_u8_numel || !x_u8.defined()) {
      x_u8 = at::empty({n}, opts.dtype(at::kByte));
      x_u8_numel = n;
    }
    return x_u8.data_ptr<uint8_t>();
  }
  inline float* get_scale_raw(int64_t M, const at::TensorOptions& opts) {
    if (M > scale_numel || !act_scale.defined()) {
      act_scale = at::empty({M}, opts.dtype(at::kFloat));
      scale_numel = M;
    }
    return act_scale.data_ptr<float>();
  }
} g_int8_act_pool;

static const PrepackedWeightInt8* lookup_pw_int8(const at::Tensor& t) {
  void* ptr = t.data_ptr();

  // Invalidate this thread's cache lazily if a new registration happened
  // since the last call on this thread. register_pw_int8 only runs at
  // model-load time, so this branch is hot-path-cold after warmup.
  const uint64_t gen = g_pw_int8_gen.load(std::memory_order_relaxed);
  if (__builtin_expect(g_pw_int8_tl_gen != gen, 0)) {
    for (auto& s : g_pw_int8_tl_cache) { s.key = nullptr; s.pw = nullptr; }
    g_pw_int8_tl_gen = gen;
  }

  PwInt8Slot& slot = g_pw_int8_tl_cache[pw_int8_slot_idx(ptr)];
  if (slot.key == ptr && slot.pw != nullptr) return slot.pw;

  // Miss (cold or collision) — fall back to the shared registry.
  std::shared_lock<std::shared_mutex> rl(g_pw_int8_mu);
  auto it = g_pw_int8_registry.find(ptr);
  if (it != g_pw_int8_registry.end()) {
    slot.key = ptr;
    slot.pw = &it->second;
    return &it->second;
  }
  return nullptr;
}
static void register_pw_int8(void* key, PrepackedWeightInt8 pw) {
  std::unique_lock<std::shared_mutex> wl(g_pw_int8_mu);
  g_pw_int8_registry[key] = std::move(pw);
  // Bump generation so all TLS caches drop stale entries on next lookup.
  g_pw_int8_gen.fetch_add(1, std::memory_order_relaxed);
}

at::Tensor sfc_ca_convert_weight_packed_int8(at::Tensor& weight,
                                             at::Tensor& scale) {
  TORCH_CHECK(weight.dim() == 2 && weight.scalar_type() == at::kChar,
              "sfc_ca_convert_weight_packed_int8: expect [N,K] int8 weight");
  TORCH_CHECK(scale.scalar_type() == at::kFloat,
              "sfc_ca_convert_weight_packed_int8: expect float32 scale");
  // Normalise scale to [N] (model loader stores as [N,1]).
  at::Tensor scale_flat = scale.view({scale.numel()}).contiguous();
  // Transpose to [K, N] for the VNNI packer's expected input layout.
  at::Tensor w_kn = weight.t().contiguous();
  PrepackedWeightInt8 pw = prepack_weight_int8(w_kn, scale_flat);

  // Return a tensor that LOOKS like the original [N, K] but is backed by the
  // packed int8 storage. When K was padded, pw.blocked is larger than
  // weight.numel(), so we slice to the original numel for the view.
  at::Tensor result = pw.blocked.slice(0, 0, weight.numel()).view(weight.sizes());
  register_pw_int8(result.data_ptr(), pw);
  register_pw_int8(weight.data_ptr(), pw);
  return result;
}

static at::Tensor sfc_ca_int8_linear_impl(
    at::Tensor& x, at::Tensor& packed_weight,
    at::Tensor& w_scale,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& out_opt,
    bool blocked_input,
    const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers) {
  // RAII timer (no-op when SGLANG_SFC_CA_LINEAR_TIMING is unset).
  struct _TimingGuard {
    std::chrono::steady_clock::time_point t0;
    bool on;
    _TimingGuard() : on(g_sfc_ca_linear_timer.enabled) {
      if (on) t0 = std::chrono::steady_clock::now();
    }
    ~_TimingGuard() {
      if (!on) return;
      auto t1 = std::chrono::steady_clock::now();
      uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        t1 - t0).count();
      g_sfc_ca_linear_timer.total_ns.fetch_add(ns, std::memory_order_relaxed);
      g_sfc_ca_linear_timer.calls.fetch_add(1, std::memory_order_relaxed);
    }
  } _tg;
  TORCH_CHECK(x.scalar_type() == at::kBFloat16,
              "sfc_ca_int8_linear: expect bf16 activation");

  // INT8 path: inter-layer activations are always flat 2D.
  at::Tensor x_2d = (x.dim() > 2)
      ? x.reshape({-1, x.size(-1)}).contiguous()
      : (x.is_contiguous() ? x : x.contiguous());
  const int64_t M = x_2d.size(0);
  const int64_t K = x_2d.size(1);

  // Look up the prepacked weight + scales.
  const PrepackedWeightInt8* pw_ptr = lookup_pw_int8(packed_weight);
  PrepackedWeightInt8 pw_local;
  if (!pw_ptr) {
    // Cold path: re-pack (callers should normally hit the cache).
    pw_local = prepack_weight_int8(packed_weight.t().contiguous(),
                                   w_scale.view({w_scale.numel()}).contiguous());
    register_pw_int8(packed_weight.data_ptr(), pw_local);
    pw_ptr = &pw_local;
  }
  const PrepackedWeightInt8& pw = *pw_ptr;
  TORCH_CHECK(pw.K_orig == K, "sfc_ca_int8_linear: K mismatch x=", K,
              " vs weight K_orig=", pw.K_orig);

  // If weight K was padded to align to bk, pad activation to match — BUT only
  // when we'll actually use the BRGEMM path (M > 4). The GEMV path (M <= 4)
  // reads only K_orig bytes per row, so the activation can stay unpadded.
  const int64_t K_padded = pw.K;
  const bool use_gemv = (M <= 4);
  const int64_t K_eff = use_gemv ? K : K_padded;
  if (!use_gemv && K_padded > K) {
    x_2d = at::constant_pad_nd(x_2d, {0, (int)(K_padded - K)}, 0.0f);
  }

  // Per-token activation quantization (BF16 -> uint8 + FP32 scale[M]).
  // Buffers are pooled (grow-only) to avoid allocation on every call.
  // Use raw-pointer accessors to avoid building at::Tensor slice/view objects
  // on the hot path (ablation showed this is the dominant wrapper cost).
  float* act_scale_ptr = g_int8_act_pool.get_scale_raw(M, x_2d.options());
  uint8_t* x_u8_ptr = nullptr;
  // Fall back to flat path when M is not divisible by bm (e.g. M=1 decode).
  const bool use_blocked = blocked_input &&
      (M % SFC_BM_I8 == 0) && (K_eff % pw.bk == 0);
  if (use_blocked) {
    const int bm = SFC_BM_I8;
    const int bk = pw.bk;
    const int64_t Mb = M / bm;
    const int64_t Kb = K_eff / bk;
    x_u8_ptr = g_int8_act_pool.get_x_u8_raw(Mb * Kb * bm * bk,
                                            x_2d.options());
    quantize_act_per_token_bf16_to_u8_blocked(
        x_2d.data_ptr<at::BFloat16>(),
        x_u8_ptr,
        act_scale_ptr,
        M, K_eff, bm, bk);
  } else {
    x_u8_ptr = g_int8_act_pool.get_x_u8_raw(M * K_eff, x_2d.options());
    quantize_act_per_token_bf16_to_u8(
        x_2d.data_ptr<at::BFloat16>(),
        x_u8_ptr,
        act_scale_ptr,
        M, K_eff);
  }

  // Output buffer: use caller-provided or allocate.
  at::Tensor out = (out_opt.has_value() && out_opt->defined())
      ? *out_opt
      : at::empty({M, pw.N}, x_2d.options());

  // Bias: convert to fp32 once and feed into execute (fused into dequant).
  at::Tensor bias_f32;
  const float* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined() && bias->numel() > 0) {
    bias_f32 = (bias->scalar_type() == at::kFloat)
                   ? (bias->is_contiguous() ? *bias : bias->contiguous())
                   : bias->to(at::kFloat).contiguous();
    TORCH_CHECK(bias_f32.numel() == pw.N,
                "sfc_ca_int8_linear: bias size mismatch ", bias_f32.numel(),
                " vs N=", pw.N);
    bias_ptr = bias_f32.data_ptr<float>();
  }

  // BRGEMM (u8 x s8 -> i32) + inline (Ctile - comp) * As * Ws [+ bias] -> bf16.
  // For small M (decode), use AVX-512 VNNI GEMV — no AMX tile overhead.
  if (M <= 4) {
    sfc_ca_int8_gemv_vnni(
        x_u8_ptr,
        act_scale_ptr,
        pw, bias_ptr,
        out.data_ptr<at::BFloat16>(), M,
        post_op_ids, post_op_buffers);
  } else {
    sfc_ca_gemm_execute_int8(x_u8_ptr, act_scale_ptr, M, K_eff,
                             pw, bias_ptr, out.data_ptr<at::BFloat16>(),
                             use_blocked, post_op_ids, post_op_buffers);
  }

  if (x.dim() > 2) {
    auto sizes = x.sizes().vec();
    sizes.back() = pw.N;
    return out.view(sizes);
  }
  return out;
}

// Lean M=1 GEMV fast path. Bypasses every wrapper cost in the general impl
// that is dead-or-trivial for M=1 decode:
//   - no RAII timer
//   - no reshape/contiguous branch (caller is guaranteed [1,K] contig bf16)
//   - no K-pad / K_eff / use_blocked branching (M=1 always uses flat GEMV)
//   - no post-op vector construction (none for plain linear)
//   - no slice/view tensor construction for pooled buffers (raw ptrs)
//   - no output reshape
// Bias is supported: when present, do the same fp32 conversion the general
// impl does (cheap when nullopt; ablation showed it's noise even when set).
// Mirrors origin's `int8_scaled_mm_with_quant` single-shot structure.
static at::Tensor sfc_ca_int8_linear_m1_fast(
    const at::Tensor& x, const at::Tensor& packed_weight,
    const std::optional<at::Tensor>& bias) {
  const PrepackedWeightInt8* pw_ptr = lookup_pw_int8(packed_weight);
  const PrepackedWeightInt8& pw = *pw_ptr;  // hot path: never null after warmup
  const int64_t K = x.size(1);
  const auto opts = x.options();

  uint8_t* x_u8 = g_int8_act_pool.get_x_u8_raw(K, opts);
  float* act_scale = g_int8_act_pool.get_scale_raw(1, opts);
  at::Tensor out = at::empty({1, pw.N}, opts);

  // Bias: convert to fp32 once (fused into dequant by the GEMV).
  // Llama-3 linear has no bias so this branch is dead at runtime; when bias
  // IS set (e.g. other models) we pay the same conversion the general impl
  // does. Ablation showed this is in noise (+/- 0.06 ms) so it's safe to
  // keep in the fast path and avoid the predicate.
  at::Tensor bias_f32;
  const float* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined() && bias->numel() > 0) {
    bias_f32 = (bias->scalar_type() == at::kFloat)
                   ? (bias->is_contiguous() ? *bias : bias->contiguous())
                   : bias->to(at::kFloat).contiguous();
    bias_ptr = bias_f32.data_ptr<float>();
  }

  quantize_act_per_token_bf16_to_u8(
      x.data_ptr<at::BFloat16>(), x_u8, act_scale, /*M=*/1, K);
  sfc_ca_int8_gemv_vnni(
      x_u8, act_scale, pw, bias_ptr,
      out.data_ptr<at::BFloat16>(), /*M=*/1);
  return out;
}

// Public 6-arg entry point (matches TORCH_LIBRARY schema).
at::Tensor sfc_ca_int8_linear(at::Tensor& x, at::Tensor& packed_weight,
                              at::Tensor& w_scale,
                              const std::optional<at::Tensor>& bias,
                              const std::optional<at::Tensor>& out_opt,
                              bool blocked_input) {
  // Fast path: M=1 decode, no caller-provided output, 2D contig bf16. Bias
  // is supported via the bias-aware fast path. This is THE hot path for
  // single-stream decode and avoids the general impl's per-call wrapper
  // costs (TLS lookup is inlined, RAII timer skipped, no K-pad /
  // blocked-input / post-op branching, pooled buffers via raw ptr).
  if (__builtin_expect(
          x.dim() == 2 && x.size(0) == 1 && x.is_contiguous() &&
              x.scalar_type() == at::kBFloat16 &&
              !(out_opt.has_value() && out_opt->defined()),
          1)) {
    return sfc_ca_int8_linear_m1_fast(x, packed_weight, bias);
  }
  return sfc_ca_int8_linear_impl(x, packed_weight, w_scale, bias, out_opt,
                                 blocked_input, {}, {});
}

// Fused INT8 linear + SiLU: out = silu(linear(x, w, bias))
at::Tensor sfc_ca_int8_linear_silu(at::Tensor& x, at::Tensor& packed_weight,
                                   at::Tensor& w_scale,
                                   const std::optional<at::Tensor>& bias) {
  return sfc_ca_int8_linear_impl(x, packed_weight, w_scale, bias,
                            /*out_opt=*/std::nullopt,
                            /*blocked_input=*/false,
                            {POST_OP_SILU}, {});
}

// Fused INT8 linear + sigmoid + mul: out = sigmoid(linear(x, w, bias)) * post_mul
at::Tensor sfc_ca_int8_fused_linear_sigmoid_mul(
    at::Tensor& x, at::Tensor& packed_weight,
    at::Tensor& w_scale,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& post_mul_mat) {
  // Normalize post_mul_mat to 2D contiguous bf16.
  at::Tensor pm = post_mul_mat;
  if (pm.dim() != 2) pm = pm.reshape({-1, pm.size(-1)});
  if (!pm.is_contiguous()) pm = pm.contiguous();
  if (pm.scalar_type() != at::kBFloat16) pm = pm.to(at::kBFloat16);
  return sfc_ca_int8_linear_impl(x, packed_weight, w_scale, bias,
                            /*out_opt=*/std::nullopt,
                            /*blocked_input=*/false,
                            {POST_OP_SIGMOID, POST_OP_MUL}, {pm});
}

// ============================================================================
// sfc_ca_int8_gemm_only: pure u8 × s8 → i32 GEMM (no quant, no dequant)
//   For benchmarking raw BRGEMM throughput with SFC-CA traversal.
// ============================================================================
at::Tensor sfc_ca_int8_gemm_only(at::Tensor& x_u8, at::Tensor& packed_weight,
                                  at::Tensor& w_scale,
                                  const std::optional<at::Tensor>& out_opt,
                                  bool blocked_input) {
  TORCH_CHECK(x_u8.scalar_type() == at::kByte,
              "sfc_ca_int8_gemm_only: expect uint8 activation");

  at::Tensor x_in;
  int64_t M, K;
  if (blocked_input) {
    // Expect 4D [Mb, Kb, bm, bk] already.
    TORCH_CHECK(x_u8.dim() == 4 && x_u8.is_contiguous(),
                "sfc_ca_int8_gemm_only: blocked_input requires 4D contiguous "
                "uint8 [Mb,Kb,bm,bk]");
    M = x_u8.size(0) * x_u8.size(2);
    K = x_u8.size(1) * x_u8.size(3);
    x_in = x_u8;
  } else {
    x_in = (x_u8.dim() > 2)
        ? x_u8.reshape({-1, x_u8.size(-1)}).contiguous()
        : (x_u8.is_contiguous() ? x_u8 : x_u8.contiguous());
    M = x_in.size(0);
    K = x_in.size(1);
  }

  const PrepackedWeightInt8* pw_ptr = lookup_pw_int8(packed_weight);
  PrepackedWeightInt8 pw_local;
  if (!pw_ptr) {
    pw_local = prepack_weight_int8(packed_weight.t().contiguous(),
                                   w_scale.view({w_scale.numel()}).contiguous());
    register_pw_int8(packed_weight.data_ptr(), pw_local);
    pw_ptr = &pw_local;
  }
  const PrepackedWeightInt8& pw = *pw_ptr;
  TORCH_CHECK(pw.K == K, "sfc_ca_int8_gemm_only: K mismatch x=", K,
              " vs weight K=", pw.K);

  at::Tensor out = (out_opt.has_value() && out_opt->defined())
      ? *out_opt
      : at::empty({M, pw.N}, x_in.options().dtype(at::kInt));
  sfc_ca_gemm_execute_int8_only(x_in, pw, out, blocked_input);
  return out;
}

}  // namespace sfc_ca
}  // namespace sgl_kernel

// ----------------------------------------------------------------------------
// Op registration
// ----------------------------------------------------------------------------
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("sfc_ca_convert_weight_packed(Tensor weight) -> Tensor");
  m.def("sfc_ca_linear(Tensor mat1, Tensor mat2, Tensor? bias) -> Tensor");
  m.def(
      "sfc_ca_linear_blocked_input(Tensor mat1, Tensor mat2, Tensor? bias) "
      "-> Tensor");
  m.def(
      "sfc_ca_linear_blocked(Tensor mat1, Tensor mat2, Tensor? bias, "
      "bool blocked_input, bool blocked_output) -> Tensor");
  m.def("sfc_ca_linear_silu(Tensor mat1, Tensor mat2, Tensor? bias) -> Tensor");
  m.def(
      "sfc_ca_fused_linear_sigmoid_mul(Tensor mat1, Tensor mat2, Tensor? bias, "
      "Tensor post_mul_mat) -> Tensor");
  // Standalone blocked-activation layout helpers (Phase 0).
  m.def("sfc_ca_block_activation(Tensor input, int bm, int bk) -> Tensor");
  m.def("sfc_ca_unblock_activation(Tensor input) -> Tensor");
  // INT8 (W8A8) ops.
  m.def(
      "sfc_ca_convert_weight_packed_int8(Tensor weight, Tensor scale) "
      "-> Tensor");
  m.def(
      "sfc_ca_int8_linear(Tensor x, Tensor packed_weight, Tensor w_scale, "
      "Tensor? bias, Tensor? out=None, bool blocked_input=False) -> Tensor");
  m.def(
      "sfc_ca_int8_linear_silu(Tensor x, Tensor packed_weight, "
      "Tensor w_scale, Tensor? bias) -> Tensor");
  m.def(
      "sfc_ca_int8_fused_linear_sigmoid_mul(Tensor x, Tensor packed_weight, "
      "Tensor w_scale, Tensor? bias, Tensor post_mul_mat) -> Tensor");
  m.def(
      "sfc_ca_int8_gemm_only(Tensor x_u8, Tensor packed_weight, "
      "Tensor w_scale, Tensor? out=None, bool blocked_input=False) -> Tensor");
  // No-tensor ops: register the impl directly with the schema, which
  // installs a CatchAll kernel that bypasses BackendSelect (which has no
  // way to pick a backend without tensor arguments).
  m.def("sfc_ca_print_gemm_profile() -> ()",
        &sgl_kernel::sfc_ca::sfc_ca_print_gemm_profile);
  m.def("sfc_ca_reset_gemm_profile() -> ()",
        &sgl_kernel::sfc_ca::sfc_ca_reset_gemm_profile);
  m.def("sfc_ca_linear_get_timing() -> (int, int)",
        &sgl_kernel::sfc_ca::sfc_ca_linear_get_timing);
  m.def("sfc_ca_linear_reset_timing() -> ()",
        &sgl_kernel::sfc_ca::sfc_ca_linear_reset_timing);
  m.def("sfc_ca_pick_blocked_bm(int M, int target) -> int",
        &sgl_kernel::sfc_ca::sfc_ca_pick_blocked_bm);
}

TORCH_LIBRARY_IMPL(sgl_kernel, CPU, m) {
  m.impl("sfc_ca_convert_weight_packed", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_convert_weight_packed);
  m.impl("sfc_ca_linear", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_linear);
  m.impl("sfc_ca_linear_blocked_input", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_linear_blocked_input);
  m.impl("sfc_ca_linear_blocked", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_linear_blocked);
  m.impl("sfc_ca_linear_silu", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_linear_silu);
  m.impl("sfc_ca_fused_linear_sigmoid_mul", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_fused_linear_sigmoid_mul);
  m.impl("sfc_ca_block_activation", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_block_activation);
  m.impl("sfc_ca_unblock_activation", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_unblock_activation);
  m.impl("sfc_ca_convert_weight_packed_int8", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_convert_weight_packed_int8);
  m.impl("sfc_ca_int8_linear", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_linear);
  m.impl("sfc_ca_int8_linear_silu", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_linear_silu);
  m.impl("sfc_ca_int8_fused_linear_sigmoid_mul", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_fused_linear_sigmoid_mul);
  m.impl("sfc_ca_int8_gemm_only", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_gemm_only);
}

#else  // !SGL_KERNEL_HAS_SFC_CA  -- stub impls (build without libxsmm)

namespace sgl_kernel {
namespace sfc_ca {
static at::Tensor stub_unavailable(const char* op) {
  TORCH_CHECK(false, "sgl_kernel::", op,
              " requested but SGLang was not built with SFC-CA GEMM support. "
              "Rebuild sgl-kernel with LIBXSMM_ROOT pointing at a libxsmm "
              "install (x86_64 only).");
  return at::Tensor();
}
at::Tensor sfc_ca_convert_weight_packed(at::Tensor& /*weight*/) {
  return stub_unavailable("sfc_ca_convert_weight_packed");
}
at::Tensor sfc_ca_linear(at::Tensor& /*mat1*/, at::Tensor& /*mat2*/,
                         const std::optional<at::Tensor>& /*bias*/) {
  return stub_unavailable("sfc_ca_linear");
}
at::Tensor sfc_ca_linear_blocked_input(
    at::Tensor& /*mat1*/, at::Tensor& /*mat2*/,
    const std::optional<at::Tensor>& /*bias*/) {
  return stub_unavailable("sfc_ca_linear_blocked_input");
}
at::Tensor sfc_ca_linear_blocked(
    at::Tensor& /*mat1*/, at::Tensor& /*mat2*/,
    const std::optional<at::Tensor>& /*bias*/,
    bool /*blocked_input*/, bool /*blocked_output*/) {
  return stub_unavailable("sfc_ca_linear_blocked");
}
at::Tensor sfc_ca_linear_silu(at::Tensor& /*mat1*/, at::Tensor& /*mat2*/,
                              const std::optional<at::Tensor>& /*bias*/) {
  return stub_unavailable("sfc_ca_linear_silu");
}
at::Tensor sfc_ca_fused_linear_sigmoid_mul(
    at::Tensor& /*mat1*/, at::Tensor& /*mat2*/,
    const std::optional<at::Tensor>& /*bias*/, const at::Tensor& /*post_mul_mat*/) {
  return stub_unavailable("sfc_ca_fused_linear_sigmoid_mul");
}
at::Tensor sfc_ca_block_activation(at::Tensor& /*input*/, int64_t /*bm*/,
                                   int64_t /*bk*/) {
  return stub_unavailable("sfc_ca_block_activation");
}
at::Tensor sfc_ca_unblock_activation(at::Tensor& /*input*/) {
  return stub_unavailable("sfc_ca_unblock_activation");
}
at::Tensor sfc_ca_convert_weight_packed_int8(at::Tensor& /*weight*/,
                                             at::Tensor& /*scale*/) {
  return stub_unavailable("sfc_ca_convert_weight_packed_int8");
}
at::Tensor sfc_ca_int8_linear(at::Tensor& /*x*/, at::Tensor& /*pw*/,
                              at::Tensor& /*w_scale*/,
                              const std::optional<at::Tensor>& /*bias*/,
                              const std::optional<at::Tensor>& /*out*/,
                              bool /*blocked_input*/) {
  return stub_unavailable("sfc_ca_int8_linear");
}
at::Tensor sfc_ca_int8_linear_silu(at::Tensor& /*x*/, at::Tensor& /*pw*/,
                                   at::Tensor& /*w_scale*/,
                                   const std::optional<at::Tensor>& /*bias*/) {
  return stub_unavailable("sfc_ca_int8_linear_silu");
}
at::Tensor sfc_ca_int8_fused_linear_sigmoid_mul(
    at::Tensor& /*x*/, at::Tensor& /*pw*/,
    at::Tensor& /*w_scale*/,
    const std::optional<at::Tensor>& /*bias*/,
    const at::Tensor& /*post_mul_mat*/) {
  return stub_unavailable("sfc_ca_int8_fused_linear_sigmoid_mul");
}
at::Tensor sfc_ca_int8_gemm_only(at::Tensor& /*x_u8*/, at::Tensor& /*pw*/,
                                  at::Tensor& /*w_scale*/,
                                  const std::optional<at::Tensor>& /*out*/,
                                  bool /*blocked_input*/) {
  return stub_unavailable("sfc_ca_int8_gemm_only");
}
int64_t sfc_ca_pick_blocked_bm(int64_t /*M*/, int64_t /*target*/) { return 0; }
void sfc_ca_print_gemm_profile() {}
void sfc_ca_reset_gemm_profile() {}
std::tuple<int64_t, int64_t> sfc_ca_linear_get_timing() { return {0, 0}; }
void sfc_ca_linear_reset_timing() {}
}  // namespace sfc_ca
}  // namespace sgl_kernel

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
  m.def("sfc_ca_convert_weight_packed(Tensor weight) -> Tensor");
  m.def("sfc_ca_linear(Tensor mat1, Tensor mat2, Tensor? bias) -> Tensor");
  m.def("sfc_ca_linear_silu(Tensor mat1, Tensor mat2, Tensor? bias) -> Tensor");
  m.def(
      "sfc_ca_fused_linear_sigmoid_mul(Tensor mat1, Tensor mat2, Tensor? bias, "
      "Tensor post_mul_mat) -> Tensor");
  m.def(
      "sfc_ca_linear_blocked_input(Tensor mat1, Tensor mat2, Tensor? bias) "
      "-> Tensor");
  m.def(
      "sfc_ca_linear_blocked(Tensor mat1, Tensor mat2, Tensor? bias, "
      "bool blocked_input, bool blocked_output) -> Tensor");
  m.def("sfc_ca_block_activation(Tensor input, int bm, int bk) -> Tensor");
  m.def("sfc_ca_unblock_activation(Tensor input) -> Tensor");
  m.def(
      "sfc_ca_convert_weight_packed_int8(Tensor weight, Tensor scale) "
      "-> Tensor");
  m.def(
      "sfc_ca_int8_linear(Tensor x, Tensor packed_weight, Tensor w_scale, "
      "Tensor? bias, Tensor? out=None, bool blocked_input=False) -> Tensor");
  m.def(
      "sfc_ca_int8_linear_silu(Tensor x, Tensor packed_weight, "
      "Tensor w_scale, Tensor? bias) -> Tensor");
  m.def(
      "sfc_ca_int8_fused_linear_sigmoid_mul(Tensor x, Tensor packed_weight, "
      "Tensor w_scale, Tensor? bias, Tensor post_mul_mat) -> Tensor");
  m.def(
      "sfc_ca_int8_gemm_only(Tensor x_u8, Tensor packed_weight, "
      "Tensor w_scale, Tensor? out=None, bool blocked_input=False) -> Tensor");
  m.def("sfc_ca_print_gemm_profile() -> ()",
        &sgl_kernel::sfc_ca::sfc_ca_print_gemm_profile);
  m.def("sfc_ca_reset_gemm_profile() -> ()",
        &sgl_kernel::sfc_ca::sfc_ca_reset_gemm_profile);
  m.def("sfc_ca_linear_get_timing() -> (int, int)",
        &sgl_kernel::sfc_ca::sfc_ca_linear_get_timing);
  m.def("sfc_ca_linear_reset_timing() -> ()",
        &sgl_kernel::sfc_ca::sfc_ca_linear_reset_timing);
  m.def("sfc_ca_pick_blocked_bm(int M, int target) -> int",
        &sgl_kernel::sfc_ca::sfc_ca_pick_blocked_bm);
}

TORCH_LIBRARY_IMPL(sgl_kernel, CPU, m) {
  m.impl("sfc_ca_convert_weight_packed", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_convert_weight_packed);
  m.impl("sfc_ca_linear", torch::kCPU, &sgl_kernel::sfc_ca::sfc_ca_linear);
  m.impl("sfc_ca_linear_blocked_input", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_linear_blocked_input);
  m.impl("sfc_ca_linear_blocked", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_linear_blocked);
  m.impl("sfc_ca_linear_silu", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_linear_silu);
  m.impl("sfc_ca_fused_linear_sigmoid_mul", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_fused_linear_sigmoid_mul);
  m.impl("sfc_ca_block_activation", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_block_activation);
  m.impl("sfc_ca_unblock_activation", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_unblock_activation);
  m.impl("sfc_ca_convert_weight_packed_int8", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_convert_weight_packed_int8);
  m.impl("sfc_ca_int8_linear", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_linear);
  m.impl("sfc_ca_int8_linear_silu", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_linear_silu);
  m.impl("sfc_ca_int8_fused_linear_sigmoid_mul", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_fused_linear_sigmoid_mul);
  m.impl("sfc_ca_int8_gemm_only", torch::kCPU,
         &sgl_kernel::sfc_ca::sfc_ca_int8_gemm_only);
}

#endif  // SGL_KERNEL_HAS_SFC_CA
