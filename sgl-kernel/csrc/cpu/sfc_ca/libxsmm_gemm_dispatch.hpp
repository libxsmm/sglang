/******************************************************************************
 * SGLang SFC-CA GEMM dispatcher.
 *
 * Self-contained x86 GEMM backend based on LIBXSMM BRGEMM micro-kernels with:
 *   1. Kernel caching (JIT'd kernels reused across calls with matching shapes)
 *   2. AMX tileconfig hoisted to parallel region boundaries
 *   3. VNNI-blocked weight cache (flat [K,N] -> [Nb][Kb][bk/v][bn][v])
 *   4. SFC (Space-Filling Curve) Cache-Aware GEMM with K-layer splitting
 *   5. kNN / roofline predictors for kbf and K_layers
 *   6. Pre-allocated scratch reused across all GEMMs
 *
 * Algorithm ported from the public research artifact accompanying the
 * SFC-CA GEMM work by Evangelos Georganas et al. (Intel Corp.,
 * BSD-3-Clause). No dependency on any third-party plugin; only libxsmm.
 ******************************************************************************/

#pragma once

#include <ATen/ATen.h>
#include <torch/torch.h>

#include <libxsmm.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

// ============================================================================
// Forward declarations for the predictors (sfc_models/*.c). Link against the
// C sources directly; no separate header dependency required.
// ============================================================================
extern "C" {
int predict_config_roofline_simple(long long M, long long N, long long K,
                                   int* kbf, int* K_layers);
void predict_config_knn(int M, int N, int K, int* out_kbf, int* out_K_layers);
}

namespace sgl_kernel {
namespace sfc_ca {

// ----------------------------------------------------------------------------
// Post-op op-id constants (mirror libxsmm meltw semantics).
//   1=relu  2=gelu_erf  3=gelu_tanh  4=silu  5=sigmoid  6=tanh
//   101=binary_mul (external buffer)  102=binary_add (external buffer)
// ----------------------------------------------------------------------------
enum PostOpId : int64_t {
  POST_OP_NONE     = 0,
  POST_OP_RELU     = 1,
  POST_OP_GELU_ERF = 2,
  POST_OP_GELU_TANH = 3,
  POST_OP_SILU     = 4,
  POST_OP_SIGMOID  = 5,
  POST_OP_TANH     = 6,
  POST_OP_MUL      = 101,
  POST_OP_ADD      = 102,
};

// ----------------------------------------------------------------------------
// Env-var helpers
// ----------------------------------------------------------------------------
static inline int env2int(const char* name, int default_val) {
  const char* val = std::getenv(name);
  return val ? std::atoi(val) : default_val;
}

// ----------------------------------------------------------------------------
// Configuration constants
// ----------------------------------------------------------------------------
static const int SFC_BM = env2int("SGLANG_SFC_BM", 32);
static const int SFC_BN = env2int("SGLANG_SFC_BN", 32);
static const int SFC_BK = env2int("SGLANG_SFC_BK", 32);
static const int SFC_MSTEP = env2int("SGLANG_SFC_MSTEP", 1);
static const int SFC_NSTEP = env2int("SGLANG_SFC_NSTEP", 1);
static const int USE_ROOFLINE = env2int("SGLANG_SFC_ROOFLINE", 0);  // 0=kNN, 1=roofline
static const int SFC_UNROLL_HINT = env2int("SGLANG_SFC_UNROLL_HINT", 16);
static constexpr int MAX_K_LAYERS = 16;

// ----------------------------------------------------------------------------
// dtype helpers
// ----------------------------------------------------------------------------
static inline int vnni_factor(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBFloat16:
    case at::kHalf: return 2;
    case at::kChar:
    case at::kByte: return 4;
    default: return 1;
  }
}

static inline libxsmm_datatype to_xsmm_dtype(at::ScalarType dtype) {
  switch (dtype) {
    case at::kFloat: return LIBXSMM_DATATYPE_F32;
    case at::kBFloat16: return LIBXSMM_DATATYPE_BF16;
    case at::kHalf: return LIBXSMM_DATATYPE_F16;
    default: return LIBXSMM_DATATYPE_BF16;
  }
}

// ============================================================================
// Gilbert/Hilbert SFC for 2D -> 1D
// ============================================================================
namespace sfc {
static inline int sgn(int x) { return (x > 0) - (x < 0); }

static int gilbert_d2xy_r(int dst_idx, int cur_idx, int* xres, int* yres,
                          int ax, int ay, int bx, int by) {
  int w = abs(ax + ay), h = abs(bx + by);
  int dax = sgn(ax), day = sgn(ay), dbx = sgn(bx), dby = sgn(by);
  int di = dst_idx - cur_idx;
  if (h == 1) { *xres += dax * di; *yres += day * di; return 0; }
  if (w == 1) { *xres += dbx * di; *yres += dby * di; return 0; }

  int ax2 = ax >> 1, ay2 = ay >> 1, bx2 = bx >> 1, by2 = by >> 1;
  int w2 = abs(ax2 + ay2), h2 = abs(bx2 + by2);

  if (2 * w > 3 * h) {
    if ((ax2 & 1) && (w2 > 2)) { ax2 += dax; ay2 += day; }
    int nxt = cur_idx + abs((ax2 + ay2) * (bx + by));
    if (dst_idx < nxt)
      return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, ax2, ay2, bx, by);
    *xres += ax2; *yres += ay2;
    return gilbert_d2xy_r(dst_idx, nxt, xres, yres, ax - ax2, ay - ay2, bx, by);
  } else {
    if ((bx2 & 1) && (h2 > 2)) { bx2 += dbx; by2 += dby; }
    int nxt1 = cur_idx + abs((bx2 + by2) * (ax2 + ay2));
    int nxt2 = nxt1 + abs((ax + ay) * ((bx - bx2) + (by - by2)));
    if (dst_idx < nxt1)
      return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, bx2, by2, ax2, ay2);
    if (dst_idx < nxt2) {
      *xres += bx2; *yres += by2;
      return gilbert_d2xy_r(dst_idx, nxt1, xres, yres, ax, ay,
                            bx - bx2, by - by2);
    }
    *xres += (ax - dax) + (bx2 - dbx);
    *yres += (ay - day) + (by2 - dby);
    return gilbert_d2xy_r(dst_idx, nxt2, xres, yres, -bx2, -by2,
                          -(ax - ax2), -(ay - ay2));
  }
}

static inline void gilbert_d2xy(int* x, int* y, int idx, int w, int h) {
  *x = 0; *y = 0;
  if (w >= h) gilbert_d2xy_r(idx, 0, x, y, w, 0, 0, h);
  else gilbert_d2xy_r(idx, 0, x, y, 0, h, w, 0);
}
}  // namespace sfc

// ============================================================================
// SFC index map cache (one map per (Mb, Nb))
// ============================================================================
struct SfcIndexMap {
  std::vector<uint32_t> m_indices;
  std::vector<uint32_t> n_indices;
  uint32_t Mb, Nb;
};

class SfcIndexMapCache {
 public:
  static SfcIndexMapCache& instance() {
    static SfcIndexMapCache c;
    return c;
  }
  const SfcIndexMap& get(uint32_t Mb, uint32_t Nb) {
    uint64_t key = (uint64_t(Mb) << 32) | Nb;
    {
      std::shared_lock<std::shared_mutex> rl(mu_);
      auto it = cache_.find(key);
      if (it != cache_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wl(mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    SfcIndexMap m;
    m.Mb = Mb; m.Nb = Nb;
    int64_t n_tasks = int64_t(Mb) * Nb;
    m.m_indices.resize(n_tasks);
    m.n_indices.resize(n_tasks);

    const uint32_t mstep = (uint32_t)std::max(1, SFC_MSTEP);
    const uint32_t nstep = (uint32_t)std::max(1, SFC_NSTEP);
    const uint32_t Mb_c = Mb / mstep;
    const uint32_t Nb_c = Nb / nstep;

    if (Mb_c > 0 && Nb_c > 0 && mstep * nstep > 1) {
      int64_t n_c_tasks = int64_t(Mb_c) * Nb_c;
      for (int64_t i = 0; i < n_c_tasks; i++) {
        int col_idx, row_idx;
        sfc::gilbert_d2xy(&col_idx, &row_idx, (int)i, (int)Mb_c, (int)Nb_c);
        for (uint32_t ms = 0; ms < mstep; ms++)
          for (uint32_t ns = 0; ns < nstep; ns++) {
            int64_t fi = i * mstep * nstep + ms * nstep + ns;
            if (fi < n_tasks) {
              m.m_indices[fi] = (uint32_t)(col_idx * mstep + ms);
              m.n_indices[fi] = (uint32_t)(row_idx * nstep + ns);
            }
          }
      }
      int64_t filled = n_c_tasks * mstep * nstep;
      for (int64_t i = filled; i < n_tasks; i++) {
        m.m_indices[i] = (uint32_t)((i - filled) / Nb);
        m.n_indices[i] = (uint32_t)((i - filled) % Nb);
      }
    } else {
      for (int64_t i = 0; i < n_tasks; i++) {
        int col_idx, row_idx;
        sfc::gilbert_d2xy(&col_idx, &row_idx, (int)i, (int)Mb, (int)Nb);
        m.m_indices[i] = (uint32_t)col_idx;
        m.n_indices[i] = (uint32_t)row_idx;
      }
    }
    auto [ins_it, _] = cache_.emplace(key, std::move(m));
    return ins_it->second;
  }

 private:
  std::unordered_map<uint64_t, SfcIndexMap> cache_;
  std::shared_mutex mu_;
};

// ============================================================================
// Blocked weight cache: flat [K,N] -> [Nb][Kb][bk/v][bn][v] VNNI
// ============================================================================
struct BlockedWeightKey {
  const void* data_ptr;
  int64_t K, N;
  int bk, bn;
  bool operator==(const BlockedWeightKey& o) const {
    return data_ptr == o.data_ptr && K == o.K && N == o.N && bk == o.bk && bn == o.bn;
  }
};
struct BlockedWeightKeyHash {
  size_t operator()(const BlockedWeightKey& k) const {
    size_t h = std::hash<const void*>{}(k.data_ptr);
    h ^= std::hash<int64_t>{}(k.K) << 1;
    h ^= std::hash<int64_t>{}(k.N) << 2;
    h ^= std::hash<int>{}(k.bk) << 3;
    h ^= std::hash<int>{}(k.bn) << 4;
    return h;
  }
};

class BlockedWeightCache {
 public:
  static BlockedWeightCache& instance() {
    static BlockedWeightCache c;
    return c;
  }
  at::Tensor get_or_create(const at::Tensor& weight_flat, int bk, int bn) {
    TORCH_CHECK(weight_flat.dim() == 2 && weight_flat.is_contiguous(),
                "sfc_ca: weight must be 2D contiguous [K,N]");
    BlockedWeightKey key{weight_flat.data_ptr(), weight_flat.size(0),
                         weight_flat.size(1), bk, bn};
    {
      std::shared_lock<std::shared_mutex> rl(mu_);
      auto it = cache_.find(key);
      if (it != cache_.end()) return it->second.second;
    }
    std::unique_lock<std::shared_mutex> wl(mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second.second;
    auto blocked = do_convert(weight_flat, bk, bn);
    cache_[key] = {weight_flat, blocked};
    return blocked;
  }

 private:
  static at::Tensor do_convert(const at::Tensor& w, int bk, int bn) {
    const int64_t K = w.size(0), N = w.size(1);
    const int v = vnni_factor(w.scalar_type());
    TORCH_CHECK(K % bk == 0 && N % bn == 0,
                "sfc_ca: dims must divide block sizes");
    TORCH_CHECK(bk % v == 0, "sfc_ca: bk must divide VNNI factor");
    const int64_t Kb = K / bk, Nb = N / bn, bk_v = bk / v;
    at::Tensor blocked = at::empty({Nb, Kb, bk_v, bn, v}, w.options());
    const int64_t es = w.element_size();
    const char* src = (const char*)w.data_ptr();
    char* dst = (char*)blocked.data_ptr();

#pragma omp parallel for collapse(2) schedule(static)
    for (int64_t nb = 0; nb < Nb; nb++)
      for (int64_t kb = 0; kb < Kb; kb++) {
        char* dblk = dst + ((nb * Kb + kb) * bk_v * bn * v) * es;
        for (int64_t kk_v = 0; kk_v < bk_v; kk_v++)
          for (int64_t nn = 0; nn < bn; nn++)
            for (int vi = 0; vi < v; vi++) {
              int64_t kk = kk_v * v + vi;
              int64_t k = kb * bk + kk;
              int64_t n = nb * bn + nn;
              int64_t soff = (k * N + n) * es;
              int64_t doff = ((kk_v * bn + nn) * v + vi) * es;
              std::memcpy(dblk + doff, src + soff, es);
            }
      }
    return blocked;
  }

  std::unordered_map<BlockedWeightKey,
                     std::pair<at::Tensor, at::Tensor>,
                     BlockedWeightKeyHash> cache_;
  std::shared_mutex mu_;
};

// ============================================================================
// Post-op kernel cache: TPP-fused unary/binary chain applied per output block
// right after BRGEMM completes that block. Keyed by (rows, cols, ld_in,
// ld_tmp, dtype, op_id) so the LIBXSMM JIT happens once per shape+op.
// ============================================================================
struct FusedPostOp {
  enum Type { NONE = 0, UNARY, SILU, BINARY_ADD, BINARY_MUL };
  Type type = NONE;
  libxsmm_meltwfunction_unary unary_kernel = nullptr;
  libxsmm_meltwfunction_binary binary_kernel = nullptr;
  int64_t ld_tmp = 0;
  bool valid() const {
    switch (type) {
      case UNARY: return unary_kernel != nullptr;
      case SILU: return unary_kernel != nullptr && binary_kernel != nullptr;
      case BINARY_ADD:
      case BINARY_MUL: return binary_kernel != nullptr;
      default: return false;
    }
  }
};

struct FusedPostOpKey {
  int64_t rows, cols, ld_in, ld_tmp;
  libxsmm_datatype dtype;
  int64_t op_id;
  bool operator==(const FusedPostOpKey& o) const {
    return rows == o.rows && cols == o.cols && ld_in == o.ld_in &&
           ld_tmp == o.ld_tmp && dtype == o.dtype && op_id == o.op_id;
  }
};
struct FusedPostOpKeyHash {
  size_t operator()(const FusedPostOpKey& k) const {
    size_t h = std::hash<int64_t>{}(k.rows);
    h ^= std::hash<int64_t>{}(k.cols) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.ld_in) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.op_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

class PostOpCache {
 public:
  static PostOpCache& instance() {
    static PostOpCache c;
    return c;
  }
  const FusedPostOp& get(int64_t rows, int64_t cols, int64_t ld_in,
                         int64_t ld_tmp, libxsmm_datatype dtype, int64_t op_id) {
    FusedPostOpKey key{rows, cols, ld_in, ld_tmp, dtype, op_id};
    {
      std::shared_lock<std::shared_mutex> rl(mu_);
      auto it = cache_.find(key);
      if (it != cache_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wl(mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    FusedPostOp f;
    auto mk_unary = [&](libxsmm_meltw_unary_type ty, int64_t ldi, int64_t ldo) {
      libxsmm_meltw_unary_shape s;
      memset(&s, 0, sizeof(s));
      s.m = cols; s.n = rows;
      s.ldi = ldi; s.ldo = ldo;
      s.in0_type = dtype; s.out_type = dtype;
      s.comp_type = LIBXSMM_DATATYPE_F32;
      return libxsmm_dispatch_meltw_unary(ty, s, LIBXSMM_MELTW_FLAG_UNARY_NONE);
    };
    auto mk_binary = [&](libxsmm_meltw_binary_type ty,
                         int64_t ldi0, int64_t ldi1, int64_t ldo) {
      libxsmm_meltw_binary_shape s;
      memset(&s, 0, sizeof(s));
      s.m = cols; s.n = rows;
      s.ldi = ldi0; s.ldi2 = ldi1; s.ldo = ldo;
      s.in0_type = dtype; s.in1_type = dtype; s.out_type = dtype;
      s.comp_type = LIBXSMM_DATATYPE_F32;
      return libxsmm_dispatch_meltw_binary(ty, s, LIBXSMM_MELTW_FLAG_BINARY_NONE);
    };

    switch (op_id) {
      case POST_OP_RELU:
        f.type = FusedPostOp::UNARY;
        f.unary_kernel = mk_unary(LIBXSMM_MELTW_TYPE_UNARY_RELU, ld_in, ld_in);
        break;
      case POST_OP_GELU_ERF:
      case POST_OP_GELU_TANH:
        f.type = FusedPostOp::UNARY;
        // LIBXSMM exposes a single GELU op; treat both ids the same.
        f.unary_kernel = mk_unary(LIBXSMM_MELTW_TYPE_UNARY_GELU, ld_in, ld_in);
        break;
      case POST_OP_SIGMOID:
        f.type = FusedPostOp::UNARY;
        f.unary_kernel = mk_unary(LIBXSMM_MELTW_TYPE_UNARY_SIGMOID, ld_in, ld_in);
        break;
      case POST_OP_TANH:
        f.type = FusedPostOp::UNARY;
        f.unary_kernel = mk_unary(LIBXSMM_MELTW_TYPE_UNARY_TANH, ld_in, ld_in);
        break;
      case POST_OP_SILU:
        // SiLU = x * sigmoid(x): sigmoid -> bn-strided temp, then mul.
        f.type = FusedPostOp::SILU;
        f.ld_tmp = ld_tmp;
        f.unary_kernel = mk_unary(LIBXSMM_MELTW_TYPE_UNARY_SIGMOID, ld_in, ld_tmp);
        f.binary_kernel = mk_binary(LIBXSMM_MELTW_TYPE_BINARY_MUL, ld_in, ld_tmp, ld_in);
        break;
      case POST_OP_MUL:
        f.type = FusedPostOp::BINARY_MUL;
        f.binary_kernel = mk_binary(LIBXSMM_MELTW_TYPE_BINARY_MUL, ld_in, ld_in, ld_in);
        break;
      case POST_OP_ADD:
        f.type = FusedPostOp::BINARY_ADD;
        f.binary_kernel = mk_binary(LIBXSMM_MELTW_TYPE_BINARY_ADD, ld_in, ld_in, ld_in);
        break;
      default:
        break;
    }
    auto [ins, _] = cache_.emplace(key, f);
    return ins->second;
  }

 private:
  std::unordered_map<FusedPostOpKey, FusedPostOp, FusedPostOpKeyHash> cache_;
  std::shared_mutex mu_;
};

// Apply a fused post-op to a single bm_use x bn output block.
static inline void apply_fused_postop(const FusedPostOp& f, void* c_out,
                                      int64_t bm_use, int64_t bn,
                                      size_t out_elem_size,
                                      const void* buf_block /*for BINARY*/) {
  switch (f.type) {
    case FusedPostOp::UNARY: {
      libxsmm_meltw_unary_param p;
      p.in.primary = c_out;
      p.out.primary = c_out;
      f.unary_kernel(&p);
      break;
    }
    case FusedPostOp::SILU: {
      // Allocate a small thread-local temp on the stack: bm_use*bn elements.
      // bm_use*bn is bounded by SFC_BM*SFC_BN (default 32*32*2B = 2KB).
      char tmp[bm_use * bn * out_elem_size];
      libxsmm_meltw_unary_param sp;
      sp.in.primary = c_out;
      sp.out.primary = tmp;
      f.unary_kernel(&sp);
      libxsmm_meltw_binary_param mp;
      mp.in0.primary = c_out;
      mp.in1.primary = tmp;
      mp.out.primary = c_out;
      f.binary_kernel(&mp);
      break;
    }
    case FusedPostOp::BINARY_ADD:
    case FusedPostOp::BINARY_MUL: {
      libxsmm_meltw_binary_param bp;
      bp.in0.primary = c_out;
      bp.in1.primary = const_cast<void*>(buf_block);
      bp.out.primary = c_out;
      f.binary_kernel(&bp);
      break;
    }
    default: break;
  }
}

// ============================================================================
// BRGEMM kernel cache (per (bm, bn, bk, lda, ldc, dtype, brcount, beta))
// ============================================================================
struct KernelConfig {
  int64_t bm, bn, bk;
  int64_t lda, ldc;
  libxsmm_datatype dtype_a, dtype_b, dtype_c;
  int64_t brcount;
  float beta;
  // false: activation is flat row-major [M,K], lda=K, BR stride along K is
  //        bk elements (next bk-stripe within the same row band).
  // true : activation is blocked [Mb,Kb,bm,bk], lda=bk (row stride within
  //        a tile), BR stride along K is bm*bk elements (next K-tile of the
  //        same M-band, which is contiguous in memory).
  bool blocked_input;
  bool operator==(const KernelConfig& o) const {
    return bm == o.bm && bn == o.bn && bk == o.bk && lda == o.lda && ldc == o.ldc &&
           dtype_a == o.dtype_a && dtype_b == o.dtype_b && dtype_c == o.dtype_c &&
           brcount == o.brcount && beta == o.beta &&
           blocked_input == o.blocked_input;
  }
};
struct KernelConfigHash {
  size_t operator()(const KernelConfig& k) const {
    size_t h = 0;
    auto mix = [&](size_t x) {
      h ^= x + 0x9e3779b9 + (h << 6) + (h >> 2);
    };
    mix(std::hash<int64_t>{}(k.bm));
    mix(std::hash<int64_t>{}(k.bn));
    mix(std::hash<int64_t>{}(k.bk));
    mix(std::hash<int64_t>{}(k.lda));
    mix(std::hash<int64_t>{}(k.ldc));
    mix(std::hash<int>{}(k.dtype_a));
    mix(std::hash<int64_t>{}(k.brcount));
    mix(std::hash<int>{}((int)(k.beta * 10.0f)));
    mix(std::hash<bool>{}(k.blocked_input));
    return h;
  }
};

struct CachedKernels {
  libxsmm_gemmfunction brgemm_kernel;
  libxsmm_tilecfgfunction tileconfig_kernel;
  libxsmm_tilecfgfunction tilerelease_kernel;
  libxsmm_meltwfunction_unary zero_kernel;
};

class KernelCache {
 public:
  static KernelCache& instance() {
    static KernelCache c;
    return c;
  }
  const CachedKernels& get(const KernelConfig& cfg) {
    {
      std::shared_lock<std::shared_mutex> rl(mu_);
      auto it = cache_.find(cfg);
      if (it != cache_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wl(mu_);
    auto it = cache_.find(cfg);
    if (it != cache_.end()) return it->second;
    CachedKernels k = dispatch(cfg);
    auto [ins, _] = cache_.emplace(cfg, k);
    return ins->second;
  }

 private:
  static CachedKernels dispatch(const KernelConfig& cfg) {
    CachedKernels k{};
    libxsmm_gemm_shape l_shape;
    memset(&l_shape, 0, sizeof(l_shape));
    // Convention: user C[M,N] += A[M,K] * B_vnni[K,N]; LIBXSMM is col-major
    // so swap M<->N. Weight is LIBXSMM's A operand (VNNI-format).
    l_shape.m = cfg.bn;
    l_shape.n = cfg.bm;
    l_shape.k = cfg.bk;
    l_shape.lda = cfg.bn;
    l_shape.ldb = cfg.lda;  // user activation leading dim = K
    l_shape.ldc = cfg.ldc;
    l_shape.a_in_type = cfg.dtype_b;  // LIBXSMM A = weight type
    l_shape.b_in_type = cfg.dtype_a;  // LIBXSMM B = activation type
    l_shape.out_type = cfg.dtype_c;
    l_shape.comp_type = LIBXSMM_DATATYPE_F32;

    unsigned int flags = LIBXSMM_GEMM_FLAG_VNNI_A;
    unsigned int flags_notc = flags |
        LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG |
        LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
    if (cfg.beta == 0.0f) flags_notc |= LIBXSMM_GEMM_FLAG_BETA_0;

    libxsmm_gemm_batch_reduce_config br;
    memset(&br, 0, sizeof(br));
    br.br_type = LIBXSMM_GEMM_BATCH_REDUCE_STRIDE;
    br.br_stride_a_hint = cfg.bk * cfg.bn * libxsmm_typesize(cfg.dtype_b);
    // Activation BR stride along K:
    //   flat    : next bk-stripe is bk elements over (row stride within the
    //             same bm-band of A[M,K]).
    //   blocked : next K-tile is the next [bm,bk] block in the [Mb,Kb,bm,bk]
    //             buffer, which is bm*bk elements away.
    br.br_stride_b_hint = (cfg.blocked_input ? cfg.bm * cfg.bk : cfg.bk) *
                          libxsmm_typesize(cfg.dtype_a);
    br.br_unroll_hint = std::min((int)cfg.brcount, 8);

    k.brgemm_kernel = libxsmm_dispatch_brgemm(
        l_shape, flags_notc, LIBXSMM_GEMM_PREFETCH_NONE, br);
    TORCH_CHECK(k.brgemm_kernel != nullptr,
        "libxsmm_dispatch_brgemm returned NULL for m=", l_shape.m,
        " n=", l_shape.n, " k=", l_shape.k,
        " lda=", l_shape.lda, " ldb=", l_shape.ldb, " ldc=", l_shape.ldc,
        " br_stride_a=", br.br_stride_a_hint,
        " br_stride_b=", br.br_stride_b_hint,
        " br_unroll=", br.br_unroll_hint,
        " flags=0x", std::hex, flags_notc, std::dec,
        " blocked_input=", cfg.blocked_input,
        " bm=", cfg.bm, " bn=", cfg.bn, " bk=", cfg.bk);

    unsigned int tc_flags = flags | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG;
    k.tileconfig_kernel = libxsmm_dispatch_tilecfg_gemm(l_shape, tc_flags);
    unsigned int tr_flags = flags | LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
    k.tilerelease_kernel = libxsmm_dispatch_tilecfg_gemm(l_shape, tr_flags);

    libxsmm_meltw_unary_shape zs;
    memset(&zs, 0, sizeof(zs));
    zs.m = cfg.bn; zs.n = cfg.bm;
    zs.ldi = cfg.ldc; zs.ldo = cfg.ldc;
    zs.in0_type = cfg.dtype_c; zs.out_type = cfg.dtype_c;
    zs.comp_type = LIBXSMM_DATATYPE_F32;
    k.zero_kernel = libxsmm_dispatch_meltw_unary(
        LIBXSMM_MELTW_TYPE_UNARY_XOR, zs, LIBXSMM_MELTW_FLAG_UNARY_NONE);
    return k;
  }

  std::unordered_map<KernelConfig, CachedKernels, KernelConfigHash> cache_;
  std::shared_mutex mu_;
};

// ============================================================================
// Per-(M,N,K,bk,bn,dtype) execution plan cache: kbf, K_layers, SFC map ptr,
// kernel ptrs, reduction kernels. ONE hash lookup per call after warmup.
// ============================================================================
struct GemmPlanKey {
  int64_t M, N, K;
  int bk, bn;
  libxsmm_datatype dtype;
  // When true, the activation arrives already in [Mb,Kb,bm,bk] layout. The
  // bm comes from the input tensor (not the global SFC_BM heuristic), so it
  // becomes part of the cache key as well.
  bool blocked_input;
  // When true, the result is written in [Mb,Nb,bm,bn] layout (ldc=bn instead
  // of N); reduce/add kernels are dispatched with blocked strides too.
  bool blocked_output;
  int bm_blocked;  // bm of the blocked activation; 0 when blocked_input=false
  bool operator==(const GemmPlanKey& o) const {
    return M == o.M && N == o.N && K == o.K && bk == o.bk && bn == o.bn &&
           dtype == o.dtype && blocked_input == o.blocked_input &&
           blocked_output == o.blocked_output && bm_blocked == o.bm_blocked;
  }
};
struct GemmPlanKeyHash {
  size_t operator()(const GemmPlanKey& k) const {
    size_t h = std::hash<int64_t>{}(k.M);
    h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.bk) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.bn) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<bool>{}(k.blocked_input) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<bool>{}(k.blocked_output) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.bm_blocked) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct SfcCaPlan {
  int64_t bm, bm_rem, Mb_full, Mb, Nb, Kb;
  int64_t K_layers, Kb_per_layer, Kb_last_layer, brcount, kbf;
  bool blocked_input;
  bool blocked_output;
  const SfcIndexMap* sfc_map;
  const CachedKernels* kernels_b0;
  const CachedKernels* kernels_b1;
  const CachedKernels* kernels_b0_rem;
  const CachedKernels* kernels_b1_rem;
  libxsmm_meltwfunction_binary add_kernel;
  libxsmm_meltwfunction_binary add_kernel_rem;
  libxsmm_meltwfunction_unary reduce_kernel;
  libxsmm_meltwfunction_binary add_row_kernel;
};

class GemmPlanCache {
 public:
  static GemmPlanCache& instance() {
    static GemmPlanCache c;
    return c;
  }
  const SfcCaPlan& get(int64_t M, int64_t N, int64_t K, int bk, int bn,
                       libxsmm_datatype xdt, int64_t Nb, int64_t Kb,
                       bool blocked_input = false, int bm_blocked = 0,
                       bool blocked_output = false) {
    GemmPlanKey key{M, N, K, bk, bn, xdt, blocked_input, blocked_output,
                    blocked_input ? bm_blocked : 0};
    {
      std::shared_lock<std::shared_mutex> rl(mu_);
      auto it = plans_.find(key);
      if (it != plans_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wl(mu_);
    auto it = plans_.find(key);
    if (it != plans_.end()) return it->second;

    SfcCaPlan p;
    p.blocked_input = blocked_input;
    p.blocked_output = blocked_output;
    if (blocked_input) {
      TORCH_CHECK(bm_blocked > 0 && M % bm_blocked == 0,
                  "sfc_ca plan: blocked_input requires M % bm == 0, got M=",
                  M, " bm=", bm_blocked);
      p.bm = bm_blocked;
      p.bm_rem = 0;
    } else {
      p.bm = SFC_BM;
      p.bm_rem = M % p.bm;
    }
    if (blocked_output) {
      TORCH_CHECK(p.bm_rem == 0,
                  "sfc_ca plan: blocked_output requires M % bm == 0, got M=",
                  M, " bm=", p.bm);
    }
    p.Mb_full = M / p.bm;
    p.Mb = p.Mb_full + (p.bm_rem > 0 ? 1 : 0);
    p.Nb = Nb; p.Kb = Kb;

    int pred_kbf = 1, pred_K_layers = 1;
    if (M <= 4) {
      pred_K_layers = 1; pred_kbf = 1;
    } else if (USE_ROOFLINE) {
      predict_config_roofline_simple(N, M, K, &pred_kbf, &pred_K_layers);
    } else {
      predict_config_knn((int)N, (int)M, (int)K, &pred_kbf, &pred_K_layers);
    }

    static const int kl_over = env2int("SGLANG_SFC_KLAYERS", 0);
    static const int kbf_over = env2int("SGLANG_SFC_KBF", 0);
    p.K_layers = std::min((int64_t)MAX_K_LAYERS,
                          (kl_over > 0) ? (int64_t)kl_over : (int64_t)pred_K_layers);
    if (p.K_layers < 1) p.K_layers = 1;
    p.Kb_per_layer = (Kb + p.K_layers - 1) / p.K_layers;
    p.Kb_last_layer = Kb - (p.K_layers - 1) * p.Kb_per_layer;
    int eff_kbf = (kbf_over > 0) ? kbf_over : pred_kbf;
    if (eff_kbf < 1) eff_kbf = 1;
    p.kbf = eff_kbf;
    p.brcount = (p.Kb_per_layer + eff_kbf - 1) / eff_kbf;

    static const int verbose = env2int("SGLANG_SFC_VERBOSE", 0);
    if (verbose) {
      fprintf(stderr,
              "[sfc_ca] plan M=%lld N=%lld K=%lld bk=%d bn=%d -> "
              "K_layers=%lld kbf=%d brcount=%lld bm=%lld (Mb_full=%lld rem=%lld)\n",
              (long long)M, (long long)N, (long long)K, bk, bn,
              (long long)p.K_layers, eff_kbf, (long long)p.brcount,
              (long long)p.bm, (long long)p.Mb_full, (long long)p.bm_rem);
    }

    p.sfc_map = &SfcIndexMapCache::instance().get((uint32_t)p.Mb, (uint32_t)p.Nb);

    // lda for the activation (l_shape.ldb in LIBXSMM's convention):
    //   flat    : K (row stride of the [M,K] tensor)
    //   blocked : bk (row stride within a [bm,bk] tile)
    const int64_t act_lda = blocked_input ? (int64_t)bk : K;
    // ldc for the output:
    //   flat    : N (row stride of the [M,N] tensor)
    //   blocked : bn (row stride within a [bm,bn] tile)
    const int64_t out_ldc = blocked_output ? (int64_t)bn : N;
    KernelConfig cb0{p.bm, (int64_t)bn, (int64_t)bk, act_lda, out_ldc,
                     xdt, xdt, xdt, p.brcount, 0.0f, blocked_input};
    KernelConfig cb1 = cb0; cb1.beta = 1.0f;
    p.kernels_b0 = &KernelCache::instance().get(cb0);
    p.kernels_b1 = &KernelCache::instance().get(cb1);
    if (p.bm_rem > 0) {
      KernelConfig rb0 = cb0; rb0.bm = p.bm_rem;
      KernelConfig rb1 = rb0; rb1.beta = 1.0f;
      p.kernels_b0_rem = &KernelCache::instance().get(rb0);
      p.kernels_b1_rem = &KernelCache::instance().get(rb1);
    } else {
      p.kernels_b0_rem = nullptr;
      p.kernels_b1_rem = nullptr;
    }

    p.add_kernel = nullptr;
    p.add_kernel_rem = nullptr;
    p.reduce_kernel = nullptr;
    p.add_row_kernel = nullptr;
    if (p.K_layers > 1) {
      // Strides for binary add (K_layers==2) and add_row (K_layers>2):
      //   flat output    : row stride within a block is N
      //   blocked output : row stride within a block is bn (tile is contiguous)
      const int64_t row_stride = blocked_output ? (int64_t)bn : N;
      libxsmm_meltw_binary_shape as;
      memset(&as, 0, sizeof(as));
      as.m = bn; as.n = p.bm;
      as.ldi = row_stride; as.ldi2 = row_stride; as.ldo = row_stride;
      as.in0_type = xdt; as.in1_type = xdt; as.out_type = xdt;
      as.comp_type = LIBXSMM_DATATYPE_F32;
      p.add_kernel = libxsmm_dispatch_meltw_binary(
          LIBXSMM_MELTW_TYPE_BINARY_ADD, as, LIBXSMM_MELTW_FLAG_BINARY_NONE);
      if (p.bm_rem > 0) {
        libxsmm_meltw_binary_shape as_r = as;
        as_r.n = p.bm_rem;
        p.add_kernel_rem = libxsmm_dispatch_meltw_binary(
            LIBXSMM_MELTW_TYPE_BINARY_ADD, as_r, LIBXSMM_MELTW_FLAG_BINARY_NONE);
      } else {
        p.add_kernel_rem = p.add_kernel;
      }
      if (p.K_layers > 2) {
        // Across-layer stride (between two scratch tiles for the same
        // (i_mb,i_nb,r)) is one full layer = M*N elements in BOTH layouts:
        //   flat   : layer step = M*N (row-major [M,N])
        //   blocked: layer step = Mb*Nb*bm*bn = M*N
        int64_t n_copies = p.K_layers - 1;
        libxsmm_meltw_unary_shape rs;
        memset(&rs, 0, sizeof(rs));
        rs.m = bn; rs.n = n_copies;
        rs.ldi = M * N; rs.ldo = bn;
        rs.in0_type = xdt; rs.out_type = xdt;
        rs.comp_type = LIBXSMM_DATATYPE_F32;
        p.reduce_kernel = libxsmm_dispatch_meltw_unary(
            LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ADD, rs,
            LIBXSMM_MELTW_FLAG_UNARY_REDUCE_COLS);
        libxsmm_meltw_binary_shape rad;
        memset(&rad, 0, sizeof(rad));
        rad.m = bn; rad.n = 1;
        rad.ldi = bn; rad.ldi2 = row_stride; rad.ldo = row_stride;
        rad.in0_type = xdt; rad.in1_type = xdt; rad.out_type = xdt;
        rad.comp_type = LIBXSMM_DATATYPE_F32;
        p.add_row_kernel = libxsmm_dispatch_meltw_binary(
            LIBXSMM_MELTW_TYPE_BINARY_ADD, rad, LIBXSMM_MELTW_FLAG_BINARY_NONE);
      }
    }
    auto [ins, _] = plans_.emplace(key, p);
    return ins->second;
  }

 private:
  std::unordered_map<GemmPlanKey, SfcCaPlan, GemmPlanKeyHash> plans_;
  std::shared_mutex mu_;
};

// ============================================================================
// Scratch pool: one pre-allocated buffer reused across all GEMMs.
// Grows on demand under a lock (first call); hot path is lock-free.
// ============================================================================
class ScratchPool {
 public:
  static ScratchPool& instance() {
    static ScratchPool p;
    return p;
  }
  void* get(size_t bytes) {
    if (bytes <= capacity_) return buffer_;
    std::lock_guard<std::mutex> lk(mu_);
    if (bytes > capacity_) {
      if (buffer_) libxsmm_free(buffer_);
      buffer_ = libxsmm_aligned_malloc(bytes, 2097152);
      TORCH_CHECK(buffer_ != nullptr, "sfc_ca: scratch alloc failed");
      capacity_ = bytes;
      memset(buffer_, 0, bytes);
    }
    return buffer_;
  }

 private:
  void* buffer_ = nullptr;
  size_t capacity_ = 0;
  std::mutex mu_;
};

// ============================================================================
// Prepacked weight + prepack helper
// ============================================================================
struct PrepackedWeight {
  at::Tensor blocked;
  int64_t K, N;
  int bk, bn;
  int64_t Kb, Nb;
  libxsmm_datatype dtype;

  // Fast-path kernel cache: avoids KernelCache hash-map lookups for repeated
  // (M, blocked_input) combinations.  In steady-state decode M=1, so this is
  // a perfect 1-entry cache with 100% hit rate.
  mutable struct {
    int64_t M = -1;
    bool blocked_input = false;
    const CachedKernels* kern_b0 = nullptr;
    const CachedKernels* kern_b1 = nullptr;
  } fast_cache;
};

inline PrepackedWeight prepack_weight(const at::Tensor& weight_flat,
                                      int bk = 0, int bn = 0) {
  TORCH_CHECK(weight_flat.dim() == 2 && weight_flat.is_contiguous(),
              "sfc_ca: weight must be 2D contiguous [K,N]");
  const int64_t K = weight_flat.size(0), N = weight_flat.size(1);
  const int v = vnni_factor(weight_flat.scalar_type());
  if (bk <= 0) bk = SFC_BK;
  if (bn <= 0) bn = SFC_BN;
  while (K % bk != 0 && bk > 1) bk--;
  while (N % bn != 0 && bn > 1) bn--;
  while (bk % v != 0 && bk > v) bk -= v;
  TORCH_CHECK(K % bk == 0 && N % bn == 0 && bk % v == 0,
              "sfc_ca: cannot find valid blocking for K=", K, " N=", N);
  PrepackedWeight pw;
  pw.blocked = BlockedWeightCache::instance().get_or_create(weight_flat, bk, bn);
  pw.K = K; pw.N = N;
  pw.bk = bk; pw.bn = bn;
  pw.Kb = K / bk; pw.Nb = N / bn;
  pw.dtype = to_xsmm_dtype(weight_flat.scalar_type());
  return pw;
}

// ============================================================================
// GEMM profiling
//   Enable: export SGLANG_SFC_CA_GEMM_PROFILE=1
//   On process exit (or via torch.ops.sgl_kernel.sfc_ca_print_gemm_profile())
//   prints a per-shape breakdown:
//     M, N, K | calls | time(ms) | avg/min/max TFLOPS | K_layers, kbf | GB/s*
//   *GB/s column shown only for memory-bound shapes (M <= 32).
// ============================================================================
class GemmProfiler {
 public:
  static GemmProfiler& instance() {
    static GemmProfiler prof;
    return prof;
  }

  bool enabled() const { return enabled_; }

  void record(int64_t M, int64_t N, int64_t K, double elapsed_s,
              int64_t K_layers, int64_t kbf, int64_t bytes_per_call,
              bool blocked_input = false, bool blocked_output = false) {
    if (!enabled_) return;
    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const double tflops = flops / elapsed_s / 1e12;
    const uint64_t ns = (uint64_t)(elapsed_s * 1e9);
    total_flops_.fetch_add((uint64_t)flops, std::memory_order_relaxed);
    total_ns_.fetch_add(ns, std::memory_order_relaxed);
    const uint64_t cnt =
        call_count_.fetch_add(1, std::memory_order_relaxed) + 1;

    {
      ShapeKey key{M, N, K, blocked_input, blocked_output};
      std::lock_guard<std::mutex> lk(shape_mu_);
      auto& s = shape_stats_[key];
      s.calls++;
      s.total_ns += ns;
      s.total_flops += (uint64_t)flops;
      s.total_bytes += (uint64_t)bytes_per_call;
      if (tflops < s.min_tflops) s.min_tflops = tflops;
      if (tflops > s.max_tflops) s.max_tflops = tflops;
      if (K_layers > 0) s.K_layers = K_layers;
      if (kbf > 0)      s.kbf = kbf;
    }

    // Auto-flush: print the running breakdown every N GEMM calls so the
    // user can see the profile without relying on clean shutdown (sglang's
    // scheduler subprocess is normally killed with SIGKILL on teardown,
    // which skips static destructors).
    //   export SGLANG_SFC_CA_GEMM_PROFILE_EVERY=N   (0 = off, default 0)
    if (print_every_ > 0 && (cnt % print_every_) == 0) {
      print_stats();
    }
  }

  void print_stats() {
    if (!enabled_) return;
    const uint64_t calls = call_count_.load();
    if (calls == 0) {
      fprintf(stderr, "[SFC_CA GEMM_PROFILE] No GEMM calls recorded.\n");
      return;
    }
    const uint64_t total_ns = total_ns_.load();
    const uint64_t total_flops = total_flops_.load();
    const double avg_tflops =
        (double)total_flops / (double)total_ns * 1e9 / 1e12;
    const double total_s = (double)total_ns / 1e9;
    fprintf(stderr,
            "\n[SFC_CA GEMM_PROFILE] %lu calls, total %.3fs, avg %.2f TFLOPS\n",
            (unsigned long)calls, total_s, avg_tflops);

    struct Entry {
      int64_t M, N, K;
      bool blocked_input, blocked_output;
      uint64_t calls, total_ns, total_flops, total_bytes;
      double min_tflops, max_tflops;
      int64_t K_layers, kbf;
    };
    std::vector<Entry> entries;
    {
      std::lock_guard<std::mutex> lk(shape_mu_);
      entries.reserve(shape_stats_.size());
      for (auto& kv : shape_stats_) {
        const auto& k = kv.first;
        const auto& s = kv.second;
        entries.push_back({k.M, k.N, k.K, k.blocked_input, k.blocked_output,
                           s.calls, s.total_ns, s.total_flops,
                           s.total_bytes, s.min_tflops, s.max_tflops,
                           s.K_layers, s.kbf});
      }
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) {
                return a.total_ns > b.total_ns;
              });

    fprintf(stderr, "[SFC_CA GEMM_PROFILE] Per-shape breakdown "
                    "(sorted by total time, MEM = M<=32 bandwidth view):\n");
    fprintf(stderr,
            "  %6s %6s %6s | %2s %2s | %6s | %9s | %7s %7s %7s | %3s %4s | %s\n",
            "M", "N", "K", "bi", "bo", "calls", "time(ms)", "avg_TF", "min_TF", "max_TF",
            "Kl", "kbf", "GB/s (mem-bound only)");
    fprintf(stderr, "  %s\n", std::string(102, '-').c_str());
    for (const auto& e : entries) {
      const double avg_tf =
          (double)e.total_flops / (double)e.total_ns * 1e9 / 1e12;
      const double time_ms = (double)e.total_ns / 1e6;
      if (e.M <= 32) {
        const double avg_gbps = (double)e.total_bytes / (double)e.total_ns;
        fprintf(stderr,
                "  %6ld %6ld %6ld | %2d %2d | %6lu | %9.2f | %7.2f %7.2f %7.2f | %3ld %4ld | %6.1f GB/s\n",
                (long)e.M, (long)e.N, (long)e.K,
                (int)e.blocked_input, (int)e.blocked_output,
                (unsigned long)e.calls,
                time_ms, avg_tf, e.min_tflops, e.max_tflops,
                (long)e.K_layers, (long)e.kbf, avg_gbps);
      } else {
        fprintf(stderr,
                "  %6ld %6ld %6ld | %2d %2d | %6lu | %9.2f | %7.2f %7.2f %7.2f | %3ld %4ld |\n",
                (long)e.M, (long)e.N, (long)e.K,
                (int)e.blocked_input, (int)e.blocked_output,
                (unsigned long)e.calls,
                time_ms, avg_tf, e.min_tflops, e.max_tflops,
                (long)e.K_layers, (long)e.kbf);
      }
    }
  }

  void reset() {
    total_flops_ = 0;
    total_ns_ = 0;
    call_count_ = 0;
    std::lock_guard<std::mutex> lk(shape_mu_);
    shape_stats_.clear();
  }

  ~GemmProfiler() { print_stats(); }

 private:
  GemmProfiler()
      : enabled_(env2int("SGLANG_SFC_CA_GEMM_PROFILE", 0) != 0),
        print_every_((uint64_t)env2int("SGLANG_SFC_CA_GEMM_PROFILE_EVERY",
                                       0)) {}

  bool enabled_;
  uint64_t print_every_;
  std::atomic<uint64_t> total_flops_{0};
  std::atomic<uint64_t> total_ns_{0};
  std::atomic<uint64_t> call_count_{0};

  struct ShapeKey {
    int64_t M, N, K;
    bool blocked_input;
    bool blocked_output;
    bool operator==(const ShapeKey& o) const {
      return M == o.M && N == o.N && K == o.K &&
             blocked_input == o.blocked_input &&
             blocked_output == o.blocked_output;
    }
  };
  struct ShapeKeyHash {
    size_t operator()(const ShapeKey& k) const noexcept {
      size_t h = std::hash<int64_t>{}(k.M);
      h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= ((size_t)k.blocked_input) * 0x9e3779b1 +
           ((size_t)k.blocked_output) * 0x85ebca77;
      return h;
    }
  };
  struct ShapeStats {
    uint64_t calls = 0;
    uint64_t total_ns = 0;
    uint64_t total_flops = 0;
    uint64_t total_bytes = 0;
    double min_tflops = 1e18;
    double max_tflops = 0.0;
    int64_t K_layers = 0;
    int64_t kbf = 0;
  };
  std::unordered_map<ShapeKey, ShapeStats, ShapeKeyHash> shape_stats_;
  std::mutex shape_mu_;
};

// ============================================================================
// Main GEMM execute: C[M,N] = A[M,K] @ B + bias (if bias defined)
// `result` is preallocated by the caller (size [M, N]).
// `post_op_ids` / `post_op_buffers` (optional) apply a TPP-fused chain of
// activations and binary ops directly on each output block:
//   * UNARY (RELU/GELU/SILU/SIGMOID/TANH) consumes no buffer.
//   * BINARY_ADD / BINARY_MUL consume the next entry from post_op_buffers
//     (each buffer must be contiguous, shape >= [M, N] in the working dtype).
// Post-ops are applied either inline in the BRGEMM loop (K_layers == 1) or
// in the K-layer reduction loop (K_layers > 1); the output block is hot in
// cache in both cases.
// ============================================================================
inline void sfc_ca_gemm_execute(const at::Tensor& input,
                                const PrepackedWeight& pw,
                                const at::Tensor& bias,
                                at::Tensor& result,
                                const std::vector<int64_t>& post_op_ids = {},
                                const std::vector<at::Tensor>& post_op_buffers = {},
                                bool blocked_input = false,
                                bool blocked_output = false) {
  TORCH_CHECK(!(blocked_output && !post_op_ids.empty()),
              "sfc_ca_gemm_execute: post-op fusion is not supported with "
              "blocked_output (chains in sglang do post-ops outside the linear).");
  // Effective M and bm differ depending on input layout:
  //   flat    : input is [M, K]; bm comes from the plan heuristic.
  //   blocked : input is [Mb, Kb, bm, bk]; M = Mb*bm, bm fixed by input.
  int64_t M;
  int bm_in_hint = 0;
  if (blocked_input) {
    TORCH_CHECK(input.dim() == 4,
                "sfc_ca_gemm_execute: blocked_input expects 4D input "
                "[Mb,Kb,bm,bk]");
    TORCH_CHECK(input.is_contiguous(),
                "sfc_ca_gemm_execute: blocked_input must be contiguous");
    const int64_t Mb_in = input.size(0);
    const int64_t Kb_in = input.size(1);
    bm_in_hint = (int)input.size(2);
    const int64_t bk_in = input.size(3);
    TORCH_CHECK(bk_in == pw.bk,
                "sfc_ca_gemm_execute: blocked bk=", bk_in,
                " mismatches packed weight bk=", pw.bk);
    TORCH_CHECK(Kb_in == pw.Kb,
                "sfc_ca_gemm_execute: blocked Kb=", Kb_in,
                " mismatches packed weight Kb=", pw.Kb);
    M = Mb_in * (int64_t)bm_in_hint;
  } else {
    M = input.size(0);
  }
  const int64_t K = pw.K, N = pw.N;
  const auto xdt = to_xsmm_dtype(input.scalar_type());
  const int bk = pw.bk, bn = pw.bn;

  // =========================================================================
  // Fast path for small M (decode): M <= SFC_BM (typically <= 32).
  // Single M-block (Mb=1), no SFC maps, no K-layers, no remainder handling.
  // Naive parallel over Nb blocks — optimal for memory-bound decode GEMMs.
  // Works for both flat and blocked input/output layouts.
  // =========================================================================
  if (M <= SFC_BM) {
    const int64_t Nb = pw.Nb, Kb = pw.Kb;
    const int64_t bm_use = M;
    // lda/ldc depend on whether input/output are blocked.
    const int64_t lda = blocked_input ? (int64_t)bk : K;
    const int64_t ldc = blocked_output ? (int64_t)bn : N;
    const char* A_ptr = (const char*)input.data_ptr();
    const char* B_ptr = (const char*)pw.blocked.data_ptr();
    char* C_ptr = (char*)result.data_ptr();
    const char* bias_ptr = (bias.defined() && bias.numel() > 0)
                              ? (const char*)bias.data_ptr() : nullptr;
    const size_t es = input.element_size();
    const size_t oes = result.element_size();

    // Use per-weight inline cache to avoid KernelCache hash-map lookups.
    const CachedKernels* kern_b0_ptr;
    const CachedKernels* kern_b1_ptr;
    if (pw.fast_cache.M == bm_use &&
        pw.fast_cache.blocked_input == blocked_input &&
        pw.fast_cache.kern_b0 != nullptr) {
      kern_b0_ptr = pw.fast_cache.kern_b0;
      kern_b1_ptr = pw.fast_cache.kern_b1;
    } else {
      KernelConfig cfg{bm_use, (int64_t)bn, (int64_t)bk, lda, ldc,
                       xdt, xdt, xdt, Kb, 0.0f, blocked_input};
      KernelConfig cfg_b1 = cfg; cfg_b1.beta = 1.0f;
      kern_b0_ptr = &KernelCache::instance().get(cfg);
      kern_b1_ptr = &KernelCache::instance().get(cfg_b1);
      pw.fast_cache.M = bm_use;
      pw.fast_cache.blocked_input = blocked_input;
      pw.fast_cache.kern_b0 = kern_b0_ptr;
      pw.fast_cache.kern_b1 = kern_b1_ptr;
    }
    const auto& kern_b0 = *kern_b0_ptr;
    const auto& kern_b1 = *kern_b1_ptr;

    const bool prof_enabled = GemmProfiler::instance().enabled();
    const double t0_prof = prof_enabled ? omp_get_wtime() : 0.0;

    // Cache the brgemm function pointer locally to avoid indirection.
    const auto brgemm_fn = bias_ptr ? kern_b1.brgemm_kernel
                                    : kern_b0.brgemm_kernel;
    const auto tilecfg_fn = kern_b0.tileconfig_kernel;
    const auto tilerel_fn = kern_b0.tilerelease_kernel;

    // Debug: print once on first call.
    {
      static std::once_flag dbg_flag_m1;
      static std::once_flag dbg_flag_other;
      auto& flag = (M == 1) ? dbg_flag_m1 : dbg_flag_other;
      std::call_once(flag, [&]() {
        fprintf(stderr,
            "[SFC-CA DBG] fast-path BRGEMM: M=%lld bm_use=%lld bn=%d bk=%d "
            "lda=%lld ldc=%lld Kb=%lld Nb=%lld blocked_in=%d blocked_out=%d "
            "kern_b0=%p kern_b1=%p tc=%p\n",
            (long long)M, (long long)bm_use, bn, bk,
            (long long)lda, (long long)ldc,
            (long long)Kb, (long long)Nb,
            (int)blocked_input, (int)blocked_output,
            (void*)kern_b0.brgemm_kernel,
            (void*)kern_b1.brgemm_kernel,
            (void*)tilecfg_fn);
      });
    }

#pragma omp parallel
    {
      if (tilecfg_fn) tilecfg_fn(nullptr);

      // Static partitioning (same as tinygemm_m1) avoids omp-for overhead.
      const int nth = omp_get_num_threads();
      const int ith = omp_get_thread_num();
      const int64_t block_n = (Nb + nth - 1) / nth;
      const int64_t nb0 = ith * block_n;
      const int64_t nb1 = std::min(Nb, nb0 + block_n);

      // Loop-invariant BRGEMM params hoisted out.
      libxsmm_gemm_param gp;
      unsigned long long count_ull = (unsigned long long)Kb;
      gp.op.tertiary = &count_ull;
      gp.b.primary = (void*)A_ptr;  // activation (LIBXSMM B operand)

      for (int64_t i_nb = nb0; i_nb < nb1; i_nb++) {
        // Output tile pointer:
        //   flat    : C[0, i_nb*bn] -> offset i_nb*bn
        //   blocked : C[0, i_nb] tile [bm,bn] -> offset i_nb*bm_use*bn
        void* c_block = blocked_output
            ? (void*)(C_ptr + i_nb * bm_use * bn * oes)
            : (void*)(C_ptr + i_nb * bn * oes);

        // Pre-fill output block with bias if present.
        if (bias_ptr) {
          for (int64_t r = 0; r < bm_use; r++) {
            void* c_row = (char*)c_block + r * ldc * oes;
            memcpy(c_row, bias_ptr + i_nb * bn * oes, bn * oes);
          }
        }

        gp.a.primary = (void*)(B_ptr + (i_nb * Kb) * bk * bn * es);
        gp.c.primary = c_block;
        brgemm_fn(&gp);

        // Post-ops inline (output block is hot in cache).
        if (!post_op_ids.empty()) {
          int buf_idx = 0;
          for (int64_t op : post_op_ids) {
            const auto& f = PostOpCache::instance().get(
                bm_use, bn, ldc, bn, xdt, op);
            if (!f.valid()) continue;
            if (f.type == FusedPostOp::BINARY_ADD ||
                f.type == FusedPostOp::BINARY_MUL) {
              const void* buf_block_ptr = nullptr;
              if (buf_idx < (int)post_op_buffers.size()) {
                const at::Tensor& buf = post_op_buffers[buf_idx];
                if (buf.is_contiguous() && buf.numel() >= M * N) {
                  buf_block_ptr = (const char*)buf.data_ptr() +
                                  i_nb * bn * oes;
                }
              }
              apply_fused_postop(f, c_block, bm_use, bn, oes, buf_block_ptr);
              buf_idx++;
            } else {
              apply_fused_postop(f, c_block, bm_use, bn, oes, nullptr);
            }
          }
        }
      }

      if (tilerel_fn) tilerel_fn(nullptr);
    }

    if (prof_enabled) {
      const double elapsed = omp_get_wtime() - t0_prof;
      const int64_t bytes_per_call =
          (int64_t)((double)M * K + (double)N * K + (double)M * N) *
          (int64_t)es;
      GemmProfiler::instance().record(M, N, K, elapsed, 1, 1,
                                      bytes_per_call,
                                      blocked_input, blocked_output);
    }
    return;
  }

  const auto& plan = GemmPlanCache::instance().get(
      M, N, K, bk, bn, xdt, pw.Nb, pw.Kb, blocked_input, bm_in_hint,
      blocked_output);

  const int64_t bm = plan.bm, bm_rem = plan.bm_rem;
  const int64_t Mb = plan.Mb, Mb_full = plan.Mb_full;
  const int64_t Nb = plan.Nb, Kb = plan.Kb;
  const int64_t K_layers = plan.K_layers;
  const int64_t Kb_per_layer = plan.Kb_per_layer;
  const int64_t Kb_last_layer = plan.Kb_last_layer;
  const int64_t brcount = plan.brcount;
  const auto& sfc_map = *plan.sfc_map;
  const auto& kb0 = *plan.kernels_b0;
  const auto& kb1 = *plan.kernels_b1;

  const at::Tensor& wb = pw.blocked;
  const char* A_ptr = (const char*)input.data_ptr();
  const char* B_ptr = (const char*)wb.data_ptr();
  char* C_ptr = (char*)result.data_ptr();
  const char* bias_ptr = (bias.defined() && bias.numel() > 0)
                            ? (const char*)bias.data_ptr() : nullptr;
  const size_t es = input.element_size();
  const size_t oes = result.element_size();

  void* scratch_base = nullptr;
  if (K_layers > 1) {
    size_t bytes = (size_t)(K_layers - 1) * M * N * oes;
    scratch_base = ScratchPool::instance().get(bytes);
  }

  const bool all_rem = (Mb_full == 0 && bm_rem > 0);
  const auto& hoisted = all_rem ? *plan.kernels_b0_rem : kb0;

  const bool prof_enabled = GemmProfiler::instance().enabled();
  const double t0_prof = prof_enabled ? omp_get_wtime() : 0.0;

#pragma omp parallel
  {
    if (hoisted.tileconfig_kernel) hoisted.tileconfig_kernel(nullptr);

    for (int64_t i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
#pragma omp for nowait
      for (int64_t i_sfc = 0; i_sfc < Mb * Nb * K_layers; i_sfc++) {
        const int64_t i_kl = i_sfc / (Mb * Nb);
        const int64_t s_idx = i_sfc % (Mb * Nb);
        const int64_t i_mb = sfc_map.m_indices[s_idx];
        const int64_t i_nb = sfc_map.n_indices[s_idx];
        const bool is_rem = (bm_rem > 0 && i_mb == Mb_full);
        const int64_t bm_use = is_rem ? bm_rem : bm;
        const auto& k_b0 = is_rem ? *plan.kernels_b0_rem : kb0;
        const auto& k_b1 = is_rem ? *plan.kernels_b1_rem : kb1;
        const int64_t Kb_this = (i_kl == K_layers - 1) ? Kb_last_layer : Kb_per_layer;
        int64_t br_use = std::min(brcount, Kb_this - i_k);
        const int64_t row_off = is_rem ? (Mb_full * bm) : (i_mb * bm);

        void* c_block;
        // Per-tile base pointer for output and (when K_layers>1) per-layer
        // scratch. Layouts:
        //   flat    : C[row_off : row_off+bm_use, i_nb*bn : i_nb*bn+bn]
        //             base = (row_off*N + i_nb*bn) * oes
        //   blocked : C[i_mb, i_nb] tile of shape [bm,bn]
        //             base = (i_mb*Nb + i_nb) * bm*bn * oes
        // Layer step in both layouts is M*N*oes (Mb*Nb*bm*bn == M*N).
        const int64_t tile_off = blocked_output
            ? (i_mb * Nb + i_nb) * bm * bn
            : (row_off * N + i_nb * bn);
        const int64_t row_stride_out = blocked_output ? bn : N;
        if (i_kl == 0) {
          c_block = C_ptr + tile_off * oes;
        } else {
          c_block = (char*)scratch_base +
                    ((i_kl - 1) * M * N + tile_off) * oes;
        }

        if (i_k == 0) {
          if (i_kl == 0 && bias_ptr) {
            for (int64_t r = 0; r < bm_use; r++) {
              void* c_row = (char*)c_block + r * row_stride_out * oes;
              memcpy(c_row, bias_ptr + i_nb * bn * oes, bn * oes);
            }
          } else {
            libxsmm_meltw_unary_param zp;
            zp.out.primary = c_block;
            k_b0.zero_kernel(&zp);
          }
        }
        if (br_use <= 0) continue;

        const int64_t kb_off = i_k + i_kl * Kb_per_layer;
        // A pointer to the first BR sub-block:
        //   flat    : A[row_off : row_off+bm_use, kb_off*bk : kb_off*bk+bk]
        //             -> A_ptr + (row_off*K + kb_off*bk) * es
        //   blocked : A[i_mb, kb_off]  ([bm,bk] contiguous tile)
        //             -> A_ptr + (i_mb*Kb + kb_off) * bm*bk * es
        // Blocked path requires bm_rem == 0 (enforced by the planner).
        const void* a_block = blocked_input
            ? (const void*)(A_ptr + (i_mb * Kb + kb_off) * bm * bk * es)
            : (const void*)(A_ptr + (row_off * K + kb_off * bk) * es);
        const void* b_block = B_ptr + (i_nb * Kb + kb_off) * bk * bn * es;

        libxsmm_gemm_param gp;
        unsigned long long count_ull = (unsigned long long)br_use;
        gp.op.tertiary = &count_ull;
        gp.a.primary = (void*)b_block;
        gp.b.primary = (void*)a_block;
        gp.c.primary = c_block;

        if (!all_rem && is_rem && k_b0.tileconfig_kernel)
          k_b0.tileconfig_kernel(nullptr);

        if (i_k == 0 && !bias_ptr) k_b0.brgemm_kernel(&gp);
        else k_b1.brgemm_kernel(&gp);

        if (!all_rem && is_rem && kb0.tileconfig_kernel)
          kb0.tileconfig_kernel(nullptr);

        // ----------------------------------------------------------------
        // Fuse post-ops inline when K_layers==1 and we've just finished the
        // last K-round for this output block (block is hot in L1).
        // ----------------------------------------------------------------
        if (K_layers == 1 && (i_k + brcount >= Kb_per_layer) &&
            !post_op_ids.empty()) {
          void* c_out = C_ptr + (row_off * N + i_nb * bn) * oes;
          int buf_idx = 0;
          for (int64_t op : post_op_ids) {
            const auto& f = PostOpCache::instance().get(
                bm_use, bn, N, bn, xdt, op);
            if (!f.valid()) continue;
            if (f.type == FusedPostOp::BINARY_ADD ||
                f.type == FusedPostOp::BINARY_MUL) {
              const void* buf_block = nullptr;
              if (buf_idx < (int)post_op_buffers.size()) {
                const at::Tensor& buf = post_op_buffers[buf_idx];
                if (buf.is_contiguous() && buf.numel() >= M * N) {
                  buf_block = (const char*)buf.data_ptr() +
                              (row_off * N + i_nb * bn) * oes;
                }
              }
              apply_fused_postop(f, c_out, bm_use, bn, oes, buf_block);
              buf_idx++;
            } else {
              apply_fused_postop(f, c_out, bm_use, bn, oes, nullptr);
            }
          }
        }
      }
    }
    if (hoisted.tilerelease_kernel) hoisted.tilerelease_kernel(nullptr);
  }

  if (K_layers > 1) {
    auto add_kernel = plan.add_kernel;
    auto add_kernel_rem = plan.add_kernel_rem;
    auto reduce_kernel = plan.reduce_kernel;
    auto add_row_kernel = plan.add_row_kernel;

#pragma omp parallel for schedule(static) collapse(2)
    for (int64_t i_mb = 0; i_mb < Mb; i_mb++) {
      for (int64_t i_nb = 0; i_nb < Nb; i_nb++) {
        const bool is_rem = (bm_rem > 0 && i_mb == Mb_full);
        const int64_t bm_use = is_rem ? bm_rem : bm;
        const int64_t row_off = is_rem ? (Mb_full * bm) : (i_mb * bm);
        // Tile base for both C and (per-layer) scratch. Same formula as in the
        // BRGEMM loop above.
        const int64_t tile_off = blocked_output
            ? (i_mb * Nb + i_nb) * bm * bn
            : (row_off * N + i_nb * bn);
        const int64_t row_stride_out = blocked_output ? bn : N;
        void* c_out = C_ptr + tile_off * oes;
        if (K_layers == 2) {
          void* c_sc = (char*)scratch_base + tile_off * oes;
          libxsmm_meltw_binary_param bp;
          bp.in0.primary = c_sc;
          bp.in1.primary = c_out;
          bp.out.primary = c_out;
          auto fn = is_rem ? add_kernel_rem : add_kernel;
          fn(&bp);
        } else {
          // K_layers > 2: REDUCE_X_OP_ADD across (K_layers-1) copies -> temp,
          // then row-wise add temp to C. Layer step is M*N for both layouts.
          char red_buf[bn * oes];
          for (int64_t r = 0; r < bm_use; r++) {
            void* s_row = (char*)scratch_base +
                          (tile_off + r * row_stride_out) * oes;
            libxsmm_meltw_unary_param rp;
            rp.in.primary = s_row;
            rp.out.primary = red_buf;
            reduce_kernel(&rp);
            void* c_row = (char*)c_out + r * row_stride_out * oes;
            libxsmm_meltw_binary_param bp;
            bp.in0.primary = red_buf;
            bp.in1.primary = c_row;
            bp.out.primary = c_row;
            add_row_kernel(&bp);
          }
        }

        // Post-op chain after K-layer reduction (block is hot).
        if (!post_op_ids.empty()) {
          int buf_idx = 0;
          for (int64_t op : post_op_ids) {
            const auto& f = PostOpCache::instance().get(
                bm_use, bn, N, bn, xdt, op);
            if (!f.valid()) continue;
            if (f.type == FusedPostOp::BINARY_ADD ||
                f.type == FusedPostOp::BINARY_MUL) {
              const void* buf_block = nullptr;
              if (buf_idx < (int)post_op_buffers.size()) {
                const at::Tensor& buf = post_op_buffers[buf_idx];
                if (buf.is_contiguous() && buf.numel() >= M * N) {
                  buf_block = (const char*)buf.data_ptr() +
                              (row_off * N + i_nb * bn) * oes;
                }
              }
              apply_fused_postop(f, c_out, bm_use, bn, oes, buf_block);
              buf_idx++;
            } else {
              apply_fused_postop(f, c_out, bm_use, bn, oes, nullptr);
            }
          }
        }
      }
    }
  }

  if (prof_enabled) {
    const double elapsed = omp_get_wtime() - t0_prof;
    // bytes_per_call: read A[M,K] + read B[N,K] + write C[M,N], at element_size
    const int64_t bytes_per_call =
        (int64_t)((double)M * K + (double)N * K + (double)M * N) *
        (int64_t)es;
    GemmProfiler::instance().record(M, N, K, elapsed, K_layers, plan.kbf,
                                    bytes_per_call,
                                    blocked_input, blocked_output);
  }
}

}  // namespace sfc_ca
}  // namespace sgl_kernel
