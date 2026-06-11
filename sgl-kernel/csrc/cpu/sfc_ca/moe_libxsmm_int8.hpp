/******************************************************************************
 * SGLang SFC-CA: LIBXSMM INT8 BRGEMM drop-in for the CPU fused-MoE kernels.
 *
 * Phase 3.1 of the MoE SFC-CA integration. The default CPU MoE INT8 path
 * (moe_int8.cpp) issues per-tile `at::native::cpublas::brgemm` (oneDNN/AMX)
 * GEMMs of shape [m_size, n_size, K] with:
 *     A = activation  uint8 [m_size, K]  row-major, lda = K
 *     B = weight      int8  [K, n_size]  VNNI-4 packed ([K/4][n_size][4])
 *     C = accumulator int32 [m_size, n_size], ldc = BLOCK_N
 * producing a u8 x s8 -> i32 result that the existing `silu_and_mul` /
 * `scale_C` helpers then dequantize (compensation + per-token/per-channel
 * scales). The default VNNI-4 weight layout is *bit-for-bit* compatible with
 * LIBXSMM's VNNI-A operand (leading dim = n_size, vnni factor 4), so no
 * re-packing is required for this phase.
 *
 * This header provides `moe_int8_brgemm()`: a libxsmm BRGEMM with cached
 * JITed kernel pointers (keyed on m/n/k/ldb/ldc), self-managed AMX tile
 * config (so it is a true drop-in inside the existing nested OMP region,
 * exactly like oneDNN's brgemm), single batch-reduce block (bk = K).
 *
 * Carries optimization themes (i) libxsmm BRGEMM + cached JIT pointers and
 * (vi) small-M handled by the existing tinygemm path (caller-side gate).
 * K-blocking / SFC traversal / scratch reuse (themes ii, iii) are layered on
 * in later phases.
 ******************************************************************************/

#pragma once

#ifdef SGL_KERNEL_HAS_SFC_CA

#include <libxsmm.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sgl_kernel {
namespace sfc_ca {
namespace moe {

// ---------------------------------------------------------------------------
// Env helper.
// ---------------------------------------------------------------------------
inline int moe_env_int(const char* name, int def) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : def;
}

// ---------------------------------------------------------------------------
// Runtime gate. Enabled when the SFC-CA GEMM backend is active
// (--cpu-gemm-backend sfc_ca -> SGLANG_USE_SFC_CA_GEMM=1), unless explicitly
// overridden by SGLANG_SFC_CA_MOE (0 disables, 1 forces on).
// ---------------------------------------------------------------------------
inline bool use_libxsmm_moe() {
  static const int v = [] {
    const char* moe = std::getenv("SGLANG_SFC_CA_MOE");
    if (moe) return std::atoi(moe);
    const char* g = std::getenv("SGLANG_USE_SFC_CA_GEMM");
    return g ? std::atoi(g) : 0;
  }();
  return v != 0;
}

// ---------------------------------------------------------------------------
// Feature toggles (each evaluated once). All default ON when the libxsmm MoE
// path is active, so a single `--cpu-gemm-backend sfc_ca` enables the full
// phase-3.2/3.3/3.4 stack. Override individually for A/B testing:
//   SGLANG_SFC_CA_MOE_TILECFG  (3.2) 1=cached AMX tile-config, 0=self-managed
//   SGLANG_SFC_CA_MOE_SFC      (3.3) 1=Gilbert SFC tile traversal (stage 2)
//   SGLANG_SFC_CA_MOE_SFC_STAGE1     1=also SFC fused_experts stage 1 by
//                                    fusing the routed-row gather into stage-0
//                                    quantization (quantize once, scatter to
//                                    topk sorted slots). Default 0, experimental.
//   SGLANG_SFC_CA_MOE_PROFILE        1=per-shape TFLOPS profiler for the
//                                    dense (brgemm) GEMMs (tinygemm excluded)
//   SGLANG_SFC_CA_MOE_PROFILE_EVERY  N>0 auto-prints the running profile
//                                    every N brgemm calls (default 0 = only
//                                    at process exit)
// ---------------------------------------------------------------------------
inline bool moe_cached_tilecfg() {
  static const int v = moe_env_int("SGLANG_SFC_CA_MOE_TILECFG", 1);
  return v != 0;
}
inline bool moe_use_sfc() {
  static const int v = moe_env_int("SGLANG_SFC_CA_MOE_SFC", 1);
  return v != 0;
}
inline bool moe_use_sfc_stage1() {
  static const int v = moe_env_int("SGLANG_SFC_CA_MOE_SFC_STAGE1", 0);
  return v != 0;
}
// Whether the gather-free GEMM loops traverse their (mb, nb) tile sub-grid in
// Gilbert space-filling-curve order (default) or in plain row-major order (the
// same visit order the default oneDNN/AMX path uses). This is ONLY the inner
// tile visit order — the outer parallel_2d work split across threads, the
// libxsmm BRGEMM kernels, and the stage-1 pre-gather hoist are all unaffected.
// Set SGLANG_SFC_CA_MOE_SFC_TRAVERSAL=0 to A/B whether the SFC traversal (and
// its index-map lookup) is the bottleneck while keeping everything else on the
// SFC-CA path.
inline bool moe_use_sfc_traversal() {
  static const int v = moe_env_int("SGLANG_SFC_CA_MOE_SFC_TRAVERSAL", 1);
  return v != 0;
}

// Verbose confirmation gate. When SGLANG_SFC_CA_MOE_VERBOSE=1, the first time a
// libxsmm MoE BRGEMM is actually executed we print a one-line banner to stderr
// (so it lands in the server log) and we keep an invocation counter that can be
// dumped. This is the definitive proof that the libxsmm path (not oneDNN, not
// the small-M tinygemm fallback) is being taken.
inline bool moe_verbose() {
  static const int v = [] {
    const char* e = std::getenv("SGLANG_SFC_CA_MOE_VERBOSE");
    return e ? std::atoi(e) : 0;
  }();
  return v != 0;
}

inline std::atomic<uint64_t>& moe_brgemm_invocation_counter() {
  static std::atomic<uint64_t> c{0};
  return c;
}

// ===========================================================================
// Phase 3.3 — Gilbert space-filling-curve traversal of a 2D tile grid.
//
// Self-contained copy of the dense backend's SFC index map (kept here to
// avoid pulling the whole dense dispatch header into the MoE translation
// unit). Given a thread-local sub-grid of [Mb x Nb] tiles, the SFC order
// produces a near-square traversal so that BOTH the activation tile (reused
// across the n-dimension) and the weight tile neighbourhood stay hot in L2,
// instead of the default [nb-cacheblock, mb, nb] order which only reuses A.
// ===========================================================================
namespace sfc_detail {
static inline int sgn(int x) { return (x > 0) - (x < 0); }

static int gilbert_d2xy_r(int dst_idx, int cur_idx, int* xres, int* yres,
                          int ax, int ay, int bx, int by) {
  int w = std::abs(ax + ay), h = std::abs(bx + by);
  int dax = sgn(ax), day = sgn(ay), dbx = sgn(bx), dby = sgn(by);
  int di = dst_idx - cur_idx;
  if (h == 1) { *xres += dax * di; *yres += day * di; return 0; }
  if (w == 1) { *xres += dbx * di; *yres += dby * di; return 0; }

  int ax2 = ax >> 1, ay2 = ay >> 1, bx2 = bx >> 1, by2 = by >> 1;
  int w2 = std::abs(ax2 + ay2), h2 = std::abs(bx2 + by2);

  if (2 * w > 3 * h) {
    if ((ax2 & 1) && (w2 > 2)) { ax2 += dax; ay2 += day; }
    int nxt = cur_idx + std::abs((ax2 + ay2) * (bx + by));
    if (dst_idx < nxt)
      return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, ax2, ay2, bx, by);
    *xres += ax2; *yres += ay2;
    return gilbert_d2xy_r(dst_idx, nxt, xres, yres, ax - ax2, ay - ay2, bx, by);
  } else {
    if ((bx2 & 1) && (h2 > 2)) { bx2 += dbx; by2 += dby; }
    int nxt1 = cur_idx + std::abs((bx2 + by2) * (ax2 + ay2));
    int nxt2 = nxt1 + std::abs((ax + ay) * ((bx - bx2) + (by - by2)));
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
}  // namespace sfc_detail

struct SfcIndexMap {
  std::vector<uint32_t> m_indices;  // in [0, Mb)
  std::vector<uint32_t> n_indices;  // in [0, Nb)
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
    int64_t n = int64_t(Mb) * Nb;
    m.m_indices.resize(n);
    m.n_indices.resize(n);
    for (int64_t i = 0; i < n; i++) {
      int col_idx = 0, row_idx = 0;
      sfc_detail::gilbert_d2xy(&col_idx, &row_idx, (int)i, (int)Mb, (int)Nb);
      m.m_indices[i] = (uint32_t)col_idx;
      m.n_indices[i] = (uint32_t)row_idx;
    }
    auto [ins, _] = cache_.emplace(key, std::move(m));
    return ins->second;
  }

 private:
  std::unordered_map<uint64_t, SfcIndexMap> cache_;
  std::shared_mutex mu_;
};

// Iterate a thread's [mb0,mb1) x [nb0,nb1) sub-grid in Gilbert SFC order.
// Calls f(mb, nb) for each tile. Used by the gather-free stage-2 (and shared
// expert stage-1) loops where A/B pointers are computed from (mb, nb) and no
// per-mb activation copy is required, so any visit order is correct.
template <typename func_t>
inline void loop_2d_sfc(int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1,
                        const func_t& f) {
  const uint32_t Mb = (uint32_t)std::max<int64_t>(0, mb1 - mb0);
  const uint32_t Nb = (uint32_t)std::max<int64_t>(0, nb1 - nb0);
  if (Mb == 0 || Nb == 0) return;
  const SfcIndexMap& map = SfcIndexMapCache::instance().get(Mb, Nb);
  const int64_t n = int64_t(Mb) * Nb;
  for (int64_t i = 0; i < n; i++) {
    f(mb0 + (int64_t)map.m_indices[i], nb0 + (int64_t)map.n_indices[i]);
  }
}

// ===========================================================================
// Phase 3.6 — region-level wall-clock MoE GEMM TFLOPS profiler.
//
// Times each parallel_2d GEMM region (w13/w2 + shared-expert variants) by a
// true wall-clock measured on the main thread around the (blocking) parallel
// region, and tallies the region's GEMM FLOPs from each tile. The aggregate
// TFLOPS = sum(FLOPs) / sum(region wall-time) is therefore a genuine all-core
// per-TP-rank throughput — no per-core * n_threads approximation. It includes
// the in-region silu/gather/quant overhead (the cost of doing the GEMMs in
// context), and excludes the small-M tinygemm path (not a brgemm tile GEMM).
//
// This is path-agnostic: it works for BOTH the libxsmm/SFC-CA tile GEMM and
// the default oneDNN/AMX baseline, because the FLOPs tally + region timers are
// driven from moe_int8.cpp (moe_tile_brgemm_i8 / the parallel_2d wrappers),
// above the per-backend GEMM dispatch.
//
// Enable with SGLANG_SFC_CA_MOE_PROFILE=1. Because sglang's scheduler
// subprocess is normally SIGKILL'd on teardown (skipping static dtors), set
// SGLANG_SFC_CA_MOE_PROFILE_EVERY=N to auto-print the running table every N
// regions. Only TP rank SGLANG_SFC_CA_MOE_PROFILE_RANK (default 0) prints.
// ===========================================================================
class MoeGemmProfiler {
 public:
  static MoeGemmProfiler& instance() {
    static MoeGemmProfiler p;
    return p;
  }
  bool enabled() const { return enabled_; }

  // Called on the main thread immediately BEFORE a parallel_2d GEMM region.
  // Zeroes the region FLOPs tally and captures the region wall-clock start.
  void region_begin() {
    if (!enabled_) return;
    region_flops_.store(0, std::memory_order_relaxed);
    region_m_.store(0, std::memory_order_relaxed);
    region_n_.store(0, std::memory_order_relaxed);
    region_k_.store(0, std::memory_order_relaxed);
    region_tiles_.store(0, std::memory_order_relaxed);
    region_t0_ = omp_get_wtime();
  }

  // Per-tile GEMM FLOPs tally; called from worker threads during the region
  // (both the libxsmm tile GEMM and the oneDNN baseline route through here).
  // Also captures a representative tile shape for the region: N and K are
  // constant within a region, and we keep the largest M seen (the full
  // BLOCK_M tile, ignoring the partial tail tile) as the representative M.
  void add_flops(int64_t M, int64_t N, int64_t K) {
    if (!enabled_) return;
    region_flops_.fetch_add(
        (uint64_t)(2.0 * (double)M * (double)N * (double)K),
        std::memory_order_relaxed);
    region_tiles_.fetch_add(1, std::memory_order_relaxed);
    region_n_.store((int64_t)N, std::memory_order_relaxed);
    region_k_.store((int64_t)K, std::memory_order_relaxed);
    int64_t prevM = region_m_.load(std::memory_order_relaxed);
    while (M > prevM &&
           !region_m_.compare_exchange_weak(prevM, M, std::memory_order_relaxed)) {
    }
  }

  // Called on the main thread immediately AFTER the region (post tile-release).
  // parallel_2d has joined all workers, so the FLOPs tally is complete and the
  // wall-clock is the true region time across all cores.
  void region_end(int stage) {
    if (!enabled_) return;
    const double wall = omp_get_wtime() - region_t0_;
    const uint64_t ns = (uint64_t)(wall * 1e9);
    const uint64_t f = region_flops_.load(std::memory_order_relaxed);
    // Skip regions with no dense brgemm tile (e.g. decode steps: avg_M<=4 takes
    // the small-M tinygemm path, which adds no FLOPs). Counting their wall-time
    // against zero FLOPs would crater the aggregate. We profile dense (prefill)
    // GEMM efficiency only.
    if (f == 0) return;
    total_ns_.fetch_add(ns, std::memory_order_relaxed);
    total_flops_.fetch_add(f, std::memory_order_relaxed);
    const uint64_t cnt =
        region_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    const ShapeKey key{stage, region_m_.load(std::memory_order_relaxed),
                       region_n_.load(std::memory_order_relaxed),
                       region_k_.load(std::memory_order_relaxed)};
    const uint64_t tiles = region_tiles_.load(std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& s = stats_[key];
      s.regions++;
      s.tiles += tiles;
      s.total_ns += ns;
      s.total_flops += f;
    }
    if (print_every_ > 0 && (cnt % print_every_) == 0) print_stats();
  }

  void print_stats() {
    if (!enabled_) return;
    const uint64_t regions = region_count_.load();
    if (regions == 0) {
      fprintf(stderr, "[SFC-CA MoE PROFILE] no GEMM regions recorded.\n");
      return;
    }
    const uint64_t tns = total_ns_.load();
    const uint64_t tfl = total_flops_.load();
    // True wall-clock aggregate TFLOPS = sum(FLOPs) / sum(region wall-time).
    const double wall_tflops =
        tns > 0 ? (double)tfl / (double)tns * 1e9 / 1e12 : 0.0;
    fprintf(stderr,
            "\n[SFC-CA MoE PROFILE] rank=%d | %lu GEMM regions, "
            "wall-clock %.3fs\n"
            "  aggregate (per TP rank, true wall-clock, all cores): "
            "%.2f TFLOPS\n"
            "  (incl. in-region silu/gather/quant overhead; "
            "tinygemm path excluded)\n",
            tp_rank_, (unsigned long)regions, (double)tns / 1e9, wall_tflops);
    struct Row {
      int stage;
      int64_t M, N, K;
      uint64_t regions, tiles, ns, flops;
    };
    std::vector<Row> rows;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto& kv : stats_) {
        rows.push_back({kv.first.stage, kv.first.M, kv.first.N, kv.first.K,
                        kv.second.regions, kv.second.tiles, kv.second.total_ns,
                        kv.second.total_flops});
      }
    }
    std::sort(rows.begin(), rows.end(),
              [](const Row& a, const Row& b) { return a.ns > b.ns; });
    // Per-shape table. M is the representative (full BLOCK_M) tile; the logical
    // per-expert GEMM is [M_tile x N x K] accumulated over the routed tokens.
    fprintf(stderr,
            "  per-shape (representative tile MxNxK; wall-clock TFLOPS "
            "across all cores):\n"
            "  %-12s %5s %5s %6s | %8s | %10s | %12s | %10s | %9s\n",
            "stage", "M", "N", "K", "regions", "tiles", "wall(ms)", "GFLOPs",
            "TFLOPS");
    fprintf(stderr, "  %s\n", std::string(92, '-').c_str());
    for (const auto& r : rows) {
      const double tflops =
          r.ns > 0 ? (double)r.flops / (double)r.ns * 1e9 / 1e12 : 0.0;
      const char* tag = stage_name(r.stage);
      fprintf(stderr,
              "  %-12s %5ld %5ld %6ld | %8lu | %10lu | %12.2f | %10.2f | "
              "%9.2f\n",
              tag, (long)r.M, (long)r.N, (long)r.K, (unsigned long)r.regions,
              (unsigned long)r.tiles, (double)r.ns / 1e6,
              (double)r.flops / 1e9, tflops);
    }
    fflush(stderr);
  }

  ~MoeGemmProfiler() { print_stats(); }

 private:
  MoeGemmProfiler()
      : print_every_((uint64_t)moe_env_int("SGLANG_SFC_CA_MOE_PROFILE_EVERY",
                                            0)) {
    // One process == one TP rank on the CPU backend. Each rank's profiler is a
    // separate singleton, so without a gate all TP ranks dump interleaved to
    // the shared log. Report only the chosen rank (default 0). tp_rank comes
    // from SGLANG_SFC_CA_TP_RANK (set per worker in model_runner); absent ->
    // assume rank 0 (single-process runs).
    tp_rank_ = moe_env_int("SGLANG_SFC_CA_TP_RANK", 0);
    const int print_rank = moe_env_int("SGLANG_SFC_CA_MOE_PROFILE_RANK", 0);
    const bool on = moe_env_int("SGLANG_SFC_CA_MOE_PROFILE", 0) != 0;
    enabled_ = on && (tp_rank_ == print_rank);
  }

  static const char* stage_name(int s) {
    switch (s) {
      case 1: return "w13_gate_up";
      case 2: return "w2_down";
      case 11: return "shared_w13";
      case 12: return "shared_w2";
      default: return "dense";
    }
  }
  struct ShapeKey {
    int stage;
    int64_t M, N, K;
    bool operator==(const ShapeKey& o) const {
      return stage == o.stage && M == o.M && N == o.N && K == o.K;
    }
  };
  struct ShapeKeyHash {
    size_t operator()(const ShapeKey& k) const noexcept {
      size_t h = std::hash<int>{}(k.stage);
      h ^= std::hash<int64_t>{}(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
      return h;
    }
  };
  struct ShapeStats {
    uint64_t regions = 0, tiles = 0, total_ns = 0, total_flops = 0;
  };
  bool enabled_;
  int tp_rank_ = 0;
  uint64_t print_every_;
  double region_t0_ = 0.0;
  std::atomic<uint64_t> region_flops_{0};
  std::atomic<uint64_t> region_tiles_{0};
  std::atomic<int64_t> region_m_{0};
  std::atomic<int64_t> region_n_{0};
  std::atomic<int64_t> region_k_{0};
  std::atomic<uint64_t> total_flops_{0};
  std::atomic<uint64_t> total_ns_{0};
  std::atomic<uint64_t> region_count_{0};
  std::unordered_map<ShapeKey, ShapeStats, ShapeKeyHash> stats_;
  std::mutex mu_;
};

// ===========================================================================
// Phase 3.2 / 3.4 — cached AMX tile-config + JITed kernel cache.
//
// For each distinct tile shape we JIT and cache:
//   * brgemm_self : self-managed tile-config (SETUP+RESET each call) — the
//                   legacy phase-3.1 drop-in, used when tile-config caching
//                   is disabled.
//   * brgemm_notc : NO_SETUP|NO_RESET — the hot kernel for the cached path.
//   * tileconfig / tilerelease : applied once per (thread, shape) run.
// All decisions are computed once per shape and reused across every expert
// (all experts share the same tile shapes), satisfying the "load-time /
// once" requirement of phase 3.4 without a redundant blocked re-pack (the
// MoE weights are already VNNI-4 packed once at load time).
// ===========================================================================
struct MoeI8Key {
  int64_t m, n, k, ldb, ldc;
  bool operator==(const MoeI8Key& o) const {
    return m == o.m && n == o.n && k == o.k && ldb == o.ldb && ldc == o.ldc;
  }
};
struct MoeI8KeyHash {
  size_t operator()(const MoeI8Key& k) const {
    size_t h = 0;
    auto mix = [&](size_t x) { h ^= x + 0x9e3779b9 + (h << 6) + (h >> 2); };
    mix(std::hash<int64_t>{}(k.m));
    mix(std::hash<int64_t>{}(k.n));
    mix(std::hash<int64_t>{}(k.k));
    mix(std::hash<int64_t>{}(k.ldb));
    mix(std::hash<int64_t>{}(k.ldc));
    return h;
  }
};

struct MoeCachedKernels {
  libxsmm_gemmfunction brgemm_self = nullptr;  // self-managed tilecfg (legacy)
  libxsmm_gemmfunction brgemm_notc = nullptr;  // NO_SETUP|NO_RESET (cached)
  libxsmm_tilecfgfunction tileconfig = nullptr;
  libxsmm_tilecfgfunction tilerelease = nullptr;
  int64_t br_count = 1;  // # of batch-reduce K-blocks passed at call time
};

// libxsmm is column-major; we feed A = weight (VNNI-A), B = activation, so the
// emitted kernel computes C[n,m] = sum_k W[k,n] * A[m,k] with the M<->N swap
// mirroring the dense sfc_ca INT8 path.
inline MoeCachedKernels dispatch_moe_int8_kernels(const MoeI8Key& key) {
  libxsmm_gemm_shape s;
  memset(&s, 0, sizeof(s));

  // Tile the contraction into AMX int8 K-blocks (bk = 64, forced by VNNI-4)
  // and batch-reduce over brcount = K/bk blocks — exactly as the dense INT8
  // path (sfc_ca_int8.hpp). A single 4096-deep block (br_unroll_hint=1) cannot
  // pipeline AMX tile loads and was ~3x slower than oneDNN; the BR-over-K form
  // lets libxsmm overlap tdpbusd with the next tiles' loads. The VNNI-4 packed
  // weight stores consecutive K-blocks contiguously per n-tile (stride bk*n),
  // and the row-major [m, K] activation advances bk per K-block (stride bk),
  // so both batch-reduce strides are exact. Fall back to a single block if K is
  // not a multiple of bk (should not happen for these models).
  const int64_t BK = 64;
  int64_t bk, brcount;
  if (key.k % BK == 0) {
    bk = BK;
    brcount = key.k / BK;
  } else {
    bk = key.k;
    brcount = 1;
  }

  s.m = key.n;       // weight columns (output channels in this tile)
  s.n = key.m;       // activation rows (tokens)
  s.k = bk;          // contraction K-block (batch-reduce over brcount blocks)
  s.lda = key.n;     // weight VNNI leading dim = n_size
  s.ldb = key.ldb;   // activation row stride
  s.ldc = key.ldc;   // int32 output row stride
  s.a_in_type = LIBXSMM_DATATYPE_I8;
  s.b_in_type = LIBXSMM_DATATYPE_I8;
  s.out_type = LIBXSMM_DATATYPE_I32;
  s.comp_type = LIBXSMM_DATATYPE_I32;

  libxsmm_gemm_batch_reduce_config br;
  memset(&br, 0, sizeof(br));
  br.br_type = LIBXSMM_GEMM_BATCH_REDUCE_STRIDE;
  br.br_stride_a_hint = bk * key.n * (libxsmm_blasint)sizeof(int8_t);
  br.br_stride_b_hint = bk * (libxsmm_blasint)sizeof(int8_t);
  br.br_unroll_hint = (int)std::min<int64_t>(brcount, 16);

  const unsigned int base = LIBXSMM_GEMM_FLAG_VNNI_A      // weight VNNI-4
                          | LIBXSMM_GEMM_FLAG_B_UNSIGNED  // tdpbusd: A=s8 B=u8
                          | LIBXSMM_GEMM_FLAG_BETA_0;      // overwrite C

  MoeCachedKernels k;
  k.br_count = brcount;  // passed as the BR count at every call site
  // Self-managed (legacy) — sets up + releases AMX tiles internally.
  k.brgemm_self =
      libxsmm_dispatch_brgemm(s, base, LIBXSMM_GEMM_PREFETCH_NONE, br);
  // Cached path — caller manages tile-config via tileconfig/tilerelease.
  const unsigned int notc = base | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG |
                            LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
  k.brgemm_notc =
      libxsmm_dispatch_brgemm(s, notc, LIBXSMM_GEMM_PREFETCH_NONE, br);

  const unsigned int tc =
      LIBXSMM_GEMM_FLAG_VNNI_A | LIBXSMM_GEMM_FLAG_B_UNSIGNED |
      LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG;
  k.tileconfig = libxsmm_dispatch_tilecfg_gemm(s, tc);
  const unsigned int tr =
      LIBXSMM_GEMM_FLAG_VNNI_A | LIBXSMM_GEMM_FLAG_B_UNSIGNED |
      LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
  k.tilerelease = libxsmm_dispatch_tilecfg_gemm(s, tr);

  TORCH_CHECK(k.brgemm_self != nullptr && k.brgemm_notc != nullptr,
              "moe libxsmm int8 brgemm dispatch returned NULL: m=", key.m,
              " n=", key.n, " k=", key.k, " ldb=", key.ldb, " ldc=", key.ldc);
  return k;
}

class MoeI8KernelCache {
 public:
  static MoeI8KernelCache& instance() {
    static MoeI8KernelCache c;
    return c;
  }
  const MoeCachedKernels& get(const MoeI8Key& k) {
    // Lock-free fast path. Every tile shape is JITed + inserted single-threaded
    // by moe_int8_prewarm() BEFORE any parallel_2d region (mirroring the dense
    // INT8 path, which resolves all kernels before `#pragma omp parallel`).
    // During the parallel region there is therefore NO concurrent writer, so a
    // bare find() on the stable-node unordered_map is safe and needs no mutex —
    // this is the "no per-tile rwlock" the dense blueprint relies on. The
    // writer lock below is only taken on a genuine cold miss (cache priming or
    // an unexpected shape), which never happens inside the hot loop.
    {
      auto it = cache_.find(k);
      if (it != cache_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wl(mu_);
    auto it = cache_.find(k);
    if (it != cache_.end()) return it->second;
    auto [ins, _] = cache_.emplace(k, dispatch_moe_int8_kernels(k));
    return ins->second;
  }

  // Upfront single-threaded warmup of every tile shape a stage will touch.
  // Matches the dense INT8 blueprint (sfc_ca_int8.hpp), which resolves all
  // kernel pointers BEFORE the parallel region so the hot loop never JITs and
  // never contends the mutex. Called once per parallel_2d region from
  // moe_int8.cpp. The MoE tile grid only varies in m_size (n/K/ldb/ldc are
  // fixed per stage), and m_size in [1, BLOCK_M], so this is a tiny bounded set.
  void prewarm_m_range(int64_t n, int64_t k, int64_t ldb, int64_t ldc,
                       int64_t m_lo, int64_t m_hi) {
    for (int64_t m = m_lo; m <= m_hi; ++m) {
      (void)get(MoeI8Key{m, n, k, ldb, ldc});
    }
  }

 private:
  std::unordered_map<MoeI8Key, MoeCachedKernels, MoeI8KeyHash> cache_;
  std::shared_mutex mu_;
};

// ---------------------------------------------------------------------------
// Per-thread lock-free kernel memo + AMX tile-config tracker.
//
// This is the MoE analogue of how the dense INT8 path (sfc_ca_int8.hpp) hoists
// its kernel pointers out of the parallel loop. The global MoeI8KernelCache
// lookup takes a std::shared_mutex; at ~110k tile calls per layer across 42
// threads that atomic reader-count bounces one cache line across every core and
// serializes the GEMMs (this is what made libxsmm ~3x slower than oneDNN).
//
// Here each thread keeps a direct-indexed table by m_size (validated against
// the full key). After the upfront prewarm + first touch, every tile call is a
// pure array index with ZERO locking — kernels are effectively "stored
// upfront" exactly like the dense blueprint. The AMX ldtilecfg is issued only
// when the active tile shape changes (hoisted out of the inner n-loop, since
// all n-tiles of one m-block share m_size), and released once per parallel
// region via moe_int8_region_end().
struct MoeTlsKernels {
  static constexpr int kMaxM = 64;  // covers BLOCK_M (32) with headroom
  MoeI8Key keys[kMaxM + 1];
  const MoeCachedKernels* ks[kMaxM + 1];
  // Currently-ldtilecfg'd shape (one per thread per parallel region).
  MoeI8Key cfg_key{-1, -1, -1, -1, -1};
  const MoeCachedKernels* cfg_kernels = nullptr;
  bool cfg_active = false;

  MoeTlsKernels() {
    for (int i = 0; i <= kMaxM; ++i) {
      keys[i] = MoeI8Key{-1, -1, -1, -1, -1};
      ks[i] = nullptr;
    }
  }

  // Lock-free after first touch of each (m_size, stage) shape. Falls back to
  // the global (mutex) cache only on a memo miss — at most once per distinct
  // shape per thread per stage transition.
  const MoeCachedKernels* lookup(const MoeI8Key& key) {
    if (key.m >= 0 && key.m <= kMaxM) {
      const int i = (int)key.m;
      if (ks[i] && keys[i] == key) return ks[i];  // hot path: no lock
      const MoeCachedKernels* p = &MoeI8KernelCache::instance().get(key);
      keys[i] = key;
      ks[i] = p;
      return p;
    }
    return &MoeI8KernelCache::instance().get(key);  // out-of-range (unexpected)
  }
};
inline MoeTlsKernels& moe_tls_kernels() {
  static thread_local MoeTlsKernels s;
  return s;
}

// Upfront, single-threaded JIT + cache population for every tile shape a stage
// will dispatch. Call ONCE before each parallel_2d region (from moe_int8.cpp).
// This is the MoE analogue of the dense path resolving its kernel pointers
// before `#pragma omp parallel`: it guarantees no kernel is JITed concurrently
// from OMP workers (which serializes under the cache's unique_lock, and on a
// cold process can even crash libxsmm's lazy global init), and it warms the
// global cache so each worker's first memo-fill is a pure read.
inline void moe_int8_prewarm(int64_t n, int64_t k, int64_t ldb, int64_t ldc,
                             int64_t m_lo, int64_t m_hi) {
  MoeI8KernelCache::instance().prewarm_m_range(n, k, ldb, ldc, m_lo, m_hi);
}

// ---------------------------------------------------------------------------
// Drop-in replacement for:
//   at::native::cpublas::brgemm(m_size, n_size, K, lda=ld_act, ldb=n_size,
//                               ldc, /*add_C=*/false, A_u8, B_i8, C_i32)
//
//   A : activation uint8 [m_size, K] row-major, leading dim ld_act
//   B : weight     int8  [K, n_size]  VNNI-4 packed (leading dim n_size)
//   C : accumulator int32 [m_size, n_size], leading dim ldc
// ---------------------------------------------------------------------------
inline void moe_int8_brgemm(int64_t m_size, int64_t n_size, int64_t K,
                            int64_t ld_act, int64_t ldc,
                            const uint8_t* __restrict__ A,
                            const int8_t* __restrict__ B,
                            int32_t* __restrict__ C) {
  if (m_size <= 0 || n_size <= 0) return;  // degenerate tile: nothing to do
  const MoeI8Key key{m_size, n_size, K, ld_act, ldc};
  const bool cached_tc = moe_cached_tilecfg();
  MoeTlsKernels& tls = moe_tls_kernels();

  // Lock-free kernel pointer (mutex touched at most once per shape per thread).
  const MoeCachedKernels* kp = tls.lookup(key);

  // Hoisted AMX tile-config: issue ldtilecfg only when the active tile shape
  // changes. Within an m-block every n-tile shares (m_size, n, K), so this is
  // amortized to ~once per m-block instead of once per tile — the MoE analogue
  // of the dense path's single tilecfg-per-thread + rem-band swap.
  if (cached_tc) {
    if (!tls.cfg_active || !(tls.cfg_key == key)) {
      if (kp->tileconfig) kp->tileconfig(nullptr);  // ldtilecfg for new shape
      tls.cfg_key = key;
      tls.cfg_kernels = kp;
      tls.cfg_active = true;
    }
  }

  libxsmm_gemm_param gp;
  unsigned long long cnt = (unsigned long long)kp->br_count;  // BR K-blocks
  gp.op.tertiary = &cnt;
  gp.a.primary = (void*)B;  // weight (libxsmm A operand, VNNI-A)
  gp.b.primary = (void*)A;  // activation (libxsmm B operand)
  gp.c.primary = (void*)C;

  // FLOPs accounting + region timing live above this dispatch in moe_int8.cpp
  // (path-agnostic), so the tile GEMM itself is just the kernel call.
  (cached_tc ? kp->brgemm_notc : kp->brgemm_self)(&gp);

  if (moe_verbose()) {
    uint64_t n = moe_brgemm_invocation_counter().fetch_add(1) + 1;
    if (n == 1) {
      fprintf(stderr,
              "[SFC-CA MoE] libxsmm INT8 BRGEMM path ACTIVE (first call: "
              "m=%ld n=%ld k=%ld ld_act=%ld ldc=%ld tilecfg=%d sfc=%d)\n",
              (long)m_size, (long)n_size, (long)K, (long)ld_act, (long)ldc,
              (int)cached_tc, (int)moe_use_sfc());
      fflush(stderr);
    }
  }
}

// Release the AMX tile-config configured by this thread during a parallel
// region. Call once at the end of each parallel_2d region (replaces
// at::native::cpublas::brgemm_release() on the libxsmm path).
inline void moe_int8_region_end() {
  if (!moe_cached_tilecfg()) return;  // self-managed kernels released per-call
  MoeTlsKernels& tls = moe_tls_kernels();
  if (tls.cfg_active && tls.cfg_kernels && tls.cfg_kernels->tilerelease) {
    tls.cfg_kernels->tilerelease(nullptr);
  }
  tls.cfg_active = false;
  tls.cfg_kernels = nullptr;
  tls.cfg_key = MoeI8Key{-1, -1, -1, -1, -1};
}

}  // namespace moe
}  // namespace sfc_ca
}  // namespace sgl_kernel

#endif  // SGL_KERNEL_HAS_SFC_CA
