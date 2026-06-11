# SFC-CA GEMM Backend Architecture

## Overview

The SFC-CA (Space-Filling Curve, Cache-Aware) GEMM backend is an alternative
CPU linear-algebra execution path for SGLang that replaces PyTorch's default
`F.linear` with a custom tiled BRGEMM implementation built on top of
[libxsmm](https://github.com/libxsmm/libxsmm). It is designed for BFloat16
inference on CPUs with AMX (Advanced Matrix Extensions) and AVX-512 BF16
instructions.

Key design goals:

1. **JIT kernel caching** — BRGEMM micro-kernels are dispatched (JIT-compiled)
   by libxsmm once per unique tile shape and then cached for the lifetime of
   the process.
2. **Space-filling-curve tile ordering** — output tiles are traversed in
   Gilbert/Hilbert SFC order to maximise L2 cache reuse across adjacent tiles.
3. **Blocked activations** — intermediate activations can optionally be kept in
   a tiled `[Mb, Kb, bm, bk]` memory layout between producer and consumer
   kernels, eliminating expensive re-packing between fused operations.
4. **Fused post-ops** — element-wise operations (ReLU, GeLU, SiLU, binary
   add/mul) are applied inline to output tiles while they are still hot in L1.

---

## Component Map

```
python/sglang/srt/
├── layers/
│   ├── quantization/unquant.py        # Dispatch: selects sfc_ca path
│   └── sfc_ca_blocked.py              # Blocked-activation eligibility + helpers
├── model_executor/
│   └── cpu_graph_runner.py            # torch.compile FakeTensor registrations
└── models/
    └── llama.py (+ qwen3_5.py, …)    # Model-level blocked-output annotations

sgl-kernel/csrc/cpu/
├── sfc_ca/
│   ├── sfc_ca.cpp                     # Top-level op implementations
│   └── libxsmm_gemm_dispatch.hpp      # Core engine: caches, planner, executor
├── activation.cpp                     # Blocked SiLU+Mul, RMSNorm kernels
├── gemm.cpp                           # GEMM sweep / validation helpers
└── torch_extension_cpu.cpp            # PyTorch op registration
```

---

## Weight Packing

Weights are converted from the standard `[N, K]` row-major layout to a
**blocked VNNI format** at model-load time via `sfc_ca_convert_weight_packed`:

```
Original:  [N, K]  (row-major, BF16)
Packed:    [Nb, Kb, bk, bn]  (VNNI-interleaved within each bk×bn tile)
           Nb = N / BN,  Kb = K / BK
```

The packed tensor is registered in a global `PrepackedWeight` registry keyed by
`data_ptr()`. The PyTorch parameter retains its original `[N, K]` view (via a
chained `.view()`) so that `torch.compile` freezing does not inject
`aten.as_strided` indirections.

### Configuration

| Env Var | Default | Meaning |
|---------|---------|---------|
| `SGLANG_SFC_BM` | 32 | M-tile height (output rows per tile) |
| `SGLANG_SFC_BN` | 32 | N-tile width (output columns per tile) |
| `SGLANG_SFC_BK` | 32 | K-tile depth (reduction block size) |

For blocked-activation I/O chains to work, **`BN` must equal `BK`** so that a
linear's blocked output tiles `[bm, bn]` match the next linear's expected
blocked input tiles `[bm, bk]`.

---

## Kernel Dispatch and Caching

### KernelCache (BRGEMM micro-kernels)

Each unique combination of `(bm, bn, bk, lda, ldc, dtype, brcount, beta,
blocked_input)` maps to a `CachedKernels` struct containing:

- `brgemm_kernel` — the JIT'd libxsmm BRGEMM function pointer
- `tileconfig_kernel` / `tilerelease_kernel` — AMX tile configuration
- `zero_kernel` — meltw XOR for zero-initialising output tiles

The cache uses a reader-writer lock (`std::shared_mutex`) so that the
overwhelmingly common case (cache hit) takes only a shared read lock.

### Per-Weight Fast Cache

For the small-M decode path (`M ≤ SFC_BM`), each `PrepackedWeight` carries an
**inline fast cache** — a single `(M, blocked_input, kern_b0, kern_b1)` tuple
that avoids even the hash-map lookup on every call. On a cache miss the entry
is populated from `KernelCache` and subsequent calls with the same M hit the
inline pointer directly.

### GemmPlanCache (execution plans)

For larger M (prefill), the engine builds a full execution plan per unique
`(M, N, K, BK, BN, dtype, blocked_input, blocked_output)` key:

- Tile grid dimensions (`Mb × Nb`)
- K-layering depth (multi-pass reduction for cache-capacity optimisation)
- Space-filling curve index map
- Pointers to the relevant `CachedKernels` (full-tile and remainder)
- Reduction/addition kernels for multi-layer accumulation

### PostOpCache (fused element-wise ops)

Fused post-op kernels (ReLU, GeLU, SiLU, sigmoid, tanh, binary add/mul) are
dispatched via libxsmm meltw and cached per `(rows, cols, ld_in, ld_tmp,
dtype, op_id)`.

---

## Execution Paths

### Decode (M ≤ 4, flat input, no post-ops)

When `SGLANG_SFC_FORCE_BRGEMM=0` (default), an ultra-lean AVX-512 BF16 GEMV
path (`sfc_tinygemm_m1`) is taken. This bypasses all plan/cache infrastructure
and manually partitions N-blocks across OMP threads. Each thread processes its
slice with a pure `_mm512_dpbf16_ps` kernel.

When `SGLANG_SFC_FORCE_BRGEMM=1`, decode is routed through the BRGEMM
fast-path (below) for profiling or AMX comparison.

### Small-M BRGEMM fast-path (M ≤ SFC_BM)

Parallel over `Nb` blocks with static thread partitioning (no `omp for`
overhead). Each thread:

1. Configures AMX tiles (once)
2. Iterates over its assigned N-blocks
3. Calls the cached BRGEMM kernel with `brcount = Kb` (full K reduction)
4. Applies fused post-ops inline

### Large-M SFC-ordered BRGEMM (M > SFC_BM, prefill)

The output tile grid `(Mb × Nb)` is traversed in Gilbert/Hilbert SFC order
within an OMP parallel-for. When K exceeds cache capacity, the planner splits
the K dimension into multiple **K-layers** with intermediate scratch buffers
that are reduced after all tiles complete.

Post-ops are applied inline when `K_layers == 1` (single-pass) while the
output tile is still in L1.

---

## Blocked Activations

### Motivation

Between consecutive operations (e.g., RMSNorm → Linear → SiLU+Mul → Linear),
activations are normally stored in flat `[M, K]` layout. Re-packing to the
tiled layout expected by BRGEMM adds overhead. **Blocked activations** keep
data in `[Mb, Kb, bm, bk]` layout throughout the chain.

### Eligibility

The Python helper `sfc_ca_blocked._eligible(consumer_linear, M, K)` checks:

1. `--sfc-ca-blocked-activations` flag is set
2. The consumer linear uses the `sfc_ca` backend
3. `K % BK == 0`
4. A valid `bm` divides `M` (if `bm ≤ 1`, blocking is skipped — it adds
   dispatch overhead with no layout benefit)

### Blocked I/O Chain

```
RMSNorm ──blocked──► gate_up_proj ──blocked──► SiLU+Mul ──blocked──► down_proj ──flat──► ...
         [Mb,Kb,bm,bk]            [Mb,Nb,bm,bn]        [Mb,Kb',bm,bk]         [M,N]
```

Each stage has a dedicated C++ kernel:

| Operation | Flat→Blocked | Blocked→Blocked |
|-----------|--------------|-----------------|
| RMSNorm | `rmsnorm_blocked_cpu` | `rmsnorm_blocked_io_cpu` |
| Fused Add+RMSNorm | `fused_add_rmsnorm_blocked_cpu` | `fused_add_rmsnorm_blocked_io_cpu` |
| SiLU+Mul | `silu_and_mul_blocked_cpu` | `silu_and_mul_blocked_io_cpu` |
| Linear | `sfc_ca_linear_blocked` | `sfc_ca_linear_blocked` |

The `blocked_output` flag on a linear is set via model-level annotations
(`layer.sfc_ca_blocked_out = True`) for layers whose output feeds directly
into an activation function (gate_up, down, o_proj in LLaMA-style models).

### BN ≠ BK Fallback

When `SGLANG_SFC_BN ≠ SGLANG_SFC_BK`, the blocked-output path from linears is
automatically disabled at runtime (the output tile width would not match the
next linear's expected input tile depth). Blocked *input* from RMSNorm/SiLU
(which always uses BK) continues to work.

---

## Integration with torch.compile

The SFC-CA ops are registered as custom PyTorch operators with FakeTensor
(meta) kernels in `cpu_graph_runner.py::register_fake_ops()`. This allows
`torch.compile` to trace through the custom ops without graph breaks.

Key registrations:

- `sgl_kernel::sfc_ca_linear` — flat-in, flat-out
- `sgl_kernel::sfc_ca_linear_blocked` — supports all combinations of
  blocked/flat input/output
- `sgl_kernel::sfc_ca_linear_blocked_input` — blocked-in, flat-out (legacy)
- `sgl_kernel::sfc_ca_block_activation` — explicit re-blocking
- `sgl_kernel::sfc_ca_unblock_activation` — flatten blocked tensor

The fake kernels read `SGLANG_SFC_BM`, `SGLANG_SFC_BN`, `SGLANG_SFC_BK` from
the environment to compute correct output shapes.

---

## Profiling

When `SGLANG_SFC_CA_GEMM_PROFILE=1`, a `GemmProfiler` singleton accumulates
per-shape timing statistics and flushes a table every
`SGLANG_SFC_CA_GEMM_PROFILE_EVERY` GEMM calls. The table reports:

- M, N, K, blocked_input, blocked_output
- Call count, total wall time
- Avg/min/max TFLOPS (compute-bound view)
- GB/s (memory-bound view, for M ≤ SFC_BM only)

Note: the AVX-512 tinygemm_m1 path does not currently instrument the profiler.
To profile M=1 decode, set `SGLANG_SFC_FORCE_BRGEMM=1`.

---

## Environment Variable Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `SGLANG_SFC_BM` | 32 | Output M-tile height |
| `SGLANG_SFC_BN` | 32 | Output N-tile width / weight N-block |
| `SGLANG_SFC_BK` | 32 | Reduction K-block / weight K-block |
| `SGLANG_SFC_ROOFLINE` | 0 | Tile-ordering heuristic: 0=kNN, 1=roofline |
| `SGLANG_SFC_UNROLL_HINT` | 16 | BRGEMM unroll hint passed to libxsmm |
| `SGLANG_SFC_FORCE_BRGEMM` | 0 | Force BRGEMM for M≤4 decode (disable tinygemm_m1) |
| `SGLANG_SFC_CA_GEMM_PROFILE` | 0 | Enable per-shape GEMM profiler |
| `SGLANG_SFC_CA_GEMM_PROFILE_EVERY` | 5000 | Profiler flush interval (calls) |
| `LIBXSMM_X86_AMX_GEMM_STREAMING_A` | — | libxsmm hint: stream A operand |
| `LIBXSMM_X86_AMX_GEMM_STREAMING_B` | — | libxsmm hint: stream B operand |
