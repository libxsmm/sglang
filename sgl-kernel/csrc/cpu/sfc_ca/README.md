# SFC-CA GEMM backend (x86_64, LIBXSMM)

A self-contained CPU GEMM backend for SGLang on Intel Xeon (AMX-BF16),
based on the Space-Filling-Curve / Cache-Aware GEMM design from
ZenTorch. The intent here is **not** to depend on ZenTorch at runtime —
the only external dependency is [LIBXSMM](https://github.com/libxsmm/libxsmm).

## What's in this directory

| File | Purpose |
|---|---|
| `libxsmm_gemm_dispatch.hpp` | Core dispatch: prepacked weights, scratch reuse, kNN/roofline kbf+K_layers prediction, AMX tile-config caching, TPP post-op fusion. |
| `sfc_ca.cpp` | Torch op wrappers (`sgl_kernel.sfc_ca_*`). |
| `sfc_models/` | `kNN` and `roofline` predictors (kbf and K_layers per `(N,M,K)` GEMM). |

## Exposed torch ops

```
torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(weight)        # prepack at load-time
torch.ops.sgl_kernel.sfc_ca_linear(x, w_packed, bias)            # GEMM only
torch.ops.sgl_kernel.sfc_ca_linear_silu(x, w_packed, bias)       # GEMM + SiLU
torch.ops.sgl_kernel.sfc_ca_fused_linear_sigmoid_mul(x, w_packed, bias, mat2)  # MoE-style
```

## Six design requirements (all satisfied)

1. **Prepacked weights, hoisted to load-time.**
   `process_weights_after_loading` calls `sfc_ca_convert_weight_packed` once.
   The packed `[Nb][Kb][bk/v][bn][v]` VNNI layout is cached and re-bound via
   `as_strided` so the rest of the graph sees the original `[N,K]` shape.
2. **Output allocated per-call.** `sfc_ca_linear_impl` allocates a fresh
   `[M, N]` output tensor each call. (An earlier prototype reused a
   per-`(M, N, dtype)` cache, but that's incompatible with `torch.compile`'s
   captured CPU graphs — the graph would alias the cached buffer across
   iterations and emit garbage tokens.)
3. **K_layers scratch allocated once and reused.** `ScratchPool::get()` uses
   2-MiB-aligned `libxsmm_aligned_malloc` and has a lock-free hot path.
4. **LIBXSMM microkernels JITed once and cached.** `KernelCache` caches
   `brgemm_kernel`, `tileconfig_kernel`, `tilerelease_kernel`, `zero_kernel`
   keyed by full `KernelConfig`.
5. **kNN / roofline models for `kbf` and `K_layers`.** Via
   `predict_config_knn()` (EMR/GNR-specific tables) or
   `predict_config_roofline_simple()`. Env overrides:
   `SGLANG_SFC_KBF`, `SGLANG_SFC_KLAYERS`, `SGLANG_SFC_ROOFLINE`.
6. **All decisions cached per-GEMM.** `GemmPlanCache` keys on `(N,M,K,bm,bn,dtype,lda,ldb)`.

## Post-op fusion (TPP)

Post-ops are TPP unary/binary meltw applied inline on the last K-round
(when `K_layers==1`) or after the K-reduction (when `K_layers>1`). Supported:
`RELU`, `GELU_ERF`, `GELU_TANH`, `SILU`, `SIGMOID`, `TANH`,
`BINARY_MUL`, `BINARY_ADD`.

## Caches keyed off

- `SfcIndexMapCache` — Gilbert space-filling-curve traversal of the
  `(Nb, Mb)` tile grid for cache-friendly iteration.
- `BlockedWeightCache` — `[Nb][Kb][bk/v][bn][v]` packed weight buffers.
- `PostOpCache` — JITed meltw kernels for post-op fusion.
- `KernelCache` — JITed BRGEMM + tileconfig kernels.
- `GemmPlanCache` — `(N,M,K) → (kbf, K_layers, bm, bn, bk)` plans.

## Build

Vendored libxsmm under `third_party/libxsmm/` (`libxsmm.so.1` and headers).
```bash
cd sgl-kernel
LIBXSMM_ROOT=/path/to/third_party/libxsmm \
    pip install -e . --no-build-isolation
```
Without `LIBXSMM_ROOT` the `sfc_ca` translation unit compiles in stub mode
and the torch ops raise a clear error if invoked.

## Runtime selection

CLI: `--cpu-gemm-backend {auto, amx, sfc_ca}` (default `auto`).
The runtime env equivalent is `SGLANG_USE_SFC_CA_GEMM=1`, which the
`ServerArgs._handle_environment_variables` propagates from the CLI flag.

Models pick the SFC-CA path when `module.use_sfc_ca_backend` is True
(set in `_amx_process_weight_after_loading` and `_process_weight_after_loading`
based on the env var). `UnquantizedLinearMethod.apply()` then dispatches to
`torch.ops.sgl_kernel.sfc_ca_linear` instead of `weight_packed_linear`.

