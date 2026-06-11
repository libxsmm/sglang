"""SFC-CA blocked-activation helpers.

When `SGLANG_SFC_CA_BLOCKED_ACT=1`, model code can fuse the producer of a
linear input (RMSNorm, SiLU+Mul) with the linear itself by writing the
activation in [Mb,Kb,bm,bk] tile layout and feeding that 4D tensor straight
into `UnquantizedLinearMethod.apply`, which dispatches to
`sfc_ca_linear_blocked(..., blocked_input=True, blocked_output=False)`.

Helpers here are no-op aware: each `maybe_*` function returns the blocked
output when the chain is eligible (flag on, the consumer linear uses sfc_ca,
and `M % bm == 0`); otherwise it returns `None` so the caller falls back to
the existing flat path.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.srt.layers.amx_utils import (
    sfc_ca_blocked_act_size,
    use_sfc_ca_blocked_acts,
)
from sglang.srt.utils.common import use_sfc_ca_backend


def enabled() -> bool:
    return use_sfc_ca_blocked_acts()


def tile_size() -> int:
    return sfc_ca_blocked_act_size()


import os as _os

_SFC_BK = int(_os.environ.get("SGLANG_SFC_BK", "32"))


def _eligible(consumer_linear: torch.nn.Module, M: int, K: int) -> Optional[int]:
    """Return tile size `bm` if (flag, backend, divisibility) all pass.

    The GEMM kernel hard-codes `bk == 32`, so `K` must be divisible by 32 and
    we only adjust `bm`: largest `bm <= target` such that `bm` divides `M`.
    Returns None if no valid `bm >= 1` works.
    """
    if not enabled():
        return None
    if not use_sfc_ca_backend(consumer_linear):
        return None
    # INT8 linears do not support blocked I/O between layers.
    if hasattr(consumer_linear, "weight_scale"):
        return None
    if K % _SFC_BK != 0:
        return None
    target = min(tile_size(), M)
    bm = target
    while bm > 1 and (M % bm) != 0:
        bm -= 1
    if bm <= 1:
        # bm=1 means [Mb,Kb,1,bk] is memory-identical to flat [M,K];
        # blocking adds kernel dispatch overhead with zero layout benefit.
        return None
    return bm


def _is_gemma(rmsnorm) -> bool:
    """Detect a GemmaRMSNorm-style layer (applies `(weight + 1)`)."""
    return getattr(rmsnorm, "_sfc_norm_kind", None) == "gemma" or (
        "Gemma" in type(rmsnorm).__name__
    )


def maybe_rmsnorm_blocked(
    rmsnorm,
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    consumer_linear: torch.nn.Module,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Run RMSNorm with blocked output if eligible.

    Four input layouts handled:
      * `x` is 2D flat and `residual is None`  -> rmsnorm_blocked_cpu
      * `x` is 2D flat and `residual` is 2D    -> fused_add_rmsnorm_blocked_cpu
      * `x` is 4D blocked and `residual is None` -> rmsnorm_blocked_io_cpu
      * `x` is 4D blocked and `residual` is 2D -> fused_add_rmsnorm_blocked_io_cpu

    Dispatches to the `gemma_*` variants when `rmsnorm` is a GemmaRMSNorm
    (applies `(weight + 1)` instead of `weight`).

    The 4D paths fire when the upstream linear wrote `blocked_output=True`
    (e.g. `o_proj`, `down_proj`). Returns (blocked_out_4d, residual_after) on
    success, or None to signal fallback to the flat path.
    """
    weight = rmsnorm.weight.data
    eps = rmsnorm.variance_epsilon
    gemma = _is_gemma(rmsnorm)

    # ---- blocked input (4D tile from a blocked-output GEMM) ----
    if x.dim() == 4:
        if not enabled() or not use_sfc_ca_backend(consumer_linear):
            return None
        if residual is None:
            op = (torch.ops.sgl_kernel.gemma_rmsnorm_blocked_io_cpu
                  if gemma else torch.ops.sgl_kernel.rmsnorm_blocked_io_cpu)
            out = op(x, weight, eps)
            return out, None
        if residual.dim() != 2:
            return None
        op = (torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_blocked_io_cpu
              if gemma else torch.ops.sgl_kernel.fused_add_rmsnorm_blocked_io_cpu)
        out = op(x, residual, weight, eps)
        return out, residual

    # ---- flat input ----
    if x.dim() != 2:
        return None
    M, K = x.shape
    bm = _eligible(consumer_linear, M, K)
    if bm is None:
        return None
    bk = _SFC_BK
    if residual is None:
        op = (torch.ops.sgl_kernel.gemma_rmsnorm_blocked_cpu
              if gemma else torch.ops.sgl_kernel.rmsnorm_blocked_cpu)
        out = op(x, weight, eps, bm, bk)
        return out, None
    op = (torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_blocked_cpu
          if gemma else torch.ops.sgl_kernel.fused_add_rmsnorm_blocked_cpu)
    out = op(x, residual, weight, eps, bm, bk)
    return out, residual


def maybe_silu_and_mul_blocked(
    gate_up: torch.Tensor, consumer_linear: torch.nn.Module
) -> Optional[torch.Tensor]:
    """Run SiLU+Mul with blocked output if eligible.

    Handles both flat (2D) and blocked (4D, from a blocked-output gate_up
    GEMM) input. For 4D input, dispatches to silu_and_mul_blocked_io_cpu.
    """
    if gate_up.dim() == 4:
        if not enabled() or not use_sfc_ca_backend(consumer_linear):
            return None
        return torch.ops.sgl_kernel.silu_and_mul_blocked_io_cpu(gate_up)
    if gate_up.dim() != 2:
        return None
    M = gate_up.size(0)
    K = gate_up.size(-1) // 2  # post-silu_and_mul width
    bm = _eligible(consumer_linear, M, K)
    if bm is None:
        return None
    bk = _SFC_BK
    return torch.ops.sgl_kernel.silu_and_mul_blocked_cpu(gate_up, bm, bk)
