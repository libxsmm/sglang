#!/bin/bash
# =============================================================================
# INT8 fused-MoE variant sweep — NO server, NO model weights.
#
# Benchmarks five MoE GEMM variants of torch.ops.sgl_kernel.fused_experts_cpu
# at Qwen3-235B-A22B TP=6 geometry (H=4096, I=256, E=128, topk=8), each in its
# OWN process (the C++ kernel caches the variant env once via `static const int`,
# so a single process cannot switch variants):
#
#   default     SGLANG_SFC_CA_MOE=0                            oneDNN/AMX BRGEMM
#   sfc_s1off   MOE=1                       SFC_STAGE1=0       libxsmm + Gilbert SFC traversal
#   sfc_s1on    MOE=1                       SFC_STAGE1=1       libxsmm + Gilbert SFC + stage-1 pre-gather
#   xsmm_s1off  MOE=1  SFC_TRAVERSAL=0      SFC_STAGE1=0       libxsmm + ROW-MAJOR 2D (= default loops)
#   xsmm_s1on   MOE=1  SFC_TRAVERSAL=0      SFC_STAGE1=1       libxsmm + ROW-MAJOR 2D + stage-1 pre-gather
#
# (env keys are SGLANG_SFC_CA_MOE / _SFC_TRAVERSAL / _SFC_STAGE1.)
#
# The xsmm_* variants use the SAME row-major loop_2d order, per-mb gather and
# epilogue as `default`; the ONLY difference is the inner GEMM kernel (libxsmm
# moe_int8_brgemm vs oneDNN cpublas::brgemm). So:
#     xsmm_s1off vs default  ->  isolates the pure libxsmm-vs-oneDNN kernel
#     sfc_s1off  vs xsmm_s1off -> isolates the Gilbert SFC stage-2 traversal
#     xsmm_s1on  vs xsmm_s1off -> isolates the stage-1 pre-gather (row-major)
#     sfc_s1on   vs xsmm_s1on   -> isolates Gilbert traversal on top of pre-gather
#
# The `default` run is executed FIRST and dumps a per-M reference output; every
# other variant loads it and reports cosine similarity (numeric parity gate). A
# final aggregation prints us / TFLOP-s / speedup / cosine tables across all five.
#
# Run on the allocated GNR node:
#   srun --jobid=<JOBID> --overlap bash bench_moe_int8_variants.sh
# Override the M sweep:
#   MLIST="64,128,256,512" srun --jobid=<JOBID> --overlap bash bench_moe_int8_variants.sh
# =============================================================================
set -euo pipefail
hostname
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

# ---- Shared base env (identical across all three variants) ------------------
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD:-}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
# 42 threads per SNC (GNR). Hard-set so a stray inherited OMP_NUM_THREADS does
# not silently change the core count; edit here to bench a different SNC width.
export OMP_NUM_THREADS=42
export KMP_AFFINITY=${KMP_AFFINITY:-granularity=fine,compact,1,0}
export KMP_BLOCKTIME=${KMP_BLOCKTIME:-50}
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-ACTIVE}
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1

# M sweep + output dir (overridable)
MLIST="${MLIST:-1,8,16,64,128,256,512,1024,2048,2831,4096}"
OUT="${OUT:-moe_int8_variants_out}"
mkdir -p "$OUT"
REF="$OUT/ref.pt"
PY="python bench_moe_int8_variants.py --mlist $MLIST"

echo "######################################################################"
echo "# OMP_NUM_THREADS=$OMP_NUM_THREADS  MLIST=$MLIST  OUT=$OUT"
echo "######################################################################"

# ---- 1) default (oneDNN/AMX) — also dumps the reference outputs -------------
echo; echo ">>> [1/5] default (oneDNN/AMX)"
env SGLANG_SFC_CA_MOE=0 \
    $PY --label default --save-ref "$REF" --json "$OUT/default.json"

# ---- 2) SFC-CA Gilbert traversal, stage-1 OFF -------------------------------
echo; echo ">>> [2/5] sfc_s1off (libxsmm + Gilbert SFC, stage1=0)"
env SGLANG_SFC_CA_MOE=1 SGLANG_SFC_CA_MOE_SFC_STAGE1=0 \
    $PY --label sfc_s1off --ref "$REF" --json "$OUT/sfc_s1off.json"

# ---- 3) SFC-CA Gilbert traversal, stage-1 ON --------------------------------
echo; echo ">>> [3/5] sfc_s1on (libxsmm + Gilbert SFC, stage1=1)"
env SGLANG_SFC_CA_MOE=1 SGLANG_SFC_CA_MOE_SFC_STAGE1=1 \
    $PY --label sfc_s1on --ref "$REF" --json "$OUT/sfc_s1on.json"

# ---- 4) libxsmm BRGEMM only — row-major 2D traversal (NO SFC), stage-1 OFF --
#   Isolates the libxsmm-vs-oneDNN BRGEMM kernel: identical loop order, gather
#   and epilogue to `default`, the ONLY difference is the inner GEMM kernel.
#   SGLANG_SFC_CA_MOE_SFC_TRAVERSAL=0 keeps the row-major loop_2d order (same as
#   default) while still routing every tile through libxsmm moe_int8_brgemm.
echo; echo ">>> [4/5] xsmm_s1off (libxsmm BRGEMM + row-major 2D, stage1=0)"
env SGLANG_SFC_CA_MOE=1 SGLANG_SFC_CA_MOE_SFC_TRAVERSAL=0 SGLANG_SFC_CA_MOE_SFC_STAGE1=0 \
    $PY --label xsmm_s1off --ref "$REF" --json "$OUT/xsmm_s1off.json"

# ---- 5) libxsmm BRGEMM only — row-major 2D traversal (NO SFC), stage-1 ON ---
echo; echo ">>> [5/5] xsmm_s1on (libxsmm BRGEMM + row-major 2D, stage1=1)"
env SGLANG_SFC_CA_MOE=1 SGLANG_SFC_CA_MOE_SFC_TRAVERSAL=0 SGLANG_SFC_CA_MOE_SFC_STAGE1=1 \
    $PY --label xsmm_s1on --ref "$REF" --json "$OUT/xsmm_s1on.json"

# ---- aggregate --------------------------------------------------------------
echo; echo ">>> aggregation"
python bench_moe_int8_variants.py --compare \
    "$OUT/default.json" "$OUT/sfc_s1off.json" "$OUT/sfc_s1on.json" \
    "$OUT/xsmm_s1off.json" "$OUT/xsmm_s1on.json"

echo; echo "Done. Per-variant json + ref in: $OUT/"
