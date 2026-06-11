#!/bin/bash
# Incremental "step by step" perf assessment of the libxsmm int8 GEMM path
# vs the oneDNN reference, for prefill debugging.
#
# Each step layers one more piece of SFC machinery on top of a bare libxsmm
# brgemm. Each step runs in its OWN process because the SFC env knobs are read
# once via `static const env2int(...)` in C++.
#
#   Step 1  bare brgemm   : KLAYERS=1 KBF=1 ROOFLINE=0  (single br-reduce,
#                           no K-layering, no scratch, no predictor)
#   Step 2  + KNN predict : KLAYERS=0 KBF=0 ROOFLINE=0  (predictor picks
#                           K_layers/kbf)
#   Step 3  + roofline    : KLAYERS=0 KBF=0 ROOFLINE=1  (roofline predictor)
#   Step 4  + bf16 reduce : Step-2 predictor + I8_BF16_REDUCE=1
#
set -u
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:$LD_LIBRARY_PATH
export SGLANG_USE_CPU_ENGINE=1
export OMP_NUM_THREADS=40
export SGLANG_SFC_BK_I8=64
export SGLANG_SFC_BN_I8=32

run_step() {
    local label="$1"; shift
    env "$@" BENCH_LABEL="$label" python bench_brgemm_engines.py
    echo
}

run_step "step1_bare_brgemm" \
    SGLANG_SFC_FORCE_BRGEMM=1 SGLANG_SFC_KLAYERS=1 SGLANG_SFC_KBF=1 \
    SGLANG_SFC_ROOFLINE=0 SGLANG_SFC_I8_BF16_REDUCE=0

run_step "step2_knn_predictor" \
    SGLANG_SFC_FORCE_BRGEMM=1 SGLANG_SFC_KLAYERS=0 SGLANG_SFC_KBF=0 \
    SGLANG_SFC_ROOFLINE=0 SGLANG_SFC_I8_BF16_REDUCE=0

run_step "step3_roofline" \
    SGLANG_SFC_FORCE_BRGEMM=1 SGLANG_SFC_KLAYERS=0 SGLANG_SFC_KBF=0 \
    SGLANG_SFC_ROOFLINE=1 SGLANG_SFC_I8_BF16_REDUCE=0

run_step "step4_knn_bf16reduce" \
    SGLANG_SFC_FORCE_BRGEMM=1 SGLANG_SFC_KLAYERS=0 SGLANG_SFC_KBF=0 \
    SGLANG_SFC_ROOFLINE=0 SGLANG_SFC_I8_BF16_REDUCE=1
