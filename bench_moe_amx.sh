#!/bin/bash
# =============================================================================
# B-TEST (BASELINE): default AMX INT8 GEMM backend for MoE.
#   Qwen3-235B expert MLPs run through the stock AMX fused_experts_cpu path
#   (no --cpu-gemm-backend sfc_ca, no SGLANG_SFC_* env vars), so this is a
#   clean baseline for comparison against bench_moe_sfc.sh.
#
# IMPORTANT: This script intentionally exports NONE of the SGLANG_SFC_* env
#   vars so the AMX path's behaviour is not perturbed. The shared base /
#   threading env is identical to bench_moe_sfc.sh for a fair comparison.
#
# Run on the allocated GNR node, e.g.:
#   srun --jobid=<JOBID> --overlap bash bench_moe_amx.sh
# =============================================================================
hostname
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

# ---- Shared base env (MUST be identical to the SFC-CA script) ---------------
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
export SGLANG_USE_CPU_ENGINE=1
export SGLANG_CPU_OMP_THREADS_BIND="0-39|43-82|86-125|128-167|171-210|214-253"
export OMP_NUM_THREADS=40
export KMP_AFFINITY=granularity=fine,compact,1,0
export KMP_BLOCKTIME=50
export OMP_WAIT_POLICY=ACTIVE
# LIBXSMM AMX GEMM streaming (libxsmm-level tuning; used by the AMX path too,
# kept identical to the SFC-CA script for a fair comparison).
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1

# ---- NO SGLANG_SFC_* vars and NO --cpu-gemm-backend flag below --------------

export TGT_DIR=Qwen3_SGLANG_GNR_TP6_INT8_AMX_AB
mkdir -p $TGT_DIR

# Kill any stale server from a previous run so the 235B weights don't get
# loaded twice (that doubles RSS and triggers the OS OOM killer -> SIGKILL -9).
pkill -f "sglang.launch_server" 2>/dev/null; sleep 10

# Override with: BS_LIST="1 4" bash bench_moe_amx.sh   (default: full sweep)
BS_LIST="${BS_LIST:-1 2 4 8 16}"
for b in $BS_LIST; do
    for dataset in dsr1_mlperf_dataset; do
        echo "-------------------------------------"
        echo "[AMX] Starting server + benchmark | batch size: $b | dataset $dataset"
        echo "-------------------------------------"
        num_prompts=2

        python -m sglang.launch_server              \
            --model FabioTrindade/Qwen3-235B-A22B-W8A8                 \
            --trust-remote-code                                        \
            --quantization w8a8_int8                                   \
            --disable-overlap-schedule                                 \
            --device cpu                                               \
            --host 127.0.0.1                                           \
            --port 8000                                                \
            --tp 6                                                     \
            --max-total-tokens 524288                                  \
            --enable-torch-compile                                     \
            --cuda-graph-max-bs $b                                     \
            --torch-compile-max-bs $b  &> ${TGT_DIR}/sglang_server_bs${b}_$dataset.log &

        echo "Waiting for server to start..."
        while ! nc -z 127.0.0.1 8000; do sleep 1; done
        echo "Server is ready."

        python /scratch/savancha/bench_serving.py \
            --backend sglang \
            --model FabioTrindade/Qwen3-235B-A22B-W8A8  \
            --host 127.0.0.1 --port 8000 \
            --num-prompts $num_prompts --max-concurrency $b --output-details \
            --sharegpt-output-len 20000 --sharegpt-context-len 23140 \
            --request-rate 100 \
            --dataset-name custom_hf --dataset-path /scratch/savancha/huggingface/hub/$dataset &> ${TGT_DIR}/sglang_client_bs${b}_$dataset.log

        pkill -f "sglang.launch_server"
        sleep 10
        echo "[AMX] Completed batch size: $b | dataset $dataset"
    done
done
