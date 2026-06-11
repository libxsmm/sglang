#!/bin/bash
# =============================================================================
# A-TEST: SFC-CA INT8 GEMM backend for MoE (and all linears).
#   Routes Qwen3-235B expert MLPs through sfc_ca_int8_fused_experts:
#     - prefill  (M>4)  -> SFC-CA BRGEMM traversal (parallel_2d-like, SFC tiling)
#     - decode   (M<=4) -> custom INT8 small-M VNNI GEMV (adjusted bm)
#   Bells & whistles: bm=bn=32, bk=64, cached JIT kernels, hoisted
#   tilecfg/tilerelease, fused activation quant + MbKbmbbk blocking,
#   klayers/kbf, bf16 partial reduce.
#
# Run on the allocated GNR node, e.g.:
#   srun --jobid=<JOBID> --overlap bash bench_moe_sfc.sh
# =============================================================================
hostname
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

# ---- Shared base env (MUST be identical to the AMX baseline script) ---------
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
export SGLANG_USE_CPU_ENGINE=1
export SGLANG_CPU_OMP_THREADS_BIND="0-39|43-82|86-125|128-167|171-210|214-253"
export OMP_NUM_THREADS=40
export KMP_AFFINITY=granularity=fine,compact,1,0
export KMP_BLOCKTIME=50
export OMP_WAIT_POLICY=ACTIVE

# ---- SFC-CA-SPECIFIC env (NOT set in the AMX baseline script) ---------------
# Tiling: bm=bn=32, bk=64 (small-M/decode path auto-uses GEMV with adjusted bm).
export SGLANG_SFC_BM_I8=32
export SGLANG_SFC_BN_I8=32
export SGLANG_SFC_BK_I8=64
# Bells & whistles.
export SGLANG_SFC_KLAYERS=1
export SGLANG_SFC_KBF=1
export SGLANG_SFC_ROOFLINE=0
export SGLANG_SFC_FORCE_BRGEMM=1
export SGLANG_SFC_CA_INT8_BLOCKED_QUANT=1
export SGLANG_SFC_I8_BF16_REDUCE=1
export SGLANG_SFC_VERBOSE=0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1

export TGT_DIR=Qwen3_SGLANG_GNR_TP6_INT8_SFC_CA_AB
mkdir -p $TGT_DIR

# Kill any stale server from a previous run so the 235B weights don't get
# loaded twice (that doubles RSS and triggers the OS OOM killer -> SIGKILL -9).
pkill -f "sglang.launch_server" 2>/dev/null; sleep 10

# Override with: BS_LIST="1 4" bash bench_moe_sfc.sh   (default: full sweep)
BS_LIST="${BS_LIST:-1 2 4 8 16}"
for b in $BS_LIST; do
    for dataset in dsr1_mlperf_dataset; do
        echo "-------------------------------------"
        echo "[SFC-CA] Starting server + benchmark | batch size: $b | dataset $dataset"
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
            --cpu-gemm-backend sfc_ca                                  \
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
        echo "[SFC-CA] Completed batch size: $b | dataset $dataset"
    done
done
