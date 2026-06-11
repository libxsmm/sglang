#!/bin/bash
hostname

cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate
export no_proxy="localhost,127.0.0.1,0.0.0.0"

export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
export SGLANG_USE_CPU_ENGINE=1

export SGLANG_CPU_OMP_THREADS_BIND="0-39|43-82|86-125|128-167|171-210|214-253"
export OMP_NUM_THREADS=40
export KMP_AFFINITY=granularity=fine,compact,1,0
export KMP_BLOCKTIME=50
export OMP_WAIT_POLICY=ACTIVE

export SGLANG_SFC_KLAYERS=1
export SGLANG_SFC_KBF=1
export SGLANG_SFC_VERBOSE=0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SGLANG_SFC_CA_INT8_BLOCKED_QUANT=1
export SGLANG_SFC_I8_BF16_REDUCE=1
export SGLANG_SFC_ROOFLINE=0
export SGLANG_SFC_FORCE_BRGEMM=1
export SGLANG_SFC_BK_I8=64
export SGLANG_SFC_BN_I8=32

# ALLREDUCE mode: pass "gloo" as $1 to force gloo fallback, otherwise shm.
MODE=${1:-shm}
if [ "$MODE" = "gloo" ]; then
    export SGLANG_DISABLE_SHM_ALLREDUCE=1
fi

# 3rd arg: "nocg" disables cuda/cpu graph capture (capture phase desyncs shm).
CG=${3:-cg}
EXTRA=""
if [ "$CG" = "nocg" ]; then
    EXTRA="--disable-cuda-graph"
fi

# 4th arg: CPU GEMM backend. "auto" = default (oneDNN/AMX), "sfc_ca" = libxsmm.
BACKEND=${4:-auto}
EXTRA="${EXTRA} --cpu-gemm-backend ${BACKEND}"

export TGT_DIR=Qwen3_SGLANG_GNR_TP6_INT8
mkdir -p $TGT_DIR

OUTLEN=${2:-64}
LOG=${TGT_DIR}/short_${MODE}_${CG}_${BACKEND}_out${OUTLEN}.log
CLOG=${TGT_DIR}/short_${MODE}_${CG}_${BACKEND}_out${OUTLEN}_client.log
echo "=== MODE=$MODE CG=$CG BACKEND=$BACKEND OUTLEN=$OUTLEN log=$LOG ==="

pkill -f "sglang.launch_server"; sleep 3

python -m sglang.launch_server              \
    --model FabioTrindade/Qwen3-235B-A22B-W8A8                          \
    --trust-remote-code                                        \
    --quantization w8a8_int8                                   \
    --disable-overlap-schedule                                 \
    --device cpu                                               \
    --host 127.0.0.1                                           \
    --port 8000                                                \
    --tp 6                                                     \
    --max-total-tokens 524288                                  \
    --enable-torch-compile                                     \
    --torch-compile-max-bs ${MAXBS:-1}  ${EXTRA} &> ${LOG} &

echo "Waiting for server to start..."
for i in $(seq 1 900); do
    nc -z 127.0.0.1 8000 && break
    sleep 1
done
nc -z 127.0.0.1 8000 || { echo "SERVER FAILED TO START"; tail -40 ${LOG}; exit 1; }
echo "Server is ready."

python /scratch/savancha/bench_serving.py \
    --backend sglang \
    --model FabioTrindade/Qwen3-235B-A22B-W8A8 \
    --host 127.0.0.1 --port 8000 \
    --num-prompts 2 --max-concurrency 1 --output-details \
    --sharegpt-output-len ${OUTLEN} --sharegpt-context-len 23140 \
    --request-rate 100 \
    --dataset-name custom_hf --dataset-path /scratch/savancha/huggingface/hub/dsr1_mlperf_dataset &> ${CLOG}

echo "=== CLIENT RESULT ($MODE) ==="
grep -iE "throughput|latency|ttft|tok/s|token|duration|completed" ${CLOG} | head -40
pkill -f "sglang.launch_server"
sleep 5
echo "DONE $MODE"
