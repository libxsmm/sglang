#!/bin/bash
# SFC-CA MoE (libxsmm) batch sweep + libxsmm-path confirmation.
#
# Launches ONE server (torch-compile-max-bs 16, SGLANG_SFC_CA_MOE_VERBOSE=1 so
# the libxsmm BRGEMM path prints a one-time banner to the server log), then:
#   1. correctness curl (coherent English)
#   2. confirm the libxsmm banner appears in the server log
#   3. benchmark concurrency b in {1,2,4,8,16} against the same server
# Must run ON the GNR node via srun (127.0.0.1:8000 is node-local).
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
# Phase 3.1 MoE libxsmm path + one-time confirmation banner
export SGLANG_SFC_CA_MOE=1
export SGLANG_SFC_CA_MOE_VERBOSE=1

export TGT_DIR=Qwen3_SGLANG_GNR_TP6_SFC_INT8_SWEEP
mkdir -p $TGT_DIR

MAXBS=16
dataset=dsr1_mlperf_dataset
SERVER_LOG=${TGT_DIR}/sglang_server_sweep.log

echo "-------------------------------------"
echo "Launching SFC-CA MoE server (max-bs=$MAXBS, MOE_VERBOSE=1)"
echo "-------------------------------------"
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
    --cpu-gemm-backend sfc_ca                                  \
    --enable-torch-compile                                     \
    --torch-compile-max-bs $MAXBS  &> ${SERVER_LOG} &

echo "Waiting for server to start..."
while ! nc -z 127.0.0.1 8000; do
    sleep 1
done
echo "Server is ready."

# ---- correctness check ----
echo "------------------------------------- correctness"
curl -s -X POST http://127.0.0.1:8000/generate \
    -H "Content-Type: application/json" \
    -d '{"text": "Explain in three sentences why the sky appears blue during the day.", "sampling_params": {"temperature": 0, "max_new_tokens": 128}}' \
    > ${TGT_DIR}/correctness_raw.json
python - <<'PY'
import json, pathlib
raw = pathlib.Path("Qwen3_SGLANG_GNR_TP6_SFC_INT8_SWEEP/correctness_raw.json").read_text()
d = json.loads(raw)
txt = d.get("text", "")
pathlib.Path("Qwen3_SGLANG_GNR_TP6_SFC_INT8_SWEEP/correctness_out.txt").write_text(txt)
print("=== GENERATED TEXT ===")
print(txt)
print("=== completion_tokens:", d.get("meta_info", {}).get("completion_tokens"))
PY

# ---- confirm libxsmm path banner ----
echo "------------------------------------- libxsmm path confirmation"
grep -n "libxsmm INT8 BRGEMM path ACTIVE" ${SERVER_LOG} && echo "LIBXSMM PATH CONFIRMED" || echo "WARNING: libxsmm banner not yet seen"

# ---- batch sweep ----
for b in 1 2 4 8 16; do
    num_prompts=$(( b * 2 ))
    if [ $num_prompts -lt 4 ]; then num_prompts=4; fi
    echo "------------------------------------- bench concurrency=$b num_prompts=$num_prompts"
    python /scratch/savancha/bench_serving.py \
        --backend sglang \
        --model FabioTrindade/Qwen3-235B-A22B-W8A8 \
        --host 127.0.0.1 --port 8000 \
        --num-prompts $num_prompts --max-concurrency $b --output-details \
        --sharegpt-output-len 20000 --sharegpt-context-len 23140 \
        --request-rate 100 \
        --dataset-name custom_hf --dataset-path /scratch/savancha/huggingface/hub/$dataset \
        &> ${TGT_DIR}/sglang_client_bs${b}_${dataset}.log
    echo "  done bs=$b"
done

pkill -f "sglang.launch_server"
sleep 10
echo "Sweep complete. libxsmm invocations banner above; results in ${TGT_DIR}/"
