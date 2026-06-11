#!/bin/bash
# =============================================================================
# Phase 3.2 / 3.3 / 3.4 MoE correctness + performance harness.
#
# Exercises the libxsmm INT8 MoE path (fused_experts / shared_expert) with the
# new optimizations and reports achieved TFLOPS for every DENSE (brgemm) GEMM
# (the small-M tinygemm path is intentionally excluded from the profiler).
#
# Usage (run ON the GNR compute node):
#     bash test_moe_sfc_ca_phase3.sh [MODE]
#
# MODE selects which GEMM backend / toggles are active:
#     sfc_full     (default) libxsmm + cached tilecfg (3.2) + SFC (3.3) + 3.4
#     sfc_notc     libxsmm, tilecfg caching OFF  (isolate 3.2)
#     sfc_nosfc    libxsmm, SFC traversal OFF    (isolate 3.3)
#     sfc_stage1   sfc_full + experimental stage-1 SFC via upfront pre-gather
#     sfc_3p1      libxsmm phase-3.1 drop-in (3.2 + 3.3 both OFF)
#     default      stock oneDNN/AMX backend (no --cpu-gemm-backend sfc_ca)
#
# Launch from the login node with (job id from `squeue -u $USER`):
#   setsid bash -c 'srun --jobid=<JOBID> --overlap --cpus-per-task=512 \
#       bash test_moe_sfc_ca_phase3.sh sfc_full \
#       > /tmp/moe_phase3_sfc_full.log 2>&1' </dev/null >/dev/null 2>&1 & disown
# =============================================================================
set -u
MODE="${1:-sfc_full}"
hostname
echo "MODE=${MODE}"

cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate
export no_proxy="localhost,127.0.0.1,0.0.0.0"

# ---- runtime libs / threading (same as the baseline sweep) -----------------
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD:-}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
export SGLANG_USE_CPU_ENGINE=1
export SGLANG_CPU_OMP_THREADS_BIND="0-39|43-82|86-125|128-167|171-210|214-253"
export OMP_NUM_THREADS=40
export KMP_AFFINITY=granularity=fine,compact,1,0
export KMP_BLOCKTIME=50
export OMP_WAIT_POLICY=ACTIVE

# ---- dense sfc_ca backend knobs (unchanged) --------------------------------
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

# ---- MoE path + phase 3.2/3.3/3.4 toggles ----------------------------------
# Always confirm the libxsmm path is taken and always profile the dense GEMMs.
export SGLANG_SFC_CA_MOE_VERBOSE=1
export SGLANG_SFC_CA_MOE_PROFILE=1
# Auto-flush the running TFLOPS table every N dense brgemm calls (the sglang
# scheduler subprocess is killed on teardown, which skips static destructors).
export SGLANG_SFC_CA_MOE_PROFILE_EVERY=200000

GEMM_FLAG="--cpu-gemm-backend sfc_ca"
case "${MODE}" in
  sfc_full)  export SGLANG_SFC_CA_MOE=1; export SGLANG_SFC_CA_MOE_TILECFG=1; export SGLANG_SFC_CA_MOE_SFC=1 ;;
  sfc_notc)  export SGLANG_SFC_CA_MOE=1; export SGLANG_SFC_CA_MOE_TILECFG=0; export SGLANG_SFC_CA_MOE_SFC=1 ;;
  sfc_nosfc) export SGLANG_SFC_CA_MOE=1; export SGLANG_SFC_CA_MOE_TILECFG=1; export SGLANG_SFC_CA_MOE_SFC=0 ;;
  sfc_stage1) export SGLANG_SFC_CA_MOE=1; export SGLANG_SFC_CA_MOE_TILECFG=1; export SGLANG_SFC_CA_MOE_SFC=1; export SGLANG_SFC_CA_MOE_SFC_STAGE1=1 ;;
  sfc_3p1)   export SGLANG_SFC_CA_MOE=1; export SGLANG_SFC_CA_MOE_TILECFG=0; export SGLANG_SFC_CA_MOE_SFC=0 ;;
  default)   export SGLANG_SFC_CA_MOE=0; GEMM_FLAG=""; export SGLANG_SFC_CA_MOE_PROFILE=0; export SGLANG_SFC_CA_MOE_VERBOSE=0 ;;
  *) echo "unknown MODE '${MODE}'"; exit 2 ;;
esac

echo "GEMM_FLAG='${GEMM_FLAG}' SFC_CA_MOE=${SGLANG_SFC_CA_MOE:-0}" \
     "TILECFG=${SGLANG_SFC_CA_MOE_TILECFG:-n/a} SFC=${SGLANG_SFC_CA_MOE_SFC:-n/a}" \
     "SFC_STAGE1=${SGLANG_SFC_CA_MOE_SFC_STAGE1:-0}"

TGT_DIR=Qwen3_MOE_PHASE3_${MODE}
mkdir -p "${TGT_DIR}"
SERVER_LOG=${TGT_DIR}/server.log
MAXBS=16
dataset=dsr1_mlperf_dataset

# ---- launch one server -----------------------------------------------------
echo "------------------------------------- launching server (${MODE})"
python -m sglang.launch_server                  \
    --model FabioTrindade/Qwen3-235B-A22B-W8A8  \
    --trust-remote-code                         \
    --quantization w8a8_int8                    \
    --disable-overlap-schedule                  \
    --device cpu                                \
    --host 127.0.0.1 --port 8000                \
    --tp 6                                       \
    --max-total-tokens 524288                    \
    ${GEMM_FLAG}                                 \
    --enable-torch-compile                       \
    --torch-compile-max-bs ${MAXBS} &> "${SERVER_LOG}" &
SERVER_PID=$!

echo "waiting for server..."
for i in $(seq 1 600); do
    nc -z 127.0.0.1 8000 && break
    if ! kill -0 ${SERVER_PID} 2>/dev/null; then
        echo "SERVER DIED EARLY; tail of log:"; tail -40 "${SERVER_LOG}"; exit 1
    fi
    sleep 2
done
echo "server ready."

# ---- correctness: ONE long-prompt /generate (prefill exercises brgemm) -----
echo "------------------------------------- correctness"
LONG_PROMPT=$(python - <<'PY'
base = ("In the field of large language model inference on CPUs, mixture-of-experts "
        "routing assigns each token to a small set of expert feed-forward networks. ")
print((base * 60) + "Summarize the paragraph above in three clear sentences.")
PY
)
curl -s -X POST http://127.0.0.1:8000/generate \
    -H "Content-Type: application/json" \
    -d "$(python - "$LONG_PROMPT" <<'PY'
import json,sys
print(json.dumps({"text": sys.argv[1],
                  "sampling_params": {"temperature": 0, "max_new_tokens": 128}}))
PY
)" > "${TGT_DIR}/correctness_raw.json"
python - "${TGT_DIR}/correctness_raw.json" <<'PY'
import json,sys,pathlib
d=json.loads(pathlib.Path(sys.argv[1]).read_text())
print("=== GENERATED TEXT ===")
print(d.get("text",""))
print("=== completion_tokens:", d.get("meta_info",{}).get("completion_tokens"))
PY

# ---- confirm libxsmm path banner -------------------------------------------
if [ "${MODE}" != "default" ]; then
    echo "------------------------------------- libxsmm path confirmation"
    grep -n "libxsmm INT8 BRGEMM path ACTIVE" "${SERVER_LOG}" \
        && echo "LIBXSMM PATH CONFIRMED" || echo "WARNING: libxsmm banner not seen yet"
fi

# ---- performance: short prefill-heavy sweep --------------------------------
for b in 1 4 16; do
    num_prompts=$(( b * 2 )); [ $num_prompts -lt 4 ] && num_prompts=4
    echo "------------------------------------- bench concurrency=${b}"
    python /scratch/savancha/bench_serving.py \
        --backend sglang \
        --model FabioTrindade/Qwen3-235B-A22B-W8A8 \
        --host 127.0.0.1 --port 8000 \
        --num-prompts ${num_prompts} --max-concurrency ${b} --output-details \
        --sharegpt-output-len 20000 --sharegpt-context-len 23140 \
        --request-rate 100 \
        --dataset-name custom_hf --dataset-path /scratch/savancha/huggingface/hub/${dataset} \
        &> "${TGT_DIR}/client_bs${b}.log"
    echo "  done bs=${b}"
done

# ---- TFLOPS profile (printed to the server log by the profiler) ------------
if [ "${MODE}" != "default" ]; then
    echo "------------------------------------- dense GEMM TFLOPS profile"
    # SIGTERM lets the scheduler flush; the auto-flush-every also already wrote tables.
    kill -TERM ${SERVER_PID} 2>/dev/null
    sleep 8
    echo "=== last TFLOPS table in ${SERVER_LOG} ==="
    awk '/SFC-CA MoE PROFILE/{flag=1} flag' "${SERVER_LOG}" | tail -40
fi

pkill -f "sglang.launch_server" 2>/dev/null
sleep 5
echo "DONE mode=${MODE}. Artifacts in ${TGT_DIR}/ (server.log has the profile)."
