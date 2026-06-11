#!/usr/bin/env bash
# Self-contained: launch the SFC-CA int8 MoE server, wait, run 2 greedy
# coherence prompts, then shut it down. Runs entirely inside ONE srun task
# on the GNR node so the client reaches the server on 127.0.0.1.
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

python -m sglang.launch_server \
    --model FabioTrindade/Qwen3-235B-A22B-W8A8 \
    --trust-remote-code --quantization w8a8_int8 \
    --disable-overlap-schedule --device cpu \
    --host 127.0.0.1 --port 8000 --tp 6 \
    --cpu-gemm-backend sfc_ca \
    --max-total-tokens 524288 \
    --enable-torch-compile --torch-compile-max-bs 1 \
    > sfc_moe_server.log 2>&1 &
SRV=$!

echo "[client] waiting for server port 8000..."
for i in $(seq 1 120); do
  if curl -s --noproxy '*' http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[client] server is up"; break
  fi
  sleep 5
done

echo "===== PROMPT 1: capital of France ====="
curl -s --noproxy '*' http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16}}'
echo
echo "===== PROMPT 2: first five primes ====="
curl -s --noproxy '*' http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"List the first five prime numbers:","sampling_params":{"temperature":0,"max_new_tokens":32}}'
echo
echo "[client] done, shutting down server"
kill $SRV 2>/dev/null
wait $SRV 2>/dev/null
