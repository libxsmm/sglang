#!/usr/bin/env bash
# Phase 6 server launcher. Usage: run_phase6_server.sh [flat|blocked]
set -e
MODE="${1:-flat}"
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
export SGLANG_CPU_OMP_THREADS_BIND="0-41|42-83|85-126"
export SGLANG_USE_CPU_ENGINE=1
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SGLANG_SFC_ROOFLINE=0
export SGLANG_SFC_CA_GEMM_PROFILE=0
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST=0
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST_RESET=0
export OMP_NUM_THREADS=42
export KMP_AFFINITY=granularity=fine,compact,1,0

#RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w8a8
#RedHatAI/Meta-Llama-3.1-8B-quantized.w8a8

python -m sglang.launch_server \
    --model RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w8a8  \
    --trust-remote-code \
    --disable-overlap-schedule \
    --device cpu \
    --host 0.0.0.0 \
    --port 30007 \
    --disable-radix-cache \
    --quantization w8a8_int8 \
    --tp 3 \
    --enable-torch-compile \
    --torch-compile-max-bs 1
