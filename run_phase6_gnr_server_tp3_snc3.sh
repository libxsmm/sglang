#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# GNR server: TP=3 on a single socket with SNC3 (3 NUMA nodes, ~128 cores)
#
# SNC3 splits the socket into 3 domains. Typical topology (verify with
# `numactl -H` on your specific GNR machine):
#   node0: cores 0-41   (42 cores)
#   node1: cores 42-83  (42 cores)
#   node2: cores 84-126 (43 cores)
# Core 127 is sometimes reserved by the OS/firmware — adjust below.
#
# Each TP rank gets one SNC domain. Memory is first-touch local.
# ─────────────────────────────────────────────────────────────────────────────
set -e
MODE="${1:-flat}"
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

# Libraries
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2

# ── Thread binding: 3 TP ranks ─────────────────────────────────────────────
# Adjust ranges to match your SNC3 topology (run: numactl -H)
export SGLANG_CPU_OMP_THREADS_BIND="0-41|42-83|85-126"
export OMP_NUM_THREADS=42
export KMP_AFFINITY=granularity=fine,compact,1,0

# ── Engine flags ────────────────────────────────────────────────────────────
export SGLANG_USE_CPU_ENGINE=1
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1

# ── Profiling (optional) ────────────────────────────────────────────────────
export SGLANG_SFC_ROOFLINE=1
export SGLANG_SFC_KLAYERS=1
export SGLANG_SFC_KBF=1
export SGLANG_SFC_CA_GEMM_PROFILE=1
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST=1
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST_RESET=1

EXTRA=""
if [[ "$MODE" == "blocked" ]]; then
  EXTRA="--sfc-ca-blocked-activations"
fi

exec python -m sglang.launch_server \
    --model meta-llama/Llama-3.1-8B \
    --trust-remote-code \
    --disable-overlap-schedule \
    --device cpu \
    --host 0.0.0.0 \
    --port 30007 \
    --disable-radix-cache \
    --tp 3 \
    --cpu-gemm-backend sfc_ca \
    --enable-torch-compile \
    --torch-compile-max-bs 1 \
    $EXTRA
