#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# GNR server: TP=4 on a single socket with SNC4 (4 NUMA nodes, 128 cores total)
#
# Each TP rank is pinned to one SNC NUMA domain (32 cores each) for maximum
# memory locality. Weights for each shard live in the local NUMA node's memory.
#
# SGLANG_CPU_OMP_THREADS_BIND segments must match --tp count. The "|" delimiter
# separates per-rank core sets. SGLang assigns segment[i] to TP rank i.
#
# No numactl needed here because each rank handles its own affinity.
# Memory allocation is node-local by default (first-touch policy) since each
# rank's OMP threads run on a single NUMA node.
#
# NOTE: Adjust core ranges below to match your actual NUMA topology.
#       Run `lscpu | grep NUMA` or `numactl -H` to verify.
#       With SNC4 on GNR it's typically:
#         node0: 0-31, node1: 32-63, node2: 64-95, node3: 96-127
# ─────────────────────────────────────────────────────────────────────────────
set -e
MODE="${1:-flat}"
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

# Libraries
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2

# ── Thread binding: 4 TP ranks, 32 cores each ──────────────────────────────
export SGLANG_CPU_OMP_THREADS_BIND="0-31|32-63|64-95|96-127"
export OMP_NUM_THREADS=32
export KMP_AFFINITY=granularity=fine,compact,1,0

# ── Engine flags ────────────────────────────────────────────────────────────
export SGLANG_USE_CPU_ENGINE=1
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1

# ── Profiling (optional) ────────────────────────────────────────────────────
export SGLANG_SFC_ROOFLINE=0
export SGLANG_SFC_CA_GEMM_PROFILE=1
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST=1
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST_RESET=1

EXTRA=""
if [[ "$MODE" == "blocked" ]]; then
  EXTRA="--sfc-ca-blocked-activations"
fi

# No numactl wrapper needed — each TP rank binds to its own NUMA domain via
# SGLANG_CPU_OMP_THREADS_BIND, and memory is first-touch local.
exec python -m sglang.launch_server \
    --model meta-llama/Llama-3.1-8B \
    --trust-remote-code \
    --disable-overlap-schedule \
    --device cpu \
    --host 0.0.0.0 \
    --port 30007 \
    --disable-radix-cache \
    --tp 4 \
    --cpu-gemm-backend sfc_ca \
    --enable-torch-compile \
    --torch-compile-max-bs 16 \
    $EXTRA
