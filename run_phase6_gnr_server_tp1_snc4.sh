#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# GNR server: TP=1 on a single socket with SNC4 (4 NUMA nodes, 128 cores total)
#
# Memory policy: numactl -i 0,1,2,3 interleaves allocations round-robin across
# all 4 SNC NUMA domains so model weights are spread evenly, avoiding hot-spots.
#
# CPU affinity: numactl -C 0-127 restricts the process to all 128 physical cores.
#
# OMP binding: SGLANG_CPU_OMP_THREADS_BIND="0-127" tells SGLang's runtime to pin
# the OpenMP thread pool to cores 0-127. For TP=1 this is a single segment.
# OMP_NUM_THREADS=128 sets the pool size.
#
# Interplay:
#   numactl -C : OS-level cpuset mask (what cores the process CAN run on)
#   numactl -i : OS-level memory interleave (where pages are allocated)
#   SGLANG_CPU_OMP_THREADS_BIND : application-level OMP pinning within the cpuset
#   OMP_NUM_THREADS : number of OpenMP threads spawned
#   KMP_AFFINITY : Intel OpenMP fine-grain placement within the pinned set
#
# All three must be consistent: numactl -C >= SGLANG_CPU_OMP_THREADS_BIND range.
# ─────────────────────────────────────────────────────────────────────────────
set -e
MODE="${1:-flat}"
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

# Libraries
export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=${LD_PRELOAD}:/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2

# ── Thread binding ──────────────────────────────────────────────────────────
# Single TP rank uses all 128 cores. The pipe "|" separator would split across
# TP ranks; with TP=1 a single range is correct.
export SGLANG_CPU_OMP_THREADS_BIND="0-127"
export OMP_NUM_THREADS=128
# compact,1,0 = pack threads onto consecutive logical cores, granularity=fine
# ensures each OMP thread is pinned to exactly one core.
export KMP_AFFINITY=granularity=fine,compact,1,0

# ── Engine flags ────────────────────────────────────────────────────────────
export SGLANG_USE_CPU_ENGINE=1
export no_proxy="localhost,127.0.0.1,0.0.0.0"
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1

# ── Profiling (optional, remove for production) ─────────────────────────────
export SGLANG_SFC_ROOFLINE=0
export SGLANG_SFC_CA_GEMM_PROFILE=1
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST=1
export SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST_RESET=1

EXTRA=""
if [[ "$MODE" == "blocked" ]]; then
  EXTRA="--sfc-ca-blocked-activations"
fi

# numactl -C 0-127 : pin process to cores 0-127 (matches OMP binding above)
# numactl -i 0,1,2,3 : interleave memory across all 4 SNC NUMA nodes
exec numactl -C 0-127 -i 0,1,2,3 python -m sglang.launch_server \
    --model meta-llama/Llama-3.1-8B \
    --trust-remote-code \
    --disable-overlap-schedule \
    --device cpu \
    --host 0.0.0.0 \
    --port 30007 \
    --disable-radix-cache \
    --tp 1 \
    --cpu-gemm-backend sfc_ca \
    --enable-torch-compile \
    --torch-compile-max-bs 16 \
    $EXTRA
