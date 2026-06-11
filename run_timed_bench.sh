#!/bin/bash
set -e

cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=/path/to/sglang_sfc_ca/sglang/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
export SGLANG_CPU_OMP_THREADS_BIND="0-41|42-83|85-126"
export SGLANG_USE_CPU_ENGINE=1
export OMP_NUM_THREADS=42
export KMP_AFFINITY=granularity=fine,compact,1,0
export no_proxy="localhost,127.0.0.1,0.0.0.0"

BACKEND=${1:-amx}
echo "=== BACKEND: $BACKEND ==="

if [ "$BACKEND" = "amx" ]; then
    export SGLANG_AMX_LINEAR_TIMING=1
    export SGLANG_LINEAR_TIMING_PER_REQUEST=1
    LOGFILE=/path/to/sglang_sfc_ca/amx_timed_final.log
else
    export SGLANG_SFC_CA_LINEAR_TIMING=1
    export SGLANG_AMX_LINEAR_TIMING=1
    export SGLANG_LINEAR_TIMING_PER_REQUEST=1
    export SGLANG_SFC_BN=${SGLANG_SFC_BN:-32}
    export SGLANG_SFC_SMALLM_AMX=${SGLANG_SFC_SMALLM_AMX:-0}
    LOGFILE=/path/to/sglang_sfc_ca/sfc_timed_final.log
fi

# Start server in background
python -m sglang.launch_server \
    --model meta-llama/Llama-3.1-8B \
    --trust-remote-code \
    --disable-overlap-schedule \
    --device cpu \
    --host 0.0.0.0 \
    --port 30007 \
    --disable-radix-cache \
    --tp 3 \
    --cpu-gemm-backend "$BACKEND" \
    --enable-torch-compile \
    --torch-compile-max-bs 1 \
    > "$LOGFILE" 2>&1 &

SERVER_PID=$!
echo "Server PID: $SERVER_PID, log: $LOGFILE"

# Wait for server to be ready
echo "Waiting for server..."
for i in $(seq 1 180); do
    if grep -q "The server is fired up" "$LOGFILE" 2>/dev/null; then
        echo "Server ready after ${i}x5s"
        break
    fi
    if grep -qE "(Traceback|Error.*fatal)" "$LOGFILE" 2>/dev/null; then
        echo "SERVER ERROR:"
        tail -30 "$LOGFILE"
        kill $SERVER_PID 2>/dev/null
        exit 1
    fi
    sleep 5
done

if ! grep -q "The server is fired up" "$LOGFILE" 2>/dev/null; then
    echo "TIMEOUT waiting for server"
    tail -30 "$LOGFILE"
    kill $SERVER_PID 2>/dev/null
    exit 1
fi

sleep 5

# Run warmup (compile)
echo "=== Warmup run ==="
python3 -m sglang.bench_serving --backend sglang --dataset-name random \
    --random-input-len 1024 --random-output-len 256 --num-prompts 1 \
    --random-range-ratio 1 --max-concurrency 1 --port 30007 2>&1 | grep -E "(TPOT|throughput)" || true

sleep 2

# Run 5 actual bench iterations
echo "=== Benchmark runs ==="
for i in 1 2 3 4 5; do
    echo "--- Run $i ---"
    python3 -m sglang.bench_serving --backend sglang --dataset-name random \
        --random-input-len 1024 --random-output-len 256 --num-prompts 1 \
        --random-range-ratio 1 --max-concurrency 1 --port 30007 2>&1 | grep -E "(Median TPOT|Mean TPOT)" || true
    sleep 1
done

# Collect timing data from log
echo ""
echo "=== LINEAR_TIMING from server log ==="
grep "LINEAR_TIMING" "$LOGFILE" | tail -20

# Kill server
echo ""
echo "=== Killing server ==="
kill $SERVER_PID 2>/dev/null
wait $SERVER_PID 2>/dev/null || true
sleep 3
echo "Done with $BACKEND"
