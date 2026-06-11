"""Direct A/B comparison: AMX vs SFC-CA (BN=32 and BN=64) in same process.
Uses tightly interleaved measurement to eliminate cache/ordering bias.
"""
import os
os.environ["OMP_NUM_THREADS"] = "42"
os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
# BN will be set before import for SFC-CA packing

import sys
bn = int(sys.argv[1]) if len(sys.argv) > 1 else 32
os.environ["SGLANG_SFC_BN"] = str(bn)

import torch
import sgl_kernel
import time

torch.set_num_threads(42)

# Llama-3.1-8B TP=3 shapes
SHAPES = [
    (4096, 2304, "qkv"),
    (1536, 4096, "o_proj"),
    (4096, 9600, "gate_up"),
    (4800, 4096, "down_proj"),
]

print(f"=== Direct A/B: AMX (BN=32) vs SFC-CA (BN={bn}) ===")
print(f"Shapes: {[(K,N,name) for K,N,name in SHAPES]}")

# Create weights
x = torch.randn(1, 4096, dtype=torch.bfloat16)

amx_weights = []
sfc_weights = []
for K, N, name in SHAPES:
    w = torch.randn(N, K, dtype=torch.bfloat16)
    amx_w = torch.ops.sgl_kernel.convert_weight_packed(w)
    amx_weights.append(amx_w)
    sfc_w = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w)
    sfc_weights.append(sfc_w)

amx_fn = torch.ops.sgl_kernel.weight_packed_linear
sfc_fn = torch.ops.sgl_kernel.sfc_ca_linear

# Warmup both
for _ in range(100):
    for w in amx_weights:
        amx_fn(x, w, None, True)
    for w in sfc_weights:
        sfc_fn(x, w, None)

# Tightly interleaved measurement
N_ITER = 500
amx_times = []
sfc_times = []

for i in range(N_ITER):
    # Alternate which goes first to eliminate ordering bias
    if i % 2 == 0:
        t0 = time.perf_counter_ns()
        for w in amx_weights:
            amx_fn(x, w, None, True)
        t1 = time.perf_counter_ns()
        amx_times.append((t1 - t0) / 1e6)
        
        t0 = time.perf_counter_ns()
        for w in sfc_weights:
            sfc_fn(x, w, None)
        t1 = time.perf_counter_ns()
        sfc_times.append((t1 - t0) / 1e6)
    else:
        t0 = time.perf_counter_ns()
        for w in sfc_weights:
            sfc_fn(x, w, None)
        t1 = time.perf_counter_ns()
        sfc_times.append((t1 - t0) / 1e6)
        
        t0 = time.perf_counter_ns()
        for w in amx_weights:
            amx_fn(x, w, None, True)
        t1 = time.perf_counter_ns()
        amx_times.append((t1 - t0) / 1e6)

amx_times.sort()
sfc_times.sort()

# Report percentiles
def stats(times, label):
    p25 = times[len(times)//4]
    p50 = times[len(times)//2]
    p75 = times[3*len(times)//4]
    print(f"  {label}: p25={p25:.3f} p50={p50:.3f} p75={p75:.3f} ms")
    return p50

print()
amx_med = stats(amx_times, "AMX     ")
sfc_med = stats(sfc_times, f"SFC BN={bn}")
print(f"\n  Gap: {sfc_med - amx_med:.3f} ms ({(sfc_med/amx_med - 1)*100:+.2f}%)")
print(f"  (negative = SFC faster)")
