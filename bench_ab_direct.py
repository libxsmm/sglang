"""Direct A/B comparison: AMX vs SFC-CA kernel performance.
Both kernels called in the same process, same weights (BN=32 => identical layout).
"""
import os
os.environ["OMP_NUM_THREADS"] = "42"
os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
os.environ["SGLANG_SFC_BN"] = "32"  # Must match AMX BLOCK_N=32 for identical layout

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

def bench_kernel(fn_name, x, weights_packed, n_warmup=50, n_iter=200, extra_args=()):
    """Benchmark a single kernel function."""
    fn = getattr(torch.ops.sgl_kernel, fn_name)
    # Warmup
    for _ in range(n_warmup):
        for w in weights_packed:
            fn(x, w, None, *extra_args)
    
    torch.cpu.synchronize()
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter_ns()
        for w in weights_packed:
            fn(x, w, None, *extra_args)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1e6)
    
    times.sort()
    return times[len(times)//4 : 3*len(times)//4]  # IQR

# Create weights and pack them with BOTH backends
print("Packing weights...")
x = torch.randn(1, 4096, dtype=torch.bfloat16)

amx_weights = []
sfc_weights = []
for K, N, name in SHAPES:
    w = torch.randn(N, K, dtype=torch.bfloat16)
    # Pack for AMX
    amx_w = torch.ops.sgl_kernel.convert_weight_packed(w)
    amx_weights.append(amx_w)
    # Pack for SFC-CA (with BN=32, layout is identical)
    sfc_w = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w)
    sfc_weights.append(sfc_w)

print(f"Shapes: {[(K,N,name) for K,N,name in SHAPES]}")
print(f"x shape: {x.shape}")
print()

# Run alternating benchmarks to eliminate cache effects
N_ROUNDS = 5
amx_all = []
sfc_all = []

for round_i in range(N_ROUNDS):
    # AMX round
    amx_times = bench_kernel("weight_packed_linear", x, amx_weights, n_warmup=30, n_iter=100, extra_args=(True,))
    amx_all.extend(amx_times)
    
    # SFC-CA round
    sfc_times = bench_kernel("sfc_ca_linear", x, sfc_weights, n_warmup=30, n_iter=100)
    sfc_all.extend(sfc_times)

amx_all.sort()
sfc_all.sort()

amx_med = amx_all[len(amx_all)//2]
sfc_med = sfc_all[len(sfc_all)//2]

print(f"AMX  (BN=32): median = {amx_med:.3f} ms")
print(f"SFC  (BN=32): median = {sfc_med:.3f} ms")
print(f"Gap: {sfc_med - amx_med:.3f} ms ({(sfc_med/amx_med - 1)*100:.2f}%)")
print()

# Now test SFC-CA with BN=64
print("--- Now testing cross-layout (SFC BN=32 weights called by AMX) ---")
# This tests whether AMX kernel can process SFC-packed weights
cross_times = bench_kernel("weight_packed_linear", x, sfc_weights, n_warmup=30, n_iter=100, extra_args=(True,))
cross_times.sort()
cross_med = cross_times[len(cross_times)//2]
print(f"AMX kernel + SFC weights (BN=32): median = {cross_med:.3f} ms")
print(f"vs AMX native: {cross_med - amx_med:.3f} ms ({(cross_med/amx_med - 1)*100:.2f}%)")
