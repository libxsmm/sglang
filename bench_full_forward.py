"""
Full-model-forward GEMV benchmark.

Simulates exactly what happens in a Llama-3.1-8B TP=3 decode step:
128 linear calls (32 layers × 4 linears each), in sequence, M=1.

Tests both backends through the SAME torch.ops dispatch path.
"""
import os
import time
import torch
import sgl_kernel

# Llama-3.1-8B TP=3 layer shapes: (K, N) for each linear
LAYER_SHAPES = [
    (4096, 2304),   # qkv_proj
    (1536, 4096),   # o_proj
    (4096, 9600),   # gate_up_proj (fused)
    (4800, 4096),   # down_proj
]
NUM_LAYERS = 32
M = 1

def amx_linear(inp, w, bias):
    return torch.ops.sgl_kernel.weight_packed_linear(inp, w, bias, True)

def sfc_linear(inp, w, bias):
    return torch.ops.sgl_kernel.sfc_ca_linear(inp, w, bias)

def prepare_weights(shapes, backend):
    """Prepare packed weights for all layers."""
    weights = []
    for K, N in shapes:
        w = torch.randn(N, K, dtype=torch.bfloat16)
        if backend == "amx":
            w_packed = torch.ops.sgl_kernel.convert_weight_packed(w)
        else:
            w_packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w)
        weights.append(w_packed)
    return weights

def bench_full_forward(linear_fn, all_weights, all_inputs, n_iters=200, warmup=50):
    """Simulate full forward pass: call all linears in sequence."""
    n_linears = len(all_weights)
    
    # Warmup
    for _ in range(warmup):
        for i in range(n_linears):
            linear_fn(all_inputs[i], all_weights[i], None)
    
    # Timed
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        for i in range(n_linears):
            linear_fn(all_inputs[i], all_weights[i], None)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1e6)  # ms
    
    return times

def bench_per_call_in_sequence(linear_fn, all_weights, all_inputs, n_iters=200, warmup=50):
    """Measure each call individually within a sequential forward pass."""
    n_linears = len(all_weights)
    
    # Warmup
    for _ in range(warmup):
        for i in range(n_linears):
            linear_fn(all_inputs[i], all_weights[i], None)
    
    per_call_ns = [[] for _ in range(n_linears)]
    for _ in range(n_iters):
        for i in range(n_linears):
            t0 = time.perf_counter_ns()
            linear_fn(all_inputs[i], all_weights[i], None)
            t1 = time.perf_counter_ns()
            per_call_ns[i].append(t1 - t0)
    
    return per_call_ns

def main():
    bn = int(os.environ.get("SGLANG_SFC_BN", "32"))
    print(f"=== Full-Forward GEMV Benchmark (Llama-3.1-8B TP=3, M={M}) ===")
    print(f"    SFC_BN={bn}, NUM_LAYERS={NUM_LAYERS}, linears_per_layer=4")
    print(f"    Total linears per forward: {NUM_LAYERS * 4}")
    print()

    all_shapes = LAYER_SHAPES * NUM_LAYERS
    
    print("Preparing weights...")
    amx_weights = prepare_weights(all_shapes, "amx")
    sfc_weights = prepare_weights(all_shapes, "sfc")
    
    # Inputs
    amx_inputs = [torch.randn(M, K, dtype=torch.bfloat16) for K, N in all_shapes]
    sfc_inputs = [torch.randn(M, K, dtype=torch.bfloat16) for K, N in all_shapes]
    
    # === Test 1: Full forward pass time ===
    print("=" * 70)
    print("TEST 1: Full forward pass (all 128 linears in sequence)")
    print("=" * 70)
    
    amx_times = bench_full_forward(amx_linear, amx_weights, amx_inputs, n_iters=500, warmup=100)
    sfc_times = bench_full_forward(sfc_linear, sfc_weights, sfc_inputs, n_iters=500, warmup=100)
    
    amx_times.sort()
    sfc_times.sort()
    amx_med = amx_times[len(amx_times) // 2]
    sfc_med = sfc_times[len(sfc_times) // 2]
    amx_p10 = amx_times[len(amx_times) // 10]
    sfc_p10 = sfc_times[len(sfc_times) // 10]
    amx_p90 = amx_times[len(amx_times) * 9 // 10]
    sfc_p90 = sfc_times[len(sfc_times) * 9 // 10]
    
    print(f"  AMX:    p10={amx_p10:.3f}  median={amx_med:.3f}  p90={amx_p90:.3f} ms")
    print(f"  SFC-CA: p10={sfc_p10:.3f}  median={sfc_med:.3f}  p90={sfc_p90:.3f} ms")
    print(f"  Ratio:  SFC/AMX = {sfc_med/amx_med:.4f}x")
    print(f"  Gap:    {sfc_med - amx_med:+.3f} ms per forward pass")
    print()
    
    # === Test 2: Per-call timing in sequence ===
    print("=" * 70)
    print("TEST 2: Per-call timing within sequential forward (median us)")
    print("=" * 70)
    
    amx_percall = bench_per_call_in_sequence(amx_linear, amx_weights, amx_inputs, n_iters=300, warmup=100)
    sfc_percall = bench_per_call_in_sequence(sfc_linear, sfc_weights, sfc_inputs, n_iters=300, warmup=100)
    
    # Group by shape
    shape_groups = {}
    for i in range(len(all_shapes)):
        K, N = all_shapes[i]
        key = f"K={K:>4},N={N:>4}"
        if key not in shape_groups:
            shape_groups[key] = {"amx": [], "sfc": []}
        amx_med_i = sorted(amx_percall[i])[len(amx_percall[i])//2] / 1000  # us
        sfc_med_i = sorted(sfc_percall[i])[len(sfc_percall[i])//2] / 1000  # us
        shape_groups[key]["amx"].append(amx_med_i)
        shape_groups[key]["sfc"].append(sfc_med_i)
    
    print(f"  {'Shape':<18} {'Count':>5} {'AMX avg(us)':>12} {'SFC avg(us)':>12} {'Gap(us)':>10} {'Total gap(us)':>14}")
    print(f"  {'-'*75}")
    total_gap_us = 0
    for key, v in shape_groups.items():
        cnt = len(v["amx"])
        amx_avg = sum(v["amx"]) / cnt
        sfc_avg = sum(v["sfc"]) / cnt
        gap = sfc_avg - amx_avg
        total_gap = gap * cnt
        total_gap_us += total_gap
        print(f"  {key:<18} {cnt:>5} {amx_avg:>12.1f} {sfc_avg:>12.1f} {gap:>+10.1f} {total_gap:>+14.1f}")
    print(f"  {'-'*75}")
    print(f"  {'TOTAL':<18} {128:>5} {'':>12} {'':>12} {'':>10} {total_gap_us:>+14.1f} us = {total_gap_us/1000:+.3f} ms")
    print()
    
    # === Test 3: Dispatch overhead (tiny matrix) ===
    print("=" * 70)
    print("TEST 3: Pure dispatch overhead (K=32, N=32 - negligible compute)")
    print("=" * 70)
    
    tiny_amx = prepare_weights([(32, 32)], "amx")
    tiny_sfc = prepare_weights([(32, 32)], "sfc")
    tiny_inp = torch.randn(M, 32, dtype=torch.bfloat16)
    
    # Warmup
    for _ in range(1000):
        amx_linear(tiny_inp, tiny_amx[0], None)
        sfc_linear(tiny_inp, tiny_sfc[0], None)
    
    n = 5000
    t0 = time.perf_counter_ns()
    for _ in range(n):
        amx_linear(tiny_inp, tiny_amx[0], None)
    t1 = time.perf_counter_ns()
    amx_oh = (t1 - t0) / n / 1000  # us
    
    t0 = time.perf_counter_ns()
    for _ in range(n):
        sfc_linear(tiny_inp, tiny_sfc[0], None)
    t1 = time.perf_counter_ns()
    sfc_oh = (t1 - t0) / n / 1000  # us
    
    print(f"  AMX: {amx_oh:.1f} us/call")
    print(f"  SFC: {sfc_oh:.1f} us/call")
    print(f"  Gap: {sfc_oh - amx_oh:+.1f} us/call  x128 = {(sfc_oh-amx_oh)*128/1000:+.3f} ms")
    print()
    
    # === Test 4: Interleaved benchmark (rules out ordering/cache bias) ===
    print("=" * 70)
    print("TEST 4: Interleaved (AMX then SFC each iter) to rule out cache bias")
    print("=" * 70)
    
    n_iter = 500
    warmup_iter = 100
    
    # Warmup both
    for _ in range(warmup_iter):
        for i in range(len(all_shapes)):
            amx_linear(amx_inputs[i], amx_weights[i], None)
            sfc_linear(sfc_inputs[i], sfc_weights[i], None)
    
    amx_total = 0
    sfc_total = 0
    for _ in range(n_iter):
        # AMX forward
        t0 = time.perf_counter_ns()
        for i in range(len(all_shapes)):
            amx_linear(amx_inputs[i], amx_weights[i], None)
        t1 = time.perf_counter_ns()
        amx_total += (t1 - t0)
        
        # SFC forward
        t0 = time.perf_counter_ns()
        for i in range(len(all_shapes)):
            sfc_linear(sfc_inputs[i], sfc_weights[i], None)
        t1 = time.perf_counter_ns()
        sfc_total += (t1 - t0)
    
    amx_avg = amx_total / n_iter / 1e6
    sfc_avg = sfc_total / n_iter / 1e6
    print(f"  AMX avg: {amx_avg:.3f} ms")
    print(f"  SFC avg: {sfc_avg:.3f} ms")
    print(f"  Ratio:   {sfc_avg/amx_avg:.4f}x")
    print(f"  Gap:     {sfc_avg - amx_avg:+.3f} ms")
    print()

if __name__ == "__main__":
    main()
