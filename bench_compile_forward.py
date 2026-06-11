"""
torch.compile benchmark: test if compilation introduces extra overhead for SFC-CA.
Simulates the compiled-graph dispatch path used in the real server.
"""
import os
import time
import torch
import sgl_kernel

torch._inductor.config.freezing = True
torch._inductor.config.fx_graph_cache = True

# Llama-3.1-8B TP=3 shapes
LAYER_SHAPES = [
    (4096, 2304),   # qkv_proj
    (1536, 4096),   # o_proj
    (4096, 9600),   # gate_up_proj
    (4800, 4096),   # down_proj
]
NUM_LAYERS = 32
M = 1

def make_model(backend, shapes):
    """Create a simple sequential model that mimics the linear calls."""
    weights = []
    for K, N in shapes:
        w = torch.randn(N, K, dtype=torch.bfloat16)
        if backend == "amx":
            w_packed = torch.ops.sgl_kernel.convert_weight_packed(w)
        else:
            w_packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w)
        weights.append(w_packed)
    return weights

class LinearChain(torch.nn.Module):
    """Module that runs all linears in sequence."""
    def __init__(self, weights, backend):
        super().__init__()
        self.weights = weights
        self.backend = backend
        # Register weights as buffers so they get frozen
        for i, w in enumerate(weights):
            self.register_buffer(f"w{i}", w)
    
    def forward(self, inputs):
        outputs = []
        for i, inp in enumerate(inputs):
            w = getattr(self, f"w{i}")
            if self.backend == "amx":
                out = torch.ops.sgl_kernel.weight_packed_linear(inp, w, None, True)
            else:
                out = torch.ops.sgl_kernel.sfc_ca_linear(inp, w, None)
            outputs.append(out)
        return outputs

def bench_compiled(model, inputs, n_iters=500, warmup=100):
    """Benchmark a compiled model."""
    # Warmup / compile
    for i in range(warmup):
        model(inputs)
    
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        model(inputs)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1e6)
    return times

def bench_eager(model, inputs, n_iters=500, warmup=100):
    """Benchmark in eager mode."""
    for _ in range(warmup):
        model(inputs)
    
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        model(inputs)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1e6)
    return times

def main():
    bn = int(os.environ.get("SGLANG_SFC_BN", "32"))
    print(f"=== torch.compile GEMV Benchmark (BN={bn}) ===")
    print(f"    NUM_LAYERS={NUM_LAYERS}, linears_per_fwd={NUM_LAYERS*4}")
    print()

    all_shapes = LAYER_SHAPES * NUM_LAYERS
    
    # Create models
    print("Creating AMX model...")
    amx_weights = make_model("amx", all_shapes)
    amx_model = LinearChain(amx_weights, "amx")
    
    print("Creating SFC-CA model...")
    sfc_weights = make_model("sfc", all_shapes)
    sfc_model = LinearChain(sfc_weights, "sfc")
    
    # Inputs (fixed for both - just need shapes to match)
    inputs = [torch.randn(M, K, dtype=torch.bfloat16) for K, N in all_shapes]
    
    # === Eager mode first ===
    print("=" * 70)
    print("EAGER MODE (no torch.compile)")
    print("=" * 70)
    
    amx_times = bench_eager(amx_model, inputs, n_iters=500, warmup=100)
    sfc_times = bench_eager(sfc_model, inputs, n_iters=500, warmup=100)
    
    amx_times.sort()
    sfc_times.sort()
    amx_med = amx_times[len(amx_times)//2]
    sfc_med = sfc_times[len(sfc_times)//2]
    print(f"  AMX median: {amx_med:.3f} ms")
    print(f"  SFC median: {sfc_med:.3f} ms")
    print(f"  Gap:        {sfc_med - amx_med:+.3f} ms ({(sfc_med/amx_med - 1)*100:+.1f}%)")
    print()
    
    # === Compiled mode ===
    print("=" * 70)
    print("COMPILED MODE (torch.compile, freezing=True)")
    print("=" * 70)
    
    print("  Compiling AMX model...")
    amx_compiled = torch.compile(amx_model.forward, dynamic=False)
    # Trigger compilation
    for _ in range(3):
        amx_compiled(inputs)
    
    print("  Compiling SFC-CA model...")
    sfc_compiled = torch.compile(sfc_model.forward, dynamic=False)
    for _ in range(3):
        sfc_compiled(inputs)
    
    print("  Benchmarking compiled AMX...")
    amx_c_times = bench_compiled(amx_compiled, inputs, n_iters=500, warmup=100)
    print("  Benchmarking compiled SFC-CA...")
    sfc_c_times = bench_compiled(sfc_compiled, inputs, n_iters=500, warmup=100)
    
    amx_c_times.sort()
    sfc_c_times.sort()
    amx_c_med = amx_c_times[len(amx_c_times)//2]
    sfc_c_med = sfc_c_times[len(sfc_c_times)//2]
    print(f"  AMX compiled median: {amx_c_med:.3f} ms")
    print(f"  SFC compiled median: {sfc_c_med:.3f} ms")
    print(f"  Gap:                 {sfc_c_med - amx_c_med:+.3f} ms ({(sfc_c_med/amx_c_med - 1)*100:+.1f}%)")
    print()
    
    # === Comparison ===
    print("=" * 70)
    print("SUMMARY: Does torch.compile amplify the gap?")
    print("=" * 70)
    print(f"  Eager gap:    {sfc_med - amx_med:+.3f} ms")
    print(f"  Compiled gap: {sfc_c_med - amx_c_med:+.3f} ms")
    print(f"  Compile amplification: {(sfc_c_med - amx_c_med) - (sfc_med - amx_med):+.3f} ms")
    print()
    print(f"  AMX speedup from compile: {amx_med/amx_c_med:.3f}x")
    print(f"  SFC speedup from compile: {sfc_med/sfc_c_med:.3f}x")
    print()

if __name__ == "__main__":
    main()
