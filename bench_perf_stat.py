"""Minimal benchmark for perf stat - runs one backend at a time."""
import os, sys, time, torch, sgl_kernel

SHAPES = [(4096, 2304), (1536, 4096), (4096, 9600), (4800, 4096)]
NUM_LAYERS = 32
M = 1

backend = sys.argv[1] if len(sys.argv) > 1 else "amx"

all_shapes = SHAPES * NUM_LAYERS
weights = []
for K, N in all_shapes:
    w = torch.randn(N, K, dtype=torch.bfloat16)
    if backend == "amx":
        weights.append(torch.ops.sgl_kernel.convert_weight_packed(w))
    else:
        weights.append(torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w))

inputs = [torch.randn(M, K, dtype=torch.bfloat16) for K, N in all_shapes]

def run_amx():
    for i in range(128):
        torch.ops.sgl_kernel.weight_packed_linear(inputs[i], weights[i], None, True)

def run_sfc():
    for i in range(128):
        torch.ops.sgl_kernel.sfc_ca_linear(inputs[i], weights[i], None)

fn = run_amx if backend == "amx" else run_sfc

# Warmup
for _ in range(200):
    fn()

# Timed section that perf stat will measure
print(f"START {backend}", flush=True)
t0 = time.perf_counter_ns()
for _ in range(1000):
    fn()
t1 = time.perf_counter_ns()
elapsed = (t1 - t0) / 1e6
print(f"DONE {backend}: {elapsed:.1f} ms for 1000 forwards, avg={elapsed/1000:.3f} ms/fwd")
