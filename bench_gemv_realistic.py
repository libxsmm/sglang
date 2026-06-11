"""
Realistic GEMV microbenchmark: simulates a full forward pass by cycling
through ALL Llama-8B layers' weights in order. This evicts the cache between
calls, matching real inference behavior.
"""
import time
import os
import torch
import sgl_kernel  # noqa


def weight_packed_linear(x, w, bias, is_vnni):
    return torch.ops.sgl_kernel.weight_packed_linear(x, w, bias, is_vnni)


def convert_weight_packed(w):
    return torch.ops.sgl_kernel.convert_weight_packed(w)


def sfc_ca_linear(x, w, bias):
    return torch.ops.sgl_kernel.sfc_ca_linear(x, w, bias)


def sfc_ca_convert_weight_packed(w):
    return torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w)


# Llama-3.1-8B per-shard shapes (TP=3, ~14 GB/shard for BF16 weights)
# Each layer has: qkv (combined), o_proj, gate_up (combined), down
# So 4 GEMMs/layer × 32 layers = 128 GEMMs/token  (close to ~224 with TP factor)
NUM_LAYERS = 32
LAYER_SHAPES = [
    # (K, N, name)
    (4096, 2048, "qkv"),     # combined Q+K+V per shard
    (4096, 4096, "o_proj"),
    (4096, 9600, "gate_up"), # gate+up combined per shard
    (4800, 4096, "down"),
]

M = 1


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "42")))
    print(f"# threads = {torch.get_num_threads()}")
    print(f"# layers = {NUM_LAYERS}, M = {M}")
    print()

    # Build all weights (~14 GB BF16 total per shard — won't fit in cache)
    print("Building weight bank...")
    default_weights = []
    sfc_weights = []
    total_bytes = 0
    for layer in range(NUM_LAYERS):
        for K, N, _ in LAYER_SHAPES:
            w_d = torch.randn(N, K, dtype=torch.bfloat16) * 0.01
            w_s = torch.randn(N, K, dtype=torch.bfloat16) * 0.01
            default_weights.append(convert_weight_packed(w_d))
            sfc_weights.append(sfc_ca_convert_weight_packed(w_s))
            total_bytes += K * N * 2
    print(f"Total weight bytes per backend: {total_bytes / 1e9:.2f} GB")

    # Activations
    activations = [torch.randn(M, K, dtype=torch.bfloat16) * 0.01
                   for layer in range(NUM_LAYERS) for K, _, _ in LAYER_SHAPES]

    # Warmup: 3 passes through all layers
    for _ in range(3):
        for x, w in zip(activations, default_weights):
            weight_packed_linear(x, w, None, True)
        for x, w in zip(activations, sfc_weights):
            sfc_ca_linear(x, w, None)

    # Benchmark: time one full forward pass
    N_TOKENS = 30
    t0 = time.perf_counter_ns()
    for _ in range(N_TOKENS):
        for x, w in zip(activations, default_weights):
            weight_packed_linear(x, w, None, True)
    t1 = time.perf_counter_ns()
    default_per_token_ms = (t1 - t0) / N_TOKENS / 1e6
    default_per_call_us = default_per_token_ms * 1000 / len(default_weights)

    t0 = time.perf_counter_ns()
    for _ in range(N_TOKENS):
        for x, w in zip(activations, sfc_weights):
            sfc_ca_linear(x, w, None)
    t1 = time.perf_counter_ns()
    sfc_per_token_ms = (t1 - t0) / N_TOKENS / 1e6
    sfc_per_call_us = sfc_per_token_ms * 1000 / len(sfc_weights)

    print()
    print(f"Default AMX:")
    print(f"  per-token GEMM time: {default_per_token_ms:.2f} ms")
    print(f"  per-call avg:        {default_per_call_us:.2f} us")
    print(f"SFC-CA:")
    print(f"  per-token GEMM time: {sfc_per_token_ms:.2f} ms")
    print(f"  per-call avg:        {sfc_per_call_us:.2f} us")
    print()
    print(f"Delta: {sfc_per_token_ms - default_per_token_ms:+.2f} ms/token "
          f"({100*(sfc_per_token_ms/default_per_token_ms - 1):+.1f}%)")


if __name__ == "__main__":
    main()
