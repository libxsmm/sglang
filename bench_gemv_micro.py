"""
Microbenchmark: SFC-CA vs default AMX GEMV (M=1) at Llama-8B decode shapes.
Isolates kernel cost from torch.compile/Python overhead.

Llama-3.1-8B with TP=3 per-shard shapes:
  qkv_proj : K=4096, N=(4096+1024+1024)/3 = 2048 -> per-shard N=2048
  o_proj   : K=4096/3 (per-shard input), N=4096
  gate_up  : K=4096, N=2*14336/3 = 9557 -> rounded
  down     : K=14336/3, N=4096

Use exact shapes from logs: per-shard outputs across forward pass.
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

# Llama-8B shapes (per-shard with TP=3, divisible by 32)
SHAPES = [
    # (K, N, label)
    (4096, 2048, "qkv_q"),   # q chunk per shard
    (4096, 1024, "qkv_k"),   # not div by 32-multiple... let's pick divisible ones
    (4096, 4096, "o_proj"),
    (4096, 9600, "gate_up"),
    (4800, 4096, "down"),
]

ITERS = 2000
WARMUP = 200
M = 1

def bench(name, fn, iters):
    # warmup
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter_ns()
    us = (t1 - t0) / iters / 1000.0
    return us

def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "42")))
    print(f"# threads = {torch.get_num_threads()}")
    print(f"# iters = {ITERS}, warmup = {WARMUP}")
    print(f"# M = {M}")
    print()
    print(f"{'shape':<30s} {'default(us)':>14s} {'sfc_ca(us)':>14s} {'delta(us)':>12s} {'ratio':>8s}")
    print("-" * 80)

    for K, N, label in SHAPES:
        # Activation
        x = torch.randn(M, K, dtype=torch.bfloat16) * 0.01

        # Default AMX packing
        w_default = torch.randn(N, K, dtype=torch.bfloat16) * 0.01
        w_default_packed = convert_weight_packed(w_default)

        # SFC-CA packing
        w_sfc = torch.randn(N, K, dtype=torch.bfloat16) * 0.01
        w_sfc_packed = sfc_ca_convert_weight_packed(w_sfc)

        # Run default
        def run_default():
            weight_packed_linear(x, w_default_packed, None, True)
        # Run SFC-CA
        def run_sfc():
            sfc_ca_linear(x, w_sfc_packed, None)

        us_def = bench("default", run_default, ITERS)
        us_sfc = bench("sfc_ca", run_sfc, ITERS)
        delta = us_sfc - us_def
        ratio = us_sfc / us_def
        print(f"{label:>10s} K={K:<5d} N={N:<5d}  {us_def:>14.3f} {us_sfc:>14.3f} {delta:>12.3f} {ratio:>8.3f}")

if __name__ == "__main__":
    main()
