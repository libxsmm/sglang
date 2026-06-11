"""
Detailed per-shape, multi-set GEMV benchmark.
Cycles through MANY weight sets to guarantee weights are streamed from DRAM
(not L3). Measures each shape individually with interleaved default/SFC-CA
to ensure fair cache state.
"""
import time
import os
import sys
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


# Llama-3.1-8B shapes per TP-shard (TP=3)
SHAPES = [
    (4096, 2048, "qkv"),
    (4096, 4096, "o_proj"),
    (4096, 9600, "gate_up"),
    (4800, 4096, "down"),
]

# How many distinct weight sets per shape — each set is fresh memory.
# Total weight bank size = SETS * sum(K*N*2) per backend.
SETS = int(os.environ.get("SETS", "64"))
ITERS = int(os.environ.get("ITERS", "200"))
M = 1


def bench_shape(K, N, sets, iters):
    """Returns (default_us, sfc_us) per-call."""
    # Build weight bank
    default_ws = [convert_weight_packed(
        torch.randn(N, K, dtype=torch.bfloat16) * 0.01) for _ in range(sets)]
    sfc_ws = [sfc_ca_convert_weight_packed(
        torch.randn(N, K, dtype=torch.bfloat16) * 0.01) for _ in range(sets)]

    x = torch.randn(M, K, dtype=torch.bfloat16) * 0.01

    # Warmup
    for w in default_ws:
        weight_packed_linear(x, w, None, True)
    for w in sfc_ws:
        sfc_ca_linear(x, w, None)

    # Measure default: cycle through all sets
    t0 = time.perf_counter_ns()
    for it in range(iters):
        weight_packed_linear(x, default_ws[it % sets], None, True)
    t1 = time.perf_counter_ns()
    us_def = (t1 - t0) / iters / 1000.0

    # Measure sfc_ca
    t0 = time.perf_counter_ns()
    for it in range(iters):
        sfc_ca_linear(x, sfc_ws[it % sets], None)
    t1 = time.perf_counter_ns()
    us_sfc = (t1 - t0) / iters / 1000.0

    return us_def, us_sfc, default_ws, sfc_ws


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "42")))
    print(f"# threads = {torch.get_num_threads()}")
    print(f"# SETS    = {SETS} (per-shape weight sets, each cold from DRAM)")
    print(f"# ITERS   = {ITERS}")
    print()

    total_bytes = sum(K * N * 2 * SETS for K, N, _ in SHAPES)
    print(f"Per-backend weight bank: {total_bytes / 1e9:.2f} GB")
    print(f"(GNR L3 ~480 MB/socket; bank must >> L3 to test DRAM streaming)")
    print()
    print(f"{'shape':>30s} {'GB':>6s} {'default_us':>12s} {'sfc_us':>12s} {'delta_us':>10s} {'ratio':>7s}")
    print("-" * 95)

    sum_def_us = 0.0
    sum_sfc_us = 0.0
    for K, N, name in SHAPES:
        bytes_per = K * N * 2 * SETS / 1e9
        us_def, us_sfc, _, _ = bench_shape(K, N, SETS, ITERS)
        delta = us_sfc - us_def
        ratio = us_sfc / us_def
        sum_def_us += us_def
        sum_sfc_us += us_sfc
        print(f"{name:>10s} K={K:<5d} N={N:<5d} {bytes_per:>6.2f} "
              f"{us_def:>12.2f} {us_sfc:>12.2f} {delta:>10.2f} {ratio:>7.3f}")

    print("-" * 95)
    print(f"{'TOTAL (one call per shape)':>30s}        "
          f"{sum_def_us:>12.2f} {sum_sfc_us:>12.2f} "
          f"{sum_sfc_us - sum_def_us:>10.2f} {sum_sfc_us/sum_def_us:>7.3f}")


if __name__ == "__main__":
    main()
