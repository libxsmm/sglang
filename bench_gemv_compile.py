"""
torch.compile wrapped microbench — mirrors the server's dispatch path.
Each `torch.ops.sgl_kernel.{...}` call goes through the compiled graph
runtime, so this measures the per-op overhead the server actually pays.
"""
import time
import os
import torch
import sgl_kernel  # noqa


# Register fake kernels (mirror cpu_graph_runner.py)
@torch.library.register_fake("sgl_kernel::weight_packed_linear")
def _(mat1, mat2, bias, is_vnni):
    M = mat1.shape[0]
    N = mat2.shape[0]
    return mat1.new_empty(M, N)


try:
    @torch.library.register_fake("sgl_kernel::sfc_ca_linear")
    def _(mat1, mat2, bias):
        M = mat1.shape[0]
        N = mat2.shape[0]
        return mat1.new_empty(M, N)

    @torch.library.register_fake("sgl_kernel::sfc_ca_convert_weight_packed")
    def _(weight):
        return torch.empty_like(weight)
except Exception:
    pass


SHAPES = [
    (4096, 2048, "qkv"),
    (4096, 4096, "o_proj"),
    (4096, 9600, "gate_up"),
    (4800, 4096, "down"),
]

SETS = int(os.environ.get("SETS", "32"))
ITERS = int(os.environ.get("ITERS", "200"))
M = 1


def make_default_caller():
    def f(x, w):
        return torch.ops.sgl_kernel.weight_packed_linear(x, w, None, True)
    return torch.compile(f, dynamic=False, fullgraph=True)


def make_sfc_caller():
    def f(x, w):
        return torch.ops.sgl_kernel.sfc_ca_linear(x, w, None)
    return torch.compile(f, dynamic=False, fullgraph=True)


def bench_shape(K, N, sets, iters):
    default_caller = make_default_caller()
    sfc_caller = make_sfc_caller()

    default_ws = [torch.ops.sgl_kernel.convert_weight_packed(
        torch.randn(N, K, dtype=torch.bfloat16) * 0.01) for _ in range(sets)]
    sfc_ws = [torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(
        torch.randn(N, K, dtype=torch.bfloat16) * 0.01) for _ in range(sets)]

    x = torch.randn(M, K, dtype=torch.bfloat16) * 0.01

    # Warmup compilation
    for w in default_ws[:3]:
        default_caller(x, w)
    for w in sfc_ws[:3]:
        sfc_caller(x, w)

    # Default
    t0 = time.perf_counter_ns()
    for it in range(iters):
        default_caller(x, default_ws[it % sets])
    t1 = time.perf_counter_ns()
    us_def = (t1 - t0) / iters / 1000.0

    # SFC-CA
    t0 = time.perf_counter_ns()
    for it in range(iters):
        sfc_caller(x, sfc_ws[it % sets])
    t1 = time.perf_counter_ns()
    us_sfc = (t1 - t0) / iters / 1000.0
    return us_def, us_sfc


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "42")))
    print(f"# threads = {torch.get_num_threads()}")
    print(f"# SETS = {SETS}, ITERS = {ITERS}, M = {M}")
    print(f"# torch.compile wrapped")
    print()
    print(f"{'shape':>30s} {'default_us':>12s} {'sfc_us':>12s} {'delta':>10s} {'ratio':>7s}")
    print("-" * 80)

    sum_def, sum_sfc = 0.0, 0.0
    for K, N, name in SHAPES:
        d, s = bench_shape(K, N, SETS, ITERS)
        sum_def += d
        sum_sfc += s
        print(f"{name:>10s} K={K:<5d} N={N:<5d} {d:>12.2f} {s:>12.2f} "
              f"{s-d:>10.2f} {s/d:>7.3f}")

    print("-" * 80)
    print(f"{'TOTAL':>30s} {sum_def:>12.2f} {sum_sfc:>12.2f} "
          f"{sum_sfc-sum_def:>10.2f} {sum_sfc/sum_def:>7.3f}")


if __name__ == "__main__":
    main()
