"""
Full-model GEMV simulation: 32 layers × 4 linears per layer, using exact
Llama-3.1-8B TP=3 per-shard shapes.  Simulates the actual server decode loop
to reproduce the performance gap seen in-server but NOT in standalone benchmarks.

Key differences from bench_gemv_compile.py:
  1. Uses CORRECT TP=3 shapes (qkv: K=4096,N=2304; o_proj: K=1536,N=4096; etc.)
  2. Runs ALL 128 linears in sequence (like a real forward pass)
  3. No weight cycling — each linear has its OWN unique weight (128 total)
  4. Reports "forward pass time" comparable to TPOT
"""
import time
import os
import torch
import sgl_kernel  # noqa


# Register fake kernels for torch.compile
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


# Llama-3.1-8B TP=3 per-shard shapes: (K, N)
LAYER_SHAPES = [
    (4096, 2304, "qkv"),       # q+k+v heads per shard
    (1536, 4096, "o_proj"),    # K = hidden/tp = 4096/3 ≈ 1536 (actually 4096*num_heads_per_shard/total_heads)
    (4096, 9600, "gate_up"),   # gate + up fused
    (4800, 4096, "down"),      # K = intermediate/tp
]
NUM_LAYERS = 32
M = 1
WARMUP = 10
ITERS = 50


def make_amx_forward(weights_per_layer):
    """Build a function that runs all 128 linears in sequence."""
    def forward(x_qkv, x_oproj, x_gate, x_down, all_w):
        outputs = []
        for layer_ws in all_w:
            o1 = torch.ops.sgl_kernel.weight_packed_linear(x_qkv, layer_ws[0], None, True)
            o2 = torch.ops.sgl_kernel.weight_packed_linear(x_oproj, layer_ws[1], None, True)
            o3 = torch.ops.sgl_kernel.weight_packed_linear(x_gate, layer_ws[2], None, True)
            o4 = torch.ops.sgl_kernel.weight_packed_linear(x_down, layer_ws[3], None, True)
            outputs.append(o4)
        return outputs[-1]
    return forward


def make_sfc_forward(weights_per_layer):
    """Build a function that runs all 128 linears in sequence."""
    def forward(x_qkv, x_oproj, x_gate, x_down, all_w):
        outputs = []
        for layer_ws in all_w:
            o1 = torch.ops.sgl_kernel.sfc_ca_linear(x_qkv, layer_ws[0], None)
            o2 = torch.ops.sgl_kernel.sfc_ca_linear(x_oproj, layer_ws[1], None)
            o3 = torch.ops.sgl_kernel.sfc_ca_linear(x_gate, layer_ws[2], None)
            o4 = torch.ops.sgl_kernel.sfc_ca_linear(x_down, layer_ws[3], None)
            outputs.append(o4)
        return outputs[-1]
    return forward


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "42")))
    print(f"# threads = {torch.get_num_threads()}")
    print(f"# NUM_LAYERS = {NUM_LAYERS}, WARMUP = {WARMUP}, ITERS = {ITERS}, M = {M}")
    print(f"# Total linears per forward = {NUM_LAYERS * len(LAYER_SHAPES)}")
    print()

    # Create activations (one per shape, reused across layers like real inference)
    x_qkv = torch.randn(M, 4096, dtype=torch.bfloat16) * 0.01
    x_oproj = torch.randn(M, 1536, dtype=torch.bfloat16) * 0.01
    x_gate = torch.randn(M, 4096, dtype=torch.bfloat16) * 0.01
    x_down = torch.randn(M, 4800, dtype=torch.bfloat16) * 0.01

    # Create 32 layers × 4 unique weight matrices (AMX format)
    print("Packing AMX weights...")
    amx_weights = []
    for layer in range(NUM_LAYERS):
        layer_ws = []
        for K, N, _ in LAYER_SHAPES:
            w = torch.randn(N, K, dtype=torch.bfloat16) * 0.01
            w_packed = torch.ops.sgl_kernel.convert_weight_packed(w)
            layer_ws.append(w_packed)
        amx_weights.append(layer_ws)

    # Create 32 layers × 4 unique weight matrices (SFC-CA format)
    print("Packing SFC-CA weights...")
    sfc_weights = []
    for layer in range(NUM_LAYERS):
        layer_ws = []
        for K, N, _ in LAYER_SHAPES:
            w = torch.randn(N, K, dtype=torch.bfloat16) * 0.01
            w_packed = torch.ops.sgl_kernel.sfc_ca_convert_weight_packed(w)
            layer_ws.append(w_packed)
        sfc_weights.append(layer_ws)

    print(f"AMX weight memory: {sum(w.numel()*2 for lw in amx_weights for w in lw) / 1e9:.2f} GB")
    print(f"SFC weight memory: {sum(w.numel()*2 for lw in sfc_weights for w in lw) / 1e9:.2f} GB")
    print()

    # --- RAW (no torch.compile) ---
    print("=" * 60)
    print("RAW (no torch.compile):")
    print("=" * 60)

    # AMX forward
    def run_amx_raw():
        for layer_ws in amx_weights:
            torch.ops.sgl_kernel.weight_packed_linear(x_qkv, layer_ws[0], None, True)
            torch.ops.sgl_kernel.weight_packed_linear(x_oproj, layer_ws[1], None, True)
            torch.ops.sgl_kernel.weight_packed_linear(x_gate, layer_ws[2], None, True)
            torch.ops.sgl_kernel.weight_packed_linear(x_down, layer_ws[3], None, True)

    def run_sfc_raw():
        for layer_ws in sfc_weights:
            torch.ops.sgl_kernel.sfc_ca_linear(x_qkv, layer_ws[0], None)
            torch.ops.sgl_kernel.sfc_ca_linear(x_oproj, layer_ws[1], None)
            torch.ops.sgl_kernel.sfc_ca_linear(x_gate, layer_ws[2], None)
            torch.ops.sgl_kernel.sfc_ca_linear(x_down, layer_ws[3], None)

    # Warmup
    for _ in range(WARMUP):
        run_amx_raw()
    t0 = time.perf_counter_ns()
    for _ in range(ITERS):
        run_amx_raw()
    t1 = time.perf_counter_ns()
    amx_raw_ms = (t1 - t0) / ITERS / 1e6

    for _ in range(WARMUP):
        run_sfc_raw()
    t0 = time.perf_counter_ns()
    for _ in range(ITERS):
        run_sfc_raw()
    t1 = time.perf_counter_ns()
    sfc_raw_ms = (t1 - t0) / ITERS / 1e6

    print(f"  AMX raw forward: {amx_raw_ms:.3f} ms")
    print(f"  SFC raw forward: {sfc_raw_ms:.3f} ms")
    print(f"  Delta: {sfc_raw_ms - amx_raw_ms:.3f} ms (positive = SFC slower)")
    print(f"  Ratio: {sfc_raw_ms / amx_raw_ms:.4f}")
    print()

    # --- Compiled (torch.compile) ---
    print("=" * 60)
    print("COMPILED (torch.compile):")
    print("=" * 60)

    # Compile a single-step forward
    def amx_step(x1, x2, x3, x4, all_w):
        for lw in all_w:
            torch.ops.sgl_kernel.weight_packed_linear(x1, lw[0], None, True)
            torch.ops.sgl_kernel.weight_packed_linear(x2, lw[1], None, True)
            torch.ops.sgl_kernel.weight_packed_linear(x3, lw[2], None, True)
            torch.ops.sgl_kernel.weight_packed_linear(x4, lw[3], None, True)

    def sfc_step(x1, x2, x3, x4, all_w):
        for lw in all_w:
            torch.ops.sgl_kernel.sfc_ca_linear(x1, lw[0], None)
            torch.ops.sgl_kernel.sfc_ca_linear(x2, lw[1], None)
            torch.ops.sgl_kernel.sfc_ca_linear(x3, lw[2], None)
            torch.ops.sgl_kernel.sfc_ca_linear(x4, lw[3], None)

    print("  Compiling AMX forward...")
    amx_compiled = torch.compile(amx_step, dynamic=False, fullgraph=True)
    # Warmup compilation
    for _ in range(3):
        amx_compiled(x_qkv, x_oproj, x_gate, x_down, amx_weights)

    print("  Compiling SFC forward...")
    sfc_compiled = torch.compile(sfc_step, dynamic=False, fullgraph=True)
    for _ in range(3):
        sfc_compiled(x_qkv, x_oproj, x_gate, x_down, sfc_weights)

    # Bench compiled AMX
    for _ in range(WARMUP):
        amx_compiled(x_qkv, x_oproj, x_gate, x_down, amx_weights)
    t0 = time.perf_counter_ns()
    for _ in range(ITERS):
        amx_compiled(x_qkv, x_oproj, x_gate, x_down, amx_weights)
    t1 = time.perf_counter_ns()
    amx_comp_ms = (t1 - t0) / ITERS / 1e6

    # Bench compiled SFC
    for _ in range(WARMUP):
        sfc_compiled(x_qkv, x_oproj, x_gate, x_down, sfc_weights)
    t0 = time.perf_counter_ns()
    for _ in range(ITERS):
        sfc_compiled(x_qkv, x_oproj, x_gate, x_down, sfc_weights)
    t1 = time.perf_counter_ns()
    sfc_comp_ms = (t1 - t0) / ITERS / 1e6

    print(f"  AMX compiled forward: {amx_comp_ms:.3f} ms")
    print(f"  SFC compiled forward: {sfc_comp_ms:.3f} ms")
    print(f"  Delta: {sfc_comp_ms - amx_comp_ms:.3f} ms (positive = SFC slower)")
    print(f"  Ratio: {sfc_comp_ms / amx_comp_ms:.4f}")
    print()

    # --- Per-shape breakdown (raw, one full forward) ---
    print("=" * 60)
    print("PER-SHAPE BREAKDOWN (raw, per-forward, 32 layers):")
    print("=" * 60)
    for idx, (K, N, name) in enumerate(LAYER_SHAPES):
        xs = [x_qkv, x_oproj, x_gate, x_down]
        x = xs[idx]

        # AMX
        def run_amx_shape():
            for layer_ws in amx_weights:
                torch.ops.sgl_kernel.weight_packed_linear(x, layer_ws[idx], None, True)

        def run_sfc_shape():
            for layer_ws in sfc_weights:
                torch.ops.sgl_kernel.sfc_ca_linear(x, layer_ws[idx], None)

        for _ in range(WARMUP):
            run_amx_shape()
        t0 = time.perf_counter_ns()
        for _ in range(ITERS):
            run_amx_shape()
        t1 = time.perf_counter_ns()
        amx_us = (t1 - t0) / ITERS / 1000.0

        for _ in range(WARMUP):
            run_sfc_shape()
        t0 = time.perf_counter_ns()
        for _ in range(ITERS):
            run_sfc_shape()
        t1 = time.perf_counter_ns()
        sfc_us = (t1 - t0) / ITERS / 1000.0

        print(f"  {name:>10s} K={K:<5d} N={N:<5d}  AMX: {amx_us:.1f} us  SFC: {sfc_us:.1f} us  "
              f"delta: {sfc_us-amx_us:+.1f} us  ratio: {sfc_us/amx_us:.3f}")


if __name__ == "__main__":
    main()
