# SFC-CA GEMM backend

Status: **functional end-to-end on Intel Xeon (AMX-BF16)** with sensical
English output and `bench_serving` passing. AMX-BF16 microkernels are JITed
by LIBXSMM. Numeric correctness verified vs `F.linear` (BF16) at typical
Llama shapes (mean rel. error 0.2 - 0.4 %).

Branch: `feature_sfc_ca_gemm_backend`.

See [`sgl-kernel/csrc/cpu/sfc_ca/README.md`](../sgl-kernel/csrc/cpu/sfc_ca/README.md)
for the dispatch-level documentation.

---

## 1) Build with the SFC-CA GEMM backend

LIBXSMM 1.17.0 is required and is assumed to be vendored under
`third_party/libxsmm/` next to the `sglang` checkout (sibling
directory). If you do not have it yet:

```bash
# One-time: build LIBXSMM 1.17.0
cd /path/to/sglang_sfc_ca/third_party
git clone --branch 1.17 --depth 1 https://github.com/libxsmm/libxsmm.git
make -j -C libxsmm STATIC=0
```

Then build the kernel module:

```bash
cd /path/to/sglang_sfc_ca/sglang/sgl-kernel
source ../.venv/bin/activate

LIBXSMM_ROOT=/path/to/sglang_sfc_ca/third_party/libxsmm \
    pip install -e . --no-build-isolation
```

Notes:
- Without `LIBXSMM_ROOT`, the SFC-CA TU compiles in stub mode (the
  module still imports, but `--cpu-gemm-backend sfc_ca` will fall
  back to AMX).
- The build is x86_64-gated by `CMakeLists.txt`; on other archs the
  SFC-CA TU is skipped.

Verify the ops are registered:

```bash
python -c "import torch, sgl_kernel; \
print(hasattr(torch.ops.sgl_kernel, 'sfc_ca_linear'), \
      hasattr(torch.ops.sgl_kernel, 'sfc_ca_print_gemm_profile'))"
# Expected: True True
```

---

## 2) Exemplary run — sensical English

Launch the server with the SFC-CA backend selected:

```bash
cd /path/to/sglang_sfc_ca/sglang
source .venv/bin/activate

export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
export LD_PRELOAD=$LD_PRELOAD:.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
export SGLANG_CPU_OMP_THREADS_BIND="0-63"
export SGLANG_USE_CPU_ENGINE=1
export no_proxy="localhost,127.0.0.1,0.0.0.0"

OMP_NUM_THREADS=64 KMP_AFFINITY=granularity=fine,compact,1,0 numactl -C 0-63 -m 0 \
  python -m sglang.launch_server --model meta-llama/Llama-3.1-8B \
    --trust-remote-code --disable-overlap-schedule --device cpu \
    --host 0.0.0.0 --port 30000 \
    --enable-torch-compile --torch-compile-max-bs 16 \
    --disable-radix-cache --tp 1 \
    --cpu-gemm-backend sfc_ca
```

Then, from any client with network access to the server, query with
`temperature=0` for a deterministic check:

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="*"

curl -s -X POST http://<server-host>:30000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"meta-llama/Llama-3.1-8B",
       "prompt":"New York is",
       "max_tokens":32,
       "temperature":0}'
```

Expected output (SFC-CA, BF16, Llama-3.1-8B):

> *" a city of many things, but one thing it is not is a city of many
> parks. The city is known for its concrete jungle..."*

For the AMX baseline, drop `--cpu-gemm-backend sfc_ca` from the
launch command (or set it to `auto`/`amx`) — the output should be
identical or near-identical at `temperature=0`.

---

## 3) Exemplary performance run

`bench_serving` needs the tokenizer locally cached. To avoid hangs
in environments where outbound HTTPS to huggingface.co is blocked
(corporate proxy, isolated cluster), set the offline flags:

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="*"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
source /path/to/sglang_sfc_ca/sglang/.venv/bin/activate

SGLANG_CPU_OMP_THREADS_BIND=0-63 python -m sglang.bench_serving \
    --host <server-host> --port 30000 \
    --dataset-name random \
    --random-input-len 1024 --random-output-len 256 \
    --num-prompts 1 --request-rate inf --random-range-ratio 1.0
```

Run the SFC-CA and AMX baselines with the same `bench_serving` command
(BS=1, 1024-in / 256-out, `--enable-torch-compile --torch-compile-max-bs 16
--disable-radix-cache --tp 1`) and compare TTFT / TPOT / throughput between
the two backends on your target hardware:

| Backend                                | TTFT | Prefill in-tok/s | TPOT | Decode tok/s |
|----------------------------------------|------|------------------|------|--------------|
| AMX (`weight_packed_linear`, baseline) | …    | …                | …    | …            |
| SFC-CA                                 | …    | …                | …    | …            |

- Prefill (large-M GEMMs) is where the SFC-ordered BRGEMM traversal is
  expected to help most.
- Decode (M=1 GEMMs) is dominated by memory bandwidth; expect parity
  with the AMX path.

Specific numbers are intentionally omitted as they are hardware-dependent.

Recommended SFC-CA tuning env vars (set before launching the server):

```bash
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=0
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export KMP_BLOCKTIME=1
export SGLANG_SFC_ROOFLINE=1           # roofline predictor (vs kNN classifier)
```

### Per-GEMM profiling (optional)

To get a per-shape breakdown of every SFC-CA GEMM executed during a
run — including the achieved TFLOPS (compute-bound shapes, `M > 32`)
or achieved GB/s (memory-bound shapes, `M <= 32`), plus the
`K_layers` (`Kl`) and `kbf` blocking factors chosen by the
roofline/kNN predictor for each shape — launch the server with:

```bash
export SGLANG_SFC_CA_GEMM_PROFILE=1
```

The profiler is fully passive when the flag is unset (no timing
overhead). When set, a `GemmProfiler` singleton accumulates per-`(M,
N, K)` statistics in C++. There are three ways to get the table out:

1. **Per-request dump (recommended)** — set
   `SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST=1` and the scheduler will
   call `sfc_ca_print_gemm_profile()` every time a request reaches
   its terminal state. Additionally set
   `SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST_RESET=1` to zero the
   accumulators after each print so each request's table is
   independent rather than cumulative.

2. **Periodic auto-flush** — set
   `SGLANG_SFC_CA_GEMM_PROFILE_EVERY=N` to print the breakdown every
   `N` GEMM calls from inside the C++ dispatcher (no Python hook
   needed). Useful for long-running decode loops.

3. **On-demand from Python**:

   ```python
   import torch
   torch.ops.sgl_kernel.sfc_ca_print_gemm_profile()
   torch.ops.sgl_kernel.sfc_ca_reset_gemm_profile()
   ```

The output is written to the **server process's stderr**, i.e. the
same log file as the rest of the SGLang startup banner. Note that
the C++ singleton destructor only runs on clean process exit, which
SGLang's scheduler subprocess does not always reach (it is normally
torn down with SIGKILL). Rely on (1) or (2) above for production
usage rather than waiting for shutdown.

Example output (column layout; measured values omitted):

```
[SFC_CA GEMM_PROFILE] <N> calls, total <t>s, avg <x> TFLOPS
[SFC_CA GEMM_PROFILE] Per-shape breakdown (sorted by total time, MEM = M<=32 bandwidth view):
       M      N      K |  calls |  time(ms) |  avg_TF  min_TF  max_TF |  Kl  kbf | GB/s (mem-bound only)
  ------------------------------------------------------------------------------------------------
     <M>    <N>    <K> |   <c>  |    <ms>   |   <..>    <..>    <..>   |  <l> <f> |  <..> GB/s
       ...
```

- `Kl` (`K_layers`) and `kbf` are the values the SFC-CA scheduler
  picked for that exact `(M, N, K)` shape; they let you cross-check
  what the predictor recommended against the achieved perf.
- For compute-bound shapes (`M > 32`) the row shows TFLOPS. For
  memory-bound shapes (`M <= 32`) an extra `GB/s` column is filled.

### Reproducing the numbers

1. Launch the baseline AMX server (omit `--cpu-gemm-backend sfc_ca`).
2. Launch the SFC-CA server with the tuning env vars above and
   `--cpu-gemm-backend sfc_ca` (add `SGLANG_SFC_CA_GEMM_PROFILE=1`
   for the per-GEMM breakdown).
3. Run the `bench_serving` command above against each port.

---

## Numeric correctness

Tested vs `torch.nn.functional.linear` in BF16:

| shape (M × N × K)            | max abs err | mean rel err |
|------------------------------|-------------|--------------|
| 16  × 4096  × 4096           | 0.0039      | 0.28%        |
| 128 × 14336 × 4096           | 0.0039      | 0.21%        |
| 32  × 4096  × 14336          | 0.0078      | 0.36%        |
| 32  × 4096  × 4096 + SiLU    | 0.0039      | 0.37%        |

## Known limitations / TODOs

- AMX-only (sgl_kernel BF16/FP32 path); INT8/FP8 not wired.
- Post-op fusion ops registered but not yet inserted into the model
  graph for Llama-dense (SiLU lives in `silu_and_mul_cpu` after the
  fused gate/up GEMM). Available for MoE shared-experts and future
  fusion passes.
- The SFC-CA torch ops (`sfc_ca_linear`, `sfc_ca_linear_silu`,
  `sfc_ca_fused_linear_sigmoid_mul`, `sfc_ca_convert_weight_packed`,
  `sfc_ca_print_gemm_profile`, `sfc_ca_reset_gemm_profile`) have
  `torch.library.register_fake` meta kernels registered in
  `cpu_graph_runner.py::register_fake_ops` so `torch.compile` treats
  them as opaque ops and does not try to trace through the
  `as_strided`-flavoured packed weight tensor.
