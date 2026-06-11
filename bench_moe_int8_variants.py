#!/usr/bin/env python3
"""Standalone INT8 fused-MoE micro-benchmark — no server, no model weights.

Drives the *exact* op the Qwen3-235B INT8 model dispatches on CPU:

    torch.ops.sgl_kernel.fused_experts_cpu(...)   (INT8_W8A8, is_vnni)

All MoE GEMM variants are the SAME op, selected purely by env vars that
the C++ kernel reads ONCE per process (`static const int`), so each variant
must run in its OWN process. This script benches ONE variant; the companion
`bench_moe_int8_variants.sh` launches it for each and compares:

    default     SGLANG_SFC_CA_MOE=0                                (oneDNN/AMX)
    sfc_s1off   SGLANG_SFC_CA_MOE=1  SFC_TRAVERSAL=1 SFC_STAGE1=0  (Gilbert SFC)
    sfc_s1on    SGLANG_SFC_CA_MOE=1  SFC_TRAVERSAL=1 SFC_STAGE1=1  (SFC + stage1)
    xsmm_s1off  SGLANG_SFC_CA_MOE=1  SFC_TRAVERSAL=0 SFC_STAGE1=0  (libxsmm row-major)
    xsmm_s1on   SGLANG_SFC_CA_MOE=1  SFC_TRAVERSAL=0 SFC_STAGE1=1  (libxsmm + stage1)

(env var keys are prefixed SGLANG_SFC_CA_MOE_, e.g.
 SGLANG_SFC_CA_MOE_SFC_TRAVERSAL, SGLANG_SFC_CA_MOE_SFC_STAGE1.)
The libxsmm row-major variant (xsmm_s1off) is on par / faster than oneDNN.

The default VNNI-4 packed weight layout is bit-compatible with the libxsmm
SFC-CA operand, so a SINGLE `convert_weight_packed` packing feeds all variants
— making the cross-variant comparison apples-to-apples on identical weights.

Geometry defaults to Qwen3-235B-A22B TP=6 (per-rank):
    H=4096, I_local=256, 2*I_local=512, E=128, topk=8.

Modes
-----
Bench one variant (env selects which) and optionally dump/compare a reference:
    python bench_moe_int8_variants.py --label default \
        --save-ref ref.pt --json out/default.json

    python bench_moe_int8_variants.py --label sfc_s1on \
        --ref ref.pt       --json out/sfc_s1on.json

Aggregate the three JSONs into one comparison table:
    python bench_moe_int8_variants.py --compare out/default.json \
        out/sfc_s1off.json out/sfc_s1on.json

Full command on GNR (single variant):
    srun --jobid=XXXXX --overlap bash -c '
      cd /path/to/sglang_sfc_ca/sglang
      source .venv/bin/activate
      export LD_LIBRARY_PATH=/path/to/sglang_sfc_ca/third_party/libxsmm/lib:/usr/lib64
      export LD_PRELOAD=$PWD/.venv/lib/libiomp5.so:/usr/lib64/libtcmalloc.so.4:/usr/lib64/libtbbmalloc.so.2
      export OMP_NUM_THREADS=42 KMP_AFFINITY=granularity=fine,compact,1,0
      export SGLANG_SFC_CA_MOE=1 SGLANG_SFC_CA_MOE_SFC_TRAVERSAL=0
      python bench_moe_int8_variants.py --label xsmm_s1off
    '
"""
import argparse
import json
import os
import time

import torch

OPS = torch.ops.sgl_kernel
DT = torch.bfloat16
INT8_W8A8 = 1  # CPUQuantMethod.INT8_W8A8

# ─── Qwen3-235B-A22B TP=6 per-rank geometry ─────────────────────────────────
DEF_H = 4096       # hidden size
DEF_I = 256        # intermediate per rank (1536 / 6)
DEF_E = 128        # num experts
DEF_TOPK = 8       # experts per token

# M = total tokens in the forward. avg_M = M*topk/E = M/16 decides brgemm path
# (avg_M > 4  =>  M >~ 64). Decode (M<=16) takes the tinygemm fallback; the
# SFC-CA variants only differ on the prefill/large-M brgemm path, so the sweep
# is weighted toward prefill sizes.
DEF_M_LIST = [1, 8, 16, 64, 128, 256, 512, 1024, 2048, 2831, 4096]


def parse_args():
    p = argparse.ArgumentParser(
        description="Standalone INT8 fused-MoE variant benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--label", default=os.environ.get("BENCH_LABEL", "moe"),
                   help="Variant label for the report / json")
    p.add_argument("--H", type=int, default=DEF_H, help="Hidden size K")
    p.add_argument("--I", type=int, default=DEF_I, help="Intermediate per rank")
    p.add_argument("--E", type=int, default=DEF_E, help="Num experts")
    p.add_argument("--topk", type=int, default=DEF_TOPK, help="Experts per token")
    p.add_argument("--mlist", default="",
                   help="Comma-separated M sweep (default: decode+prefill mix)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-ref", default="",
                   help="Dump per-M output tensors to this .pt (run on default)")
    p.add_argument("--ref", default="",
                   help="Load reference .pt and report cosine sim vs it")
    p.add_argument("--json", default="",
                   help="Write per-M timing results to this json")
    p.add_argument("--compare", nargs="+", default=None,
                   help="Aggregate mode: list of result json files to tabulate")
    return p.parse_args()


# ─── timing ────────────────────────────────────────────────────────────────
def time_op(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e6  # us/call


def moe_flops(M, H, I, topk):
    """FLOPs for one fused-MoE forward (gate+up then down), per rank.

    stage1 (gate+up): M*topk rows, each [1,H] x [2I,H]^T  -> 2I*H MACs
    stage2 (down)   : M*topk rows, each [1,I] x [H,I]^T   -> H*I  MACs
    FLOPs = 2 * (MACs1 + MACs2)
    """
    rows = M * topk
    macs = rows * (2 * I) * H + rows * H * I
    return 2.0 * macs


# ─── data ──────────────────────────────────────────────────────────────────
def make_experts(E, I, H):
    two_i = 2 * I
    w13 = torch.randint(-127, 127, (E, two_i, H), dtype=torch.int8)
    w2 = torch.randint(-127, 127, (E, H, I), dtype=torch.int8)
    w13_scale = torch.rand(E, two_i, 1, dtype=torch.float32) * 0.02 + 0.001
    w2_scale = torch.rand(E, H, 1, dtype=torch.float32) * 0.02 + 0.001
    return w13, w2, w13_scale, w2_scale


def make_routing(M, E, topk):
    topk_ids = torch.stack([torch.randperm(E)[:topk] for _ in range(M)]).int()
    topk_weights = torch.rand(M, topk, dtype=torch.float32)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    return topk_weights, topk_ids


# ─── variant detection (for the report banner) ─────────────────────────────
def detect_variant_env():
    moe = os.environ.get("SGLANG_SFC_CA_MOE")
    use_g = os.environ.get("SGLANG_USE_SFC_CA_GEMM")
    s1 = os.environ.get("SGLANG_SFC_CA_MOE_SFC_STAGE1", "0")
    # SFC master + inner-tile traversal order. moe_sfc_traversal_enabled in the
    # kernel requires BOTH moe_use_sfc() (SGLANG_SFC_CA_MOE_SFC, default 1) and
    # moe_use_sfc_traversal() (SGLANG_SFC_CA_MOE_SFC_TRAVERSAL, default 1).
    sfc = os.environ.get("SGLANG_SFC_CA_MOE_SFC", "1")
    trav = os.environ.get("SGLANG_SFC_CA_MOE_SFC_TRAVERSAL", "1")
    sfc_on = (moe == "1") or (moe is None and use_g == "1")
    if not sfc_on:
        return "oneDNN/AMX (default)"
    gilbert = (sfc != "0") and (trav != "0")
    order = "Gilbert SFC" if gilbert else "row-major 2D"
    return f"libxsmm BRGEMM, {order}, stage1={s1}"


# ─── single-variant bench ──────────────────────────────────────────────────
def run_bench(args):
    import sgl_kernel  # noqa: F401  (registers the CPU ops)

    torch.manual_seed(args.seed)
    H, I, E, topk = args.H, args.I, args.E, args.topk
    m_list = ([int(x) for x in args.mlist.split(",") if x.strip()]
              if args.mlist else DEF_M_LIST)

    print(f"=== {args.label} ===  [{detect_variant_env()}]")
    print(f"threads={torch.get_num_threads()}  H={H} I={I} E={E} topk={topk}")
    for k in ("SGLANG_SFC_CA_MOE", "SGLANG_USE_SFC_CA_GEMM",
              "SGLANG_SFC_CA_MOE_SFC_STAGE1", "SGLANG_SFC_CA_MOE_SFC",
              "SGLANG_SFC_CA_MOE_TILECFG", "SGLANG_SFC_CA_MOE_SFC_TRAVERSAL"):
        v = os.environ.get(k)
        if v is not None:
            print(f"  {k}={v}")

    w13, w2, w13_scale, w2_scale = make_experts(E, I, H)
    # Single packing — bit-compatible across oneDNN and the SFC-CA libxsmm path.
    p13 = OPS.convert_weight_packed(w13)
    p2 = OPS.convert_weight_packed(w2)

    ref = torch.load(args.ref) if args.ref else None
    save = {} if args.save_ref else None
    results = []
    nthreads = torch.get_num_threads()

    hdr = f"{'M':>6} {'avg_M':>6} {'us':>10} {'TFLOP/s':>9} {'GB/s_w':>8}"
    if ref is not None:
        hdr += f" {'cos':>8}"
    print(hdr)

    for M in m_list:
        # deterministic per-M inputs so default/sfc runs see identical data
        torch.manual_seed(args.seed * 100003 + M)
        x = (torch.randn(M, H, dtype=DT) * 0.1)
        topk_weights, topk_ids = make_routing(M, E, topk)

        def run():
            return OPS.fused_experts_cpu(
                x, p13, p2, topk_weights, topk_ids,
                False, INT8_W8A8, w13_scale, w2_scale,
                None, None, None, True)

        # libxsmm warmup: the SFC-CA path JITs its BRGEMM kernels lazily on
        # first touch of each tile shape. libxsmm's first-ever dispatch also
        # lazily initializes its global code registry, which is NOT safe to do
        # concurrently from OpenMP workers (segfault in libxsmm codegen). In the
        # real server the dense INT8 linears initialize libxsmm before the
        # parallel MoE region; standalone we mirror that by doing the first
        # call(s) single-threaded so all tile shapes JIT (and libxsmm inits)
        # serially. The tile shapes are routing/padding-determined, independent
        # of thread count, so the multi-threaded timed run hits only cache hits.
        torch.set_num_threads(1)
        run()
        torch.set_num_threads(nthreads)

        out = run()
        t_us = time_op(run, args.warmup, args.iters)
        flops = moe_flops(M, H, I, topk)
        tflops = flops / (t_us * 1e-6) / 1e12
        # weight bytes streamed per forward (unique experts touched ~= min(E, M*topk))
        active_e = min(E, M * topk)
        w_bytes = active_e * (2 * I * H + H * I)  # int8 = 1 byte/elt
        gbs = w_bytes / (t_us * 1e-6) / 1e9
        avg_m = max(1, M * topk // E)

        line = f"{M:>6} {avg_m:>6} {t_us:>10.2f} {tflops:>9.2f} {gbs:>8.1f}"
        rec = {"M": M, "avg_m": avg_m, "us": t_us,
               "tflops": tflops, "gbs": gbs}
        if save is not None:
            save[str(M)] = out.float().clone()
        if ref is not None and str(M) in ref:
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref[str(M)].flatten(), dim=0).item()
            line += f" {cos:>8.5f}"
            rec["cos"] = cos
        print(line)
        results.append(rec)

    if save is not None:
        torch.save(save, args.save_ref)
        print(f"[ref] saved {len(save)} output tensors -> {args.save_ref}")
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"label": args.label,
                       "variant": detect_variant_env(),
                       "geometry": {"H": H, "I": I, "E": E, "topk": topk},
                       "results": results}, f, indent=2)
        print(f"[json] wrote {args.json}")


# ─── aggregation / comparison ──────────────────────────────────────────────
def run_compare(paths):
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    # index by M
    by_m = {}
    labels = [r["label"] for r in runs]
    for r in runs:
        for rec in r["results"]:
            by_m.setdefault(rec["M"], {})[r["label"]] = rec

    base = labels[0]  # first json is the speedup/cosine baseline (run default first)
    print(f"\n=== INT8 fused-MoE variant comparison ===")
    print(f"baseline = {base}")
    geom = runs[0]["geometry"]
    print(f"geometry H={geom['H']} I={geom['I']} E={geom['E']} topk={geom['topk']}\n")

    # us table
    head = f"{'M':>6} {'avg_M':>6}" + "".join(f"{l+'_us':>16}" for l in labels)
    head += "".join(f"{l+'_x':>14}" for l in labels[1:])
    print(head)
    for M in sorted(by_m):
        row = by_m[M]
        avg_m = next(iter(row.values()))["avg_m"]
        line = f"{M:>6} {avg_m:>6}"
        for l in labels:
            line += f"{row.get(l, {}).get('us', float('nan')):>16.2f}"
        for l in labels[1:]:
            if l in row and base in row:
                sp = row[base]["us"] / row[l]["us"]
                line += f"{(f'{sp:.2f}x'):>14}"
            else:
                line += f"{'-':>14}"
        print(line)

    # TFLOP/s table
    print()
    head = f"{'M':>6}" + "".join(f"{l+'_TFs':>16}" for l in labels)
    print(head)
    for M in sorted(by_m):
        row = by_m[M]
        line = f"{M:>6}"
        for l in labels:
            line += f"{row.get(l, {}).get('tflops', float('nan')):>16.2f}"
        print(line)

    # cosine vs baseline (if present)
    has_cos = any("cos" in rec for r in runs for rec in r["results"])
    if has_cos:
        print(f"\ncosine vs {base} (numeric parity)")
        head = f"{'M':>6}" + "".join(f"{l+'_cos':>16}" for l in labels[1:])
        print(head)
        for M in sorted(by_m):
            row = by_m[M]
            line = f"{M:>6}"
            for l in labels[1:]:
                line += f"{row.get(l, {}).get('cos', float('nan')):>16.5f}"
            print(line)


def main():
    args = parse_args()
    if args.compare:
        run_compare(args.compare)
    else:
        run_bench(args)


if __name__ == "__main__":
    main()
