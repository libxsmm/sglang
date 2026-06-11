"""Phase 6: end-to-end greedy decoding parity test for Llama-3.1-8B.

Compare token outputs between the flat sfc_ca path and the blocked-acts path.
"""
import os
import sys
import argparse
import sglang as sgl


MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PROMPTS = [
    "The capital of France is",
    "List three primary colors:",
    "In a single sentence, explain photosynthesis:",
]


def run(blocked: bool):
    args = dict(
        model_path=MODEL,
        device="cpu",
        dtype="bfloat16",
        attention_backend="intel_amx",
        cpu_gemm_backend="sfc_ca",
        mem_fraction_static=0.5,
        disable_radix_cache=True,
        random_seed=42,
        # Force greedy
        max_running_requests=1,
    )
    if blocked:
        args["sfc_ca_blocked_activations"] = True
    llm = sgl.Engine(**args)
    out = llm.generate(
        PROMPTS,
        sampling_params={"temperature": 0.0, "max_new_tokens": 32, "top_p": 1.0},
    )
    llm.shutdown()
    return [o["text"] for o in out]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["flat", "blocked", "both"], default="both")
    a = parser.parse_args()

    if a.mode in ("flat", "both"):
        print(">>> Running FLAT path...", flush=True)
        flat = run(False)
        for i, t in enumerate(flat):
            print(f"[flat #{i}] {PROMPTS[i]!r} -> {t!r}")

    if a.mode in ("blocked", "both"):
        print(">>> Running BLOCKED path...", flush=True)
        blk = run(True)
        for i, t in enumerate(blk):
            print(f"[blkd #{i}] {PROMPTS[i]!r} -> {t!r}")

    if a.mode == "both":
        ok = all(a == b for a, b in zip(flat, blk))
        print(f"\nMATCH: {ok}")
        if not ok:
            for i, (a_, b_) in enumerate(zip(flat, blk)):
                if a_ != b_:
                    print(f"  diff #{i}:")
                    print(f"    flat: {a_!r}")
                    print(f"    blkd: {b_!r}")


if __name__ == "__main__":
    main()
