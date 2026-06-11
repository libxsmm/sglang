#!/usr/bin/env python3
"""Send a long cohesive-English prompt to the MoE server to force a large-M
prefill (so the INT8 brgemm path, and thus the SFC stage-1 pre-gather, is
exercised) and to make prefill timings meaningful for performance testing.

The stage-1 branch only runs when avg_M = M*topk/E > 4. For Qwen3-235B-A22B
(topk=8, E=128) that needs M > ~64 tokens in a single prefill chunk; a ~2048
token prompt is comfortably above that.

Run from the login node (it bypasses the HTTP proxy automatically):
    python send_long_prompt.py --host <server-host> --file long_prompt_2k.txt
"""
import argparse
import json
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--file", default="long_prompt_2k.txt",
                    help="Path to a UTF-8 text file used as the prompt body.")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=1,
                    help="Send the prompt N times (e.g. for warm vs steady).")
    args = ap.parse_args()

    with open(args.file, "r", encoding="utf-8") as f:
        body = f.read()
    prompt = (
        "Read the following passage carefully and then write a single concise "
        "sentence that summarizes its main argument.\n\n"
        + body
        + "\n\nSummary:"
    )
    print(f"Prompt char count: {len(prompt)}  word count: {len(prompt.split())}")

    payload = {
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": args.max_new_tokens},
    }
    url = f"http://{args.host}:{args.port}/generate"
    # Bypass any environment proxy: build an opener with no proxy handler.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    for i in range(args.repeats):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with opener.open(req, timeout=600) as resp:
            d = json.loads(resp.read().decode())
        dt = time.perf_counter() - t0

        meta = d.get("meta_info", {})
        pt = meta.get("prompt_tokens")
        ct = meta.get("completion_tokens")
        print(f"[run {i+1}/{args.repeats}] prompt_tokens={pt} "
              f"completion_tokens={ct} e2e={dt*1000:.1f} ms")
        if i == 0:
            print("=== GENERATED TEXT ===")
            print(d.get("text", ""))


if __name__ == "__main__":
    main()
