#!/usr/bin/env python3
"""Measure steady-state decode throughput against a running skippy server.

Sends a long prompt so the KV cache is populated to a known depth, then reads
timings from the streaming response. Decode tokens per second is computed over
the generated tokens only, so prefill cost does not dilute the number.
"""
import argparse
import json
import time
import urllib.request

FILLER = (
    "The history of computing spans mechanical calculators, relay machines, "
    "vacuum-tube mainframes, integrated circuits, and parallel accelerators. "
    "Each generation traded one bottleneck for another. "
)


def build_prompt(target_tokens):
    # Roughly four characters per token for English prose.
    target_chars = target_tokens * 4
    repeats = max(1, target_chars // len(FILLER) + 1)
    text = FILLER * repeats
    return text[:target_chars] + "\n\nSummarize the text above in one sentence."


def stream_once(port, model, prompt, max_tokens, seed):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stream": True,
    }).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token_at = None
    generated = 0
    with urllib.request.urlopen(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                generated += 1
    finished = time.perf_counter()
    return {
        "generated_tokens": generated,
        "prefill_s": (first_token_at - started) if first_token_at else None,
        "decode_s": (finished - first_token_at) if first_token_at else None,
        "total_s": finished - started,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="Qwen3-8B-Q4_K_M")
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    prompt = build_prompt(args.prompt_tokens)
    runs = []
    for rep in range(args.reps):
        runs.append(stream_once(args.port, args.model, prompt, args.max_tokens, 1234 + rep))

    decodes = [r["decode_s"] for r in runs if r["decode_s"]]
    tokens = [r["generated_tokens"] for r in runs if r["decode_s"]]
    decode_tps = [t / s for t, s in zip(tokens, decodes)]
    prefill_tps = [
        args.prompt_tokens / r["prefill_s"] for r in runs if r["prefill_s"]
    ]
    result = {
        "prompt_tokens_target": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "reps": args.reps,
        "runs": runs,
        "decode_tokens_per_s": decode_tps,
        "decode_tokens_per_s_median": sorted(decode_tps)[len(decode_tps) // 2],
        "prefill_tokens_per_s_median": sorted(prefill_tps)[len(prefill_tps) // 2],
    }
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({k: result[k] for k in (
        "prompt_tokens_target",
        "decode_tokens_per_s",
        "decode_tokens_per_s_median",
        "prefill_tokens_per_s_median",
    )}))


if __name__ == "__main__":
    main()
