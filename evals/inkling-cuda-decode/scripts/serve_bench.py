#!/usr/bin/env python3
"""Single-stream decode against a running OpenAI-compatible server, in the protocol of the public vLLM
Inkling-on-Spark recipe, so the numbers sit next to its results: one warmup, then 3 prompts (code, prose,
math) x REPEATS, serial, greedy, exactly 160 generated tokens (ignore_eos), reasoning_effort low.
Decode tok/s = (completion_tokens - 1) / (last - first non-empty streamed delta), reasoning included.
  serve_bench.py BASE_URL MODEL_ID TAG OUT_DIR [REPEATS]
Prints INKLING_SERVE_ROW per request and INKLING_SERVE_SUMMARY; writes each output to OUT_DIR."""
import hashlib, json, pathlib, statistics, sys, time, urllib.request
base, model, tag, out = sys.argv[1], sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])
repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 3
out.mkdir(parents=True, exist_ok=True)
PROMPTS = [
    ("code", "Write a self-contained Python 3 example of a bounded least-recently-used cache using OrderedDict, with typed methods and a full demonstration. Explain edge cases after the code."),
    ("prose", "Write a long scene about two coworkers restoring a 1980s synthesizer on a rainy afternoon. Use believable dialogue and concrete descriptions; write at least 350 words."),
    ("math", "Explain how to derive the variance of a sum of dependent random variables. Include a worked example for three variables and discuss both positive and negative covariance."),
]
def body(prompt):
    return {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_p": 1, "max_tokens": 160,
            "ignore_eos": True, "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"},
            "stream": True, "stream_options": {"include_usage": True}}
def stream(b):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(b).encode(), {"content-type": "application/json"})
    start = time.monotonic(); first = last = None; usage = timings = None; reason, content = [], []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            line = line[5:].strip()
            if line == b"[DONE]":
                break
            j = json.loads(line)
            usage = j.get("usage") or usage; timings = j.get("timings") or timings
            if not j.get("choices"):
                continue
            d = j["choices"][0].get("delta", {})
            t = d.get("content"); th = d.get("reasoning_content") or d.get("reasoning")
            if t or th:
                now = time.monotonic(); first = first or now; last = now
                if t: content.append(t)
                if th: reason.append(th)
    n = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or 0
    thoughts, text = "".join(reason), "".join(content)
    return {"n": n, "ttft_s": round(first - start, 3) if first else None,
            "decode_tps": round((n - 1) / (last - first), 2) if first and last and last > first and n > 1 else None,
            "draft_n": (timings or {}).get("draft_n"), "draft_accepted": (timings or {}).get("draft_n_accepted"),
            "sha": hashlib.sha256((thoughts + "\0" + text).encode()).hexdigest()[:16], "thoughts": thoughts, "text": text,
            "spec": {k: v for k, v in (timings or {}).items()
                     if any(w in k for w in ("verify", "draft", "window", "speculative", "predicted"))}}
stream(body("Explain why fresh snow looks white."))
rows = []
for rep in range(repeats):
    for name, prompt in PROMPTS:
        r = stream(body(prompt)); (out / f"{tag}-{name}-{rep}.txt").write_text(r.pop("thoughts") + "\n<<content>>\n" + r.pop("text"))
        r.update(tag=tag, case=name, repeat=rep); rows.append(r)
        print("INKLING_SERVE_ROW " + json.dumps(r), flush=True)
tps = [r["decode_tps"] for r in rows if r["decode_tps"]]
dn = sum(r["draft_n"] or 0 for r in rows); da = sum(r["draft_accepted"] or 0 for r in rows); n = sum(r["n"] for r in rows)
print("INKLING_SERVE_SUMMARY " + json.dumps({"tag": tag, "median_tps": statistics.median(tps) if tps else None,
      "case_medians": {c: statistics.median([r["decode_tps"] for r in rows if r["case"] == c and r["decode_tps"]] or [0]) for c, _ in PROMPTS},
      "tokens": n, "acceptance": round(da / dn, 3) if dn else None, "accepted_per_token": round(da / n, 3) if n else None,
      "shas": [r["sha"] for r in rows]}), flush=True)
