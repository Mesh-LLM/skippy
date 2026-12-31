#!/usr/bin/env python3
"""Single-stream decode against a running OpenAI-compatible server, in the protocol of the public vLLM
Inkling-on-Spark recipe, so the numbers sit next to its results: one warmup, then 3 prompts (code, prose,
math) x REPEATS, serial, greedy, exactly 160 generated tokens (ignore_eos), reasoning_effort low.
Decode tok/s = (completion_tokens - 1) / (last - first non-empty streamed delta), reasoning included.
  serve_bench.py BASE_URL MODEL_ID TAG OUT_DIR [REPEATS]
Prints INKLING_SERVE_ROW per request and INKLING_SERVE_SUMMARY; writes each output to OUT_DIR. The summary's
measured_start_unix_ns / measured_end_unix_ns bound the measured requests (the warmup is before them).
A request fails the run (exit 1, INKLING_SERVE_FAILED) when the server sends an error event, the stream ends
without [DONE], the token total differs from the request, or the stream has no measurable decode interval: a failed request is never a measurement."""
import hashlib, json, os, pathlib, statistics, sys, time, urllib.request
base, model, tag, out = sys.argv[1], sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])
repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 3
if repeats < 1:
    sys.exit("REPEATS must be positive")
out.mkdir(parents=True, exist_ok=True)
PROMPTS = [
    ("code", "Write a self-contained Python 3 example of a bounded least-recently-used cache using OrderedDict, with typed methods and a full demonstration. Explain edge cases after the code."),
    ("prose", "Write a long scene about two coworkers restoring a 1980s synthesizer on a rainy afternoon. Use believable dialogue and concrete descriptions; write at least 350 words."),
    ("math", "Explain how to derive the variance of a sum of dependent random variables. Include a worked example for three variables and discuss both positive and negative covariance."),
]
# INKLING_PROMPTS=wide adds more prompts, so one greedy branch of one prompt can't decide an A/B
if os.environ.get("INKLING_PROMPTS") == "wide":
    PROMPTS += [
        ("code", "Implement a thread-safe token bucket rate limiter in Go with a constructor, Allow and Wait methods, and unit tests."),
        ("code", "Write a Rust function that parses a CSV line with quoted fields and escaped quotes, returning Vec<String>, with tests."),
        ("code", "Write a SQL schema for a library system with books, members and loans, then three queries: overdue loans, top borrowers, and available copies."),
        ("code", "Write a TypeScript React hook useDebouncedValue with cleanup, generics and an example component that uses it."),
        ("prose", "Write a short story about a lighthouse keeper who receives letters from a ship that sank fifty years ago."),
        ("prose", "Write a persuasive op-ed arguing that cities should replace parking minimums with transit investment. Use concrete examples."),
        ("prose", "Describe a busy night market in Taipei from the point of view of a first-time visitor, focusing on smells, sounds and food."),
        ("prose", "Write a product announcement for a quiet, energy-efficient home heat pump, aimed at homeowners in cold climates."),
        ("math", "Prove that the square root of 2 is irrational, then generalize the argument to the square root of any non-square integer."),
        ("math", "Solve the recurrence T(n) = 2T(n/2) + n log n using the master theorem or a recursion tree, showing every step."),
        ("math", "Compute the eigenvalues and eigenvectors of the matrix [[2, 1], [1, 2]] and explain what they mean geometrically."),
        ("math", "A bag has 5 red and 7 blue balls. Three are drawn without replacement. Compute the probability of at least two red, step by step."),
    ]
def body(prompt):
    return {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_p": 1, "max_tokens": 160,
            "ignore_eos": True, "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"},
            "stream": True, "stream_options": {"include_usage": True}}
class RequestFailed(Exception):
    pass
def stream(b):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(b).encode(), {"content-type": "application/json"})
    start = time.monotonic(); first = last = None; usage = timings = None; reason, content = [], []; done = False
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            line = line[5:].strip()
            if line == b"[DONE]":
                done = True
                break
            j = json.loads(line)
            if j.get("error"):
                raise RequestFailed(f"server error event: {json.dumps(j['error'])[:500]}")
            usage = j.get("usage") or usage; timings = j.get("timings") or timings
            if not j.get("choices"):
                continue
            d = j["choices"][0].get("delta", {})
            t = d.get("content"); th = d.get("reasoning_content") or d.get("reasoning")
            if t or th:
                now = time.monotonic(); first = first or now; last = now
                if t: content.append(t)
                if th: reason.append(th)
    if not done:
        raise RequestFailed("stream ended without [DONE]")
    n = (usage or {}).get("completion_tokens", (timings or {}).get("predicted_n"))
    if type(n) is not int or n != b["max_tokens"]:
        raise RequestFailed(f"expected {b['max_tokens']} completion tokens, got {n}")
    if first is None or last <= first:
        raise RequestFailed("no measurable decode interval between streamed deltas")
    thoughts, text = "".join(reason), "".join(content)
    return {"n": n, "ttft_s": round(first - start, 3),
            "decode_tps": round((n - 1) / (last - first), 2),
            "draft_n": (timings or {}).get("draft_n"), "draft_accepted": (timings or {}).get("draft_n_accepted"),
            "sha": hashlib.sha256((thoughts + "\0" + text).encode()).hexdigest()[:16], "thoughts": thoughts, "text": text,
            "spec": {k: v for k, v in (timings or {}).items()
                     if any(w in k for w in ("verify", "draft", "window", "speculative", "predicted"))}}
def run(name, prompt):
    try:
        return stream(body(prompt))
    except (RequestFailed, OSError, ValueError) as e:  # OSError covers HTTP and connection errors
        print("INKLING_SERVE_FAILED " + json.dumps({"tag": tag, "case": name, "error": str(e)[:500]}), flush=True)
        sys.exit(1)
run("warmup", "Explain why fresh snow looks white.")
rows = []
measured_start = time.time_ns()
for rep in range(repeats):
    for i, (name, prompt) in enumerate(PROMPTS):
        r = run(name, prompt); (out / f"{tag}-{i:02d}-{name}-{rep}.txt").write_text(r.pop("thoughts") + "\n<<content>>\n" + r.pop("text"))
        r.update(tag=tag, case=name, prompt=i, repeat=rep); rows.append(r)
        print("INKLING_SERVE_ROW " + json.dumps(r), flush=True)
measured_end = time.time_ns()
tps = [r["decode_tps"] for r in rows]
dn = sum(r["draft_n"] or 0 for r in rows); da = sum(r["draft_accepted"] or 0 for r in rows); n = sum(r["n"] for r in rows)
print("INKLING_SERVE_SUMMARY " + json.dumps({"tag": tag, "median_tps": statistics.median(tps),
      "case_medians": {c: statistics.median([r["decode_tps"] for r in rows if r["case"] == c]) for c, _ in PROMPTS},
      "tokens": n, "acceptance": round(da / dn, 3) if dn else None, "accepted_per_token": round(da / n, 3) if n else None,
      "shas": [r["sha"] for r in rows], "measured_start_unix_ns": measured_start, "measured_end_unix_ns": measured_end}),
      flush=True)
