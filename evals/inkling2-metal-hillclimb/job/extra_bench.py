#!/usr/bin/env python3
"""Supplementary Inkling 2 Mini baseline measurements against a running Skippy endpoint.
Standard library only (Python >= 3.9); imports bench.py from the committed hill-climb scripts.

  --phases pp_tg   pp512/tg512 (server-timed prefill and decode, >= 6 samples, median)
  --phases quality fixed 20-prompt greedy set, EOS honoured, full text kept (one INKLING2_Q line each)
  --phases accept  server `timings` of a speculative run, to read draft/accepted counts from
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402

PROMPTS = [
    "Explain why the sky is blue in two sentences.",
    "Write a Python function that returns the n-th Fibonacci number using memoisation.",
    "What are the three branches of government in the United States?",
    "Translate 'Good morning, how are you?' into French, Spanish, and Japanese.",
    "A train leaves at 3:15 pm travelling 80 km/h. How far has it gone by 5:00 pm?",
    "Summarise the plot of Romeo and Juliet in one paragraph.",
    "List five tips for writing clean code.",
    "Write a haiku about autumn rain.",
    "What is the difference between TCP and UDP?",
    "Sort these numbers ascending: 17, 3, 42, 8, 23, 5.",
    "Explain photosynthesis to a ten-year-old.",
    "Write a SQL query that counts rows per customer in an orders table.",
    "What causes tides?",
    "Give three arguments for and against remote work.",
    "Convert 72 degrees Fahrenheit to Celsius and show the steps.",
    "Name the planets in order from the Sun.",
    "Write a short dialogue between a robot and its inventor about holidays.",
    "What is the time complexity of binary search and why?",
    "Describe how a hash map handles collisions.",
    "Continue the story: The lighthouse keeper noticed that the light had begun to flicker...",
]


def med(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 2) if values else None


def phase_pp_tg(server, res, pp, tg, reps):
    bench.log("calibrating ~%d-token prompt" % pp)
    n = bench.words_for(server, pp)
    rows = []
    for i in range(reps):
        r = server.chat(bench.text(7000 + i, n), tg, ignore_eos=True)
        row = {"status": r.get("status"), "prompt_n": r.get("prompt_n"), "completion_tokens": r.get("completion_tokens"),
               "cached_tokens": r.get("cached_tokens"), "prompt_ms": r.get("prompt_ms"), "predicted_ms": r.get("predicted_ms"),
               "wall_s": r.get("wall_s"), "decode_tps": bench.decode_tps(r)}
        if r.get("status") == 200:
            row["prefill_tps"] = round(r["prompt_n"] / r["prompt_ms"] * 1000.0, 1) if r.get("prompt_ms") and r.get("prompt_n") else None
        else:
            row["error"] = r.get("error")
            res["flags"].append("REQ_FAIL")
        rows.append(row)
        bench.log("pp%d/tg%d sample %d: decode %s tok/s, prefill %s tok/s over %s prompt tokens" % (
            pp, tg, i + 1, row.get("decode_tps"), row.get("prefill_tps"), row.get("prompt_n")))
    res["pp%d_tg%d" % (pp, tg)] = {
        "samples": rows, "decode_tps": med([x.get("decode_tps") for x in rows]),
        "decode_tps_all": [x.get("decode_tps") for x in rows],
        "prefill_tps": med([x.get("prefill_tps") for x in rows]),
        "prompt_tokens": med([x.get("prompt_n") for x in rows]),
        "completion_tokens": med([x.get("completion_tokens") for x in rows]),
        "ttft_prompt_ms": med([x.get("prompt_ms") for x in rows]),
        "first_sample_tps": rows[0].get("decode_tps") if rows else None,
        "last_sample_tps": rows[-1].get("decode_tps") if rows else None,
    }


def phase_quality(server, res, max_tokens):
    outs = []
    for i, prompt in enumerate(PROMPTS):
        r = server.chat(prompt, max_tokens, ignore_eos=False)  # temperature 0, seed 42
        body, reasoning = r.get("text") or "", r.get("reasoning") or ""
        o = {"i": i, "prompt": prompt, "status": r.get("status"), "finish_reason": r.get("finish_reason"),
             "prompt_n": r.get("prompt_n"), "completion_tokens": r.get("completion_tokens"),
             "chars": len(body) + len(reasoning), "reasoning_chars": len(reasoning),
             "distinct_4gram_ratio": bench.distinct_ratio(body + reasoning), "looping": bench.looping(body + reasoning),
             "timings": r.get("timings"), "text": body, "reasoning": reasoning}
        if r.get("status") != 200:
            o["error"] = r.get("error")
            res["flags"].append("REQ_FAIL")
        outs.append(o)
        print("INKLING2_Q %02d %s" % (i, json.dumps(o, separators=(",", ":"))), flush=True)
        bench.log("quality %02d: status %s finish %s tokens %s chars %s" % (i + 1, o["status"], o["finish_reason"], o["completion_tokens"], o["chars"]))
    res["quality"] = [{k: v for k, v in o.items() if k not in ("text", "reasoning")} for o in outs]
    res["quality_degenerate"] = [o["i"] for o in outs if o.get("looping") or o.get("status") != 200]


def phase_accept(server, res, reps):
    n = bench.words_for(server, 1000)
    rows = []
    for i in range(reps):
        r = server.chat(bench.text(8000 + i, n) + "\n\n" + bench.PANEL[i % len(bench.PANEL)], 512, ignore_eos=True)
        row = {"status": r.get("status"), "prompt_n": r.get("prompt_n"), "completion_tokens": r.get("completion_tokens"),
               "prompt_ms": r.get("prompt_ms"), "predicted_ms": r.get("predicted_ms"), "decode_tps": bench.decode_tps(r),
               "timings": r.get("timings")}
        if r.get("status") != 200:
            row["error"] = r.get("error")
            res["flags"].append("REQ_FAIL")
        rows.append(row)
        bench.log("accept sample %d: %s tok/s timings %s" % (i + 1, row.get("decode_tps"), json.dumps(row.get("timings"))))
    res["accept_samples"] = rows
    res["decode_tps"] = med([x.get("decode_tps") for x in rows])
    res["decode_tps_all"] = [x.get("decode_tps") for x in rows]
    # Any per-request speculation counters the server reports under `timings`.
    keys = sorted({k for x in rows for k in (x.get("timings") or {})})
    res["timing_keys"] = keys
    spec = {}
    for k in keys:
        vals = [(x.get("timings") or {}).get(k) for x in rows]
        if isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool) and any(
                s in k.lower() for s in ("draft", "accept", "spec", "mtp")):
            spec[k] = {"median": med(vals), "all": vals}
    res["speculation_counters"] = spec


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:19338")
    parser.add_argument("--model-id", default="inkling2-mini")
    parser.add_argument("--quant", default="IQ4_NL")
    parser.add_argument("--phases", default="pp_tg")
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--pp", default="512")
    parser.add_argument("--tg", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    server = bench.Server(args.base_url, args.model_id)
    res = {"tag": args.tag, "name": args.tag, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "time_ns": time.time_ns(),
           "node": os.uname().nodename, "quant": args.quant, "flags": [], "base_url": args.base_url, "phases": args.phases}
    try:
        if not server.healthy():
            res.update(ok=False, error="server not healthy at %s" % args.base_url)
        else:
            for name in args.phases.split(","):
                if name == "pp_tg":
                    for pp in [int(x) for x in args.pp.split(",")]:
                        phase_pp_tg(server, res, pp, args.tg, args.reps)
                elif name == "quality":
                    phase_quality(server, res, args.max_tokens)
                elif name == "accept":
                    phase_accept(server, res, args.reps)
                else:
                    raise ValueError("unknown phase %s" % name)
            res["ok"] = "REQ_FAIL" not in res["flags"]
    except Exception as error:  # keep the partial result and its ledger line
        res.update(ok=False, error=repr(error))
        res["flags"].append("REQ_FAIL")
    if not bench.on_ac():
        res["flags"].append("ON_BATTERY")
        res["ok"] = False
    res["flags"] = sorted(set(res["flags"]))
    text = json.dumps(res, separators=(",", ":"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print("INKLING2_RESULT %s %s" % (args.tag, text), flush=True)
    bench.log("done %s ok=%s flags=%s" % (args.tag, res.get("ok"), res["flags"]))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
