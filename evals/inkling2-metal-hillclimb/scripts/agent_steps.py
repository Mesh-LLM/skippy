#!/usr/bin/env python3
"""Cached multi-step agent-session bench against a running Skippy OpenAI endpoint.
Standard library only (Python >= 3.9); imports the shared helpers from bench.py.

Gate 1 of the ANE acceleration goal (docs/design/SKIPPY_ANE_ACCELERATION_GOAL.md):
the primary metric is model time from tool-result arrival to the next complete
model action, per agent step, with the prefix cache retained across steps. Each
session grows one conversation: the model produces the next action, a
deterministic tool result is appended, and the following request must reuse the
cached prefix. Token counts come from the server's usage/timings, never from
client-side counting; one ledger line per run, as in bench.py.

Session shapes cover the goal's workload table: small tool replies (8k), search
results (32k) and large file reads (64k). Step 0 is the cold prefix and is kept
out of the warm-step statistics.

  python3 agent_steps.py --base-url http://127.0.0.1:19337 --model-id inkling2-mini \
      --quant IQ4_NL --server-pid PID --sessions 8k,32k,64k --tag agent_IQ4_NL --out FILE
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from bench import RssWatch, Server, decode_tps, log, looping, median_or_none, text, words_for

# An agent-style system prompt: brief reasoning, then exactly one next action.
SYSTEM_AGENT = (
    "You are a coding agent working inside a repository. Think briefly about the tool "
    "output, then answer with exactly one next action: a shell command in a fenced code "
    "block, or a short final answer when the task is done."
)
TASK = (
    "Find and fix the intermittent latency spikes in the request path of the service in "
    "this repository. Use the tool output after each of your actions to decide the next step."
)
MAX_TOKENS_DEFAULT = 384

# Stable per-session seed offsets: tool results must be identical across runs.
SESSION_INDEX = {"8k": 0, "32k": 1, "64k": 2}

# Retained-context classes from the goal's workload table. `suffix` is the target
# token count of the per-step tool result; `file_reads` replaces specific 1-based
# steps with a large file read. Session totals include the generated actions, so
# the 8k class ends near 10k and the 64k class near 60k tokens; actuals are reported.
PROFILES = {
    "8k": {"steps": 14, "suffix": 384},
    "32k": {"steps": 16, "suffix": 1536},
    "64k": {"steps": 18, "suffix": 2560, "file_reads": {5: 6144, 12: 6144}},
}


def tool_result(seed, n_sentences):
    body = text(seed, n_sentences)
    return "Tool output (exit 0):\n```\n" + body + "\n```"


def step_row(step, r):
    """One warm step, from the server's own timings."""
    prompt_n = r.get("prompt_n") or r.get("prompt_tokens")
    cached = r.get("cached_tokens") or 0
    new_tokens = (prompt_n - cached) if prompt_n is not None else None
    prompt_ms = r.get("prompt_ms")
    predicted_ms = r.get("predicted_ms")
    model_ms = (prompt_ms + predicted_ms) if (prompt_ms is not None and predicted_ms is not None) else None
    row = {
        "step": step, "status": r.get("status"), "prompt_n": prompt_n, "cached_tokens": r.get("cached_tokens"),
        "new_tokens": new_tokens, "prompt_ms": prompt_ms, "predicted_n": r.get("predicted_n"),
        "predicted_ms": predicted_ms, "completion_tokens": r.get("completion_tokens"),
        "finish_reason": r.get("finish_reason"), "wall_s": r.get("wall_s"),
        "step_model_ms": model_ms,
        "prefill_share": round(prompt_ms / model_ms, 4) if model_ms else None,
        "suffix_tps": round(new_tokens / prompt_ms * 1000.0, 1)
        if (new_tokens and prompt_ms) else None,
        "decode_tps": decode_tps(r),
        "cache_hit": round(cached / prompt_n, 4) if prompt_n else None,
    }
    return row


def run_session(server, res, name, spec, max_tokens):
    rows = []
    messages = [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": TASK}]
    log("session %s: cold prefix" % name)
    r = server.chat_messages(messages, max_tokens, ignore_eos=False)
    if r.get("status") != 200:
        res["flags"].append("REQ_FAIL")
        log("session %s: cold request failed (%s)" % (name, r.get("error")))
        return {"error": repr(r.get("error")), "steps_completed": 0}
    cold = {
        "prompt_n": r.get("prompt_n"), "cached_tokens": r.get("cached_tokens"),
        "prompt_ms": r.get("prompt_ms"), "predicted_ms": r.get("predicted_ms"),
        "completion_tokens": r.get("completion_tokens"), "wall_s": r.get("wall_s"),
    }
    action = r.get("text") or r.get("reasoning") or "(no action)"

    file_reads = spec.get("file_reads", {})
    for step in range(1, spec["steps"] + 1):
        suffix_target = file_reads.get(step, spec["suffix"])
        n = res["_suffix_words"][suffix_target]
        messages.append({"role": "assistant", "content": action})
        messages.append({"role": "user", "content": tool_result(90000 + SESSION_INDEX[name] * 100 + step, n)})
        t_send = time.perf_counter()
        r = server.chat_messages(messages, max_tokens, ignore_eos=False)
        if r.get("status") != 200:
            res["flags"].append("REQ_FAIL")
            log("session %s step %d failed (%s)" % (name, step, r.get("error")))
            break
        row = step_row(step, r)
        row["send_to_complete_s"] = round(time.perf_counter() - t_send, 4)
        rows.append(row)
        if row.get("cache_hit") in (None, 0):
            res["flags"].append("CACHE_MISS")
        action = r.get("text") or r.get("reasoning") or "(no action)"
        log("session %s step %d: prompt %s (%s new), prefill %s ms, decode %s ms, %s tok/s, "
            "cache hit %s" % (name, step, row["prompt_n"], row["new_tokens"], row["prompt_ms"],
                              row["predicted_ms"], row["decode_tps"], row["cache_hit"]))

    warm = rows  # every recorded row follows a tool result; the cold step is not in rows
    summary = {
        "steps_requested": spec["steps"], "steps_completed": len(rows),
        "suffix_target_tokens": spec["suffix"], "file_read_steps": sorted(file_reads),
        "max_tokens": max_tokens, "cold": cold, "rows": rows,
        "final_prompt_n": rows[-1]["prompt_n"] if rows else cold.get("prompt_n"),
        "step_model_ms": median_or_none([x["step_model_ms"] for x in warm]),
        "prompt_ms": median_or_none([x["prompt_ms"] for x in warm]),
        "predicted_ms": median_or_none([x["predicted_ms"] for x in warm]),
        "prefill_share": median_or_none([x["prefill_share"] for x in warm]),
        "suffix_tps": median_or_none([x["suffix_tps"] for x in warm]),
        "decode_tps": median_or_none([x["decode_tps"] for x in warm]),
        "cache_hit": median_or_none([x["cache_hit"] for x in warm]),
        "new_tokens": median_or_none([x["new_tokens"] for x in warm]),
        "completion_tokens": median_or_none([x["completion_tokens"] for x in warm]),
        "wall_s": median_or_none([x["wall_s"] for x in warm]),
    }
    body = action or ""
    if looping(body):
        res["flags"].append("LOOP")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:19337")
    parser.add_argument("--model-id", default="inkling2-mini")
    parser.add_argument("--quant", default="")
    parser.add_argument("--node", default=os.uname().nodename)
    parser.add_argument("--sessions", default="8k,32k,64k")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS_DEFAULT)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--tag", default="agent")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    server = Server(args.base_url, args.model_id)
    res = {"tag": args.tag, "name": args.tag, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "time_ns": time.time_ns(), "node": args.node, "quant": args.quant, "flags": [],
           "base_url": args.base_url, "model_id": args.model_id, "sessions_arg": args.sessions,
           "goal": "ANE acceleration goal gate 1: cached agent-step latency"}
    if not server.healthy():
        res.update(ok=False, error="server not healthy at %s" % args.base_url)
        return bench.finish(res, None, args)
    watch = RssWatch(args.server_pid) if args.server_pid else None
    if watch:
        watch.start()
    try:
        server.chat("Say hello.", 32, ignore_eos=True)  # warm-up, not measured
        # Calibrate sentence counts once per distinct suffix size.
        res["_suffix_words"] = {}
        for name in args.sessions.split(","):
            spec = PROFILES[name]
            for target in sorted(set([spec["suffix"]] + list(spec.get("file_reads", {}).values()))):
                if target not in res["_suffix_words"]:
                    res["_suffix_words"][target] = words_for(server, target)
        res["sessions"] = {}
        for name in args.sessions.split(","):
            res["sessions"][name] = run_session(server, res, name, PROFILES[name], args.max_tokens)
        res.pop("_suffix_words")
        warm_rows = [row for s in res["sessions"].values() for row in s.get("rows", [])]
        res["warm_steps"] = len(warm_rows)
        res["agent_step_model_ms"] = median_or_none([x["step_model_ms"] for x in warm_rows])
        res["agent_step_prompt_ms"] = median_or_none([x["prompt_ms"] for x in warm_rows])
        res["agent_step_predicted_ms"] = median_or_none([x["predicted_ms"] for x in warm_rows])
        res["suffix_prefill_share"] = median_or_none([x["prefill_share"] for x in warm_rows])
        res["agent_decode_tps"] = median_or_none([x["decode_tps"] for x in warm_rows])
        res["cache_hit_ratio"] = median_or_none([x["cache_hit"] for x in warm_rows])
        res["ok"] = "REQ_FAIL" not in res["flags"]
        log("agent steps: %d warm steps, median model %s ms (prefill share %s), decode %s tok/s, "
            "cache hit %s" % (res["warm_steps"], res["agent_step_model_ms"],
                              res["suffix_prefill_share"], res["agent_decode_tps"], res["cache_hit_ratio"]))
    except Exception as error:  # keep the partial result and its ledger line
        res.pop("_suffix_words", None)
        res.update(ok=False, error=repr(error))
        res["flags"].append("REQ_FAIL")
    return bench.finish(res, watch, args)


if __name__ == "__main__":
    sys.exit(main())
