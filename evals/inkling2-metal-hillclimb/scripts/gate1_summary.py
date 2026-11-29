#!/usr/bin/env python3
"""Gate 1 summary for the ANE acceleration goal (docs/design/SKIPPY_ANE_ACCELERATION_GOAL.md).

Aggregates the cached agent-step sessions with the c1/c4 bench, the GPU command-buffer
profile and the ceilings into one decision record. The headline is the suffix-prefill
share of cached agent-step model time: Gate 1's exit criterion says an early no-go for
an ANE prefill sidecar is recorded when that share is too small for the goal's 15%
step-latency acceptance target.

Derived arithmetic, clearly separated from measurements: with the published hybrid
reference factor of 1.38x prefill speedup (QVAC, Notion research document section 1),
the step-time ceiling on the gain is share x (1 - 1/1.38); the absolute bound is the
share itself (prefill becomes free). Both are upper bounds on what prefill offload can
deliver, not predictions.

  python3 gate1_summary.py --artifact-dir DIR --quant IQ4_NL --tag gate1_IQ4_NL --out FILE
"""
import argparse
import json
import os
import sys

REFERENCE_SPEEDUP = 1.38  # QVAC's reported hybrid prompt-rate factor; author-reported.


def load(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def pick(d, *keys):
    """First present key, or None; tolerates missing files."""
    if not isinstance(d, dict):
        return None
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--quant", default="IQ4_NL")
    parser.add_argument("--tag", default="gate1")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    q = args.quant
    d = args.artifact_dir

    agent = load(os.path.join(d, "agent_%s.json" % q))
    c1 = load(os.path.join(d, "bench_c1_%s.json" % q))
    c4 = load(os.path.join(d, "bench_c4_%s.json" % q))
    prof = load(os.path.join(d, "profile_%s.json" % q))
    ceil = load(os.path.join(d, "ceiling_%s.json" % q))

    res = {"tag": args.tag, "quant": q, "artifact_dir": d, "goal": "ANE acceleration goal, gate 1",
           "files": {name: os.path.basename(path) for name, path in (
               ("agent", os.path.join(d, "agent_%s.json" % q)),
               ("bench_c1", os.path.join(d, "bench_c1_%s.json" % q)),
               ("bench_c4", os.path.join(d, "bench_c4_%s.json" % q)),
               ("profile", os.path.join(d, "profile_%s.json" % q)),
               ("ceiling", os.path.join(d, "ceiling_%s.json" % q))) if os.path.isfile(path)}}

    if agent:
        share = pick(agent, "suffix_prefill_share")
        res["agent"] = {
            "warm_steps": pick(agent, "warm_steps"),
            "step_model_ms": pick(agent, "agent_step_model_ms"),
            "step_prompt_ms": pick(agent, "agent_step_prompt_ms"),
            "step_predicted_ms": pick(agent, "agent_step_predicted_ms"),
            "suffix_prefill_share": share,
            "decode_tps": pick(agent, "agent_decode_tps"),
            "cache_hit_ratio": pick(agent, "cache_hit_ratio"),
            "mem_peak_gib": pick(agent, "mem_peak_gib"),
            "flags": agent.get("flags"),
            "sessions": {name: {k: s.get(k) for k in (
                "steps_completed", "final_prompt_n", "step_model_ms", "prompt_ms", "predicted_ms",
                "prefill_share", "suffix_tps", "decode_tps", "cache_hit", "new_tokens",
                "completion_tokens", "wall_s")}
                for name, s in (agent.get("sessions") or {}).items()},
        }
        if isinstance(share, (int, float)):
            # Derived upper bounds (see module docstring); not measurements.
            res["derived"] = {
                "reference_speedup": REFERENCE_SPEEDUP,
                "step_gain_bound_at_reference": round(share * (1 - 1 / REFERENCE_SPEEDUP), 4),
                "step_gain_bound_prefill_free": round(share, 4),
                "acceptance_target_step_reduction": 0.15,
            }
    if c1:
        res["bench_c1"] = {
            "decode_tps": pick(c1, "c1_decode"), "wall_decode_tps": pick(c1, "c1_wall_decode"),
            "prefill_2048_tps": pick(c1, "prefill_2048"), "prefill_8192_tps": pick(c1, "prefill_8192"),
            "ttft_ms": pick(c1, "ttft_ms"), "mem_peak_gib": pick(c1, "mem_peak_gib"),
            "flags": c1.get("flags"),
        }
    if c4:
        res["bench_c4"] = {"aggregate_tps": pick(c4, "c4_aggregate"),
                           "per_stream_tps": pick(c4, "c4_per_stream"), "flags": c4.get("flags")}
    if prof:
        by_class = prof.get("by_class") or {}
        total_ms = sum(v.get("ms_per_step", 0.0) for v in by_class.values()) or None
        res["profile"] = {
            "decode_step_count": pick(prof, "decode_step_count"),
            "per_step": prof.get("per_step"),
            "by_class_ms": {k: round(v.get("ms_per_step", 0.0), 3) for k, v in sorted(
                by_class.items(), key=lambda kv: -kv[1].get("ms_per_step", 0.0))},
            "by_class_share": {k: round(v.get("ms_per_step", 0.0) / total_ms, 4) for k, v in sorted(
                by_class.items(), key=lambda kv: -kv[1].get("ms_per_step", 0.0))} if total_ms else None,
            "by_signature_top": [
                {k: s.get(k) for k in ("rank", "class", "nodes_per_buffer", "input_mb_per_buffer",
                                       "buffers_per_step", "ms_per_step", "ms_per_buffer", "share_gpu_pct")}
                for s in (prof.get("by_signature") or [])[:8]],
        }
    if ceil:
        res["ceiling_ledger"] = ceil.get("ledger")

    text = json.dumps(res, separators=(",", ":"))
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print("INKLING2_RESULT %s %s" % (args.tag, text), flush=True)

    a = res.get("agent") or {}
    print("gate1 agent steps: %s warm steps, median model %s ms/step, suffix prefill share %s, "
          "cache hit %s" % (a.get("warm_steps"), a.get("step_model_ms"), a.get("suffix_prefill_share"),
                            a.get("cache_hit_ratio")))
    for name, s in (a.get("sessions") or {}).items():
        print("gate1 session %s: %s steps to %s tokens, model %s ms/step (prefill %s ms, share %s), "
              "decode %s tok/s" % (name, s.get("steps_completed"), s.get("final_prompt_n"),
                                   s.get("step_model_ms"), s.get("prompt_ms"), s.get("prefill_share"),
                                   s.get("decode_tps")))
    if res.get("derived"):
        dv = res["derived"]
        print("gate1 derived bounds: at %.2fx reference prefill speedup, step time falls at most %.1f%%; "
              "with prefill free, at most %.1f%% (acceptance target 15%%)" % (
                  dv["reference_speedup"], 100 * dv["step_gain_bound_at_reference"],
                  100 * dv["step_gain_bound_prefill_free"]))
    if res.get("profile", {}).get("by_class_share"):
        print("gate1 decode op-class shares: %s" % res["profile"]["by_class_share"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
