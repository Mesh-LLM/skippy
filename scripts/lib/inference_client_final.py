"""Registered final acquisition; refuses to run until sizing and count are frozen."""

import math
import random
import re
from statistics import fmean

from .ci_artifacts import read_json, write_json
from .inference_client import ROOT, measure as client_measure, verify as client_verify
from .inference_client_decision import EFFECT, PLACEBO, PRECISION, INTERVAL_METHOD, all_endpoints, critical_value, decide, paired_interval
from .inference_probe import measure as phase_measure, validate_evidence
from .inference_client_registration import validate_power_evidence, validate_placement

REGISTRATION = ROOT / "ci/inference-client-final.json"


def registration():
    return read_json(REGISTRATION)


def schedule(baseline, candidate, configuration, design=None):
    design = registration() if design is None else design
    config = design["configurations"].get(configuration, {})
    pairs = config.get("pairs_per_phase")
    fixed = {"material_effect": EFFECT, "maximum_pointwise_ci95_ratio_half_width": PRECISION,
             "placebo_ci95_band": list(PLACEBO), "interval_method": INTERVAL_METHOD,
             "critical_values": {str(df): critical_value(df) for df in (7, 9, 11)},
             "primary_metrics": {"ttft_ms": "lower", "tpot_ms": "lower", "request_tok_s": "higher"},
             "shapes": [0, 1, 2]}
    if any(design.get(k) != v for k, v in fixed.items()):
        raise ValueError("final client decision policy differs from registration")
    if (design["status"] != "registered" or baseline != design["baseline_sha"]
            or type(pairs) is not int or pairs < 16 or pairs % 4 or not config.get("planning_evidence")):
        raise ValueError("final client count and power plan must be registered before acquisition")
    # Reject an unverified critical before reservation/server starts, rather
    # than discovering an unsupported count during final summary collection.
    critical_value(pairs // 2 - 1)
    plan = config["planning_evidence"]
    validate_power_evidence(ROOT, configuration, baseline, config)
    scenarios = {(s["candidate_loss"], s["ab_sd_factor"]): s["modeled_joint_power_lower_bound"]
                 for s in plan["scenarios"]}
    if (plan["status"] != "feasible" or plan["pairs_per_phase"] != pairs
            or type(plan["estimated_duration_s"]) not in (int, float)
            or not math.isfinite(plan["estimated_duration_s"])
            or not 0 < plan["estimated_duration_s"] <= plan["maximum_duration_s"] <= 14400
            or len(plan["scenarios"]) != 6
            or set(scenarios) != {(loss, factor) for loss in (0, .005) for factor in (1, 1.5, 2)}
            or any(type(p) not in (int, float) or not math.isfinite(p) or not .9 <= p <= 1
                   for p in scenarios.values())):
        raise ValueError("final client power plan is insufficient or exceeds the lease")
    rng = random.Random(design["seed"])
    phase_orders = {}
    for order in range(2):
        shuffled = sorted((rng.random(), i % 2) for i in range(pairs // 2))
        phase_orders.update({2 * i + order: first for i, (_, first) in enumerate(shuffled)})
    result = []
    for block in range(pairs):
        phase_first = phase_orders[block]
        for phase in (("aa", "ab") if phase_first == 0 else ("ab", "aa")):
            for arm in (("a", "b") if block % 2 == 0 else ("b", "a")):
                result.append({"experiment": f"client-{phase}", "round": block, "arm": arm,
                               "source_sha": candidate if phase == "ab" and arm == "b" else baseline})
    return result


def measure(model, output):
    client_measure(model, output)
    # These requests cannot enter client timing or replace its independent
    # pairs. They expose server-phase changes without silently hiding a loss.
    for repetition in range(3):
        directory = output / f"phase-{repetition}"
        directory.mkdir()
        phase_measure(model, directory, repetition)
    write_json(output / "phase-diagnostics.json", phases(model, output))


def phases(model, output):
    values = []
    for repetition in range(3):
        path = output / f"phase-{repetition}" / "throughput-probe.json"
        responses = validate_evidence(read_json(path), model)
        values.extend({"shape": shape, "prompt_tokens": r["usage"]["prompt_tokens"],
                       "prefill_ms": r["timings"]["prompt_ms"],
                       "decode_ms": r["timings"]["predicted_ms"]} for shape, r in enumerate(responses))
    result = []
    for shape in range(3):
        selected = [v for v in values if v["shape"] == shape]
        if len({v["prompt_tokens"] for v in selected}) != 1:
            raise ValueError("phase diagnostic input shape changed")
        result.append({"shape": shape, "prompt_tokens": selected[0]["prompt_tokens"],
                       **{metric: fmean(v[metric] for v in selected) for metric in ("prefill_ms", "decode_ms")}})
    return result


def verify(model, output):
    result = client_verify(output, model)
    root = next((output / "inferencekit").glob("ev_*/evidence.json")).parent
    rows = [read_json(path) for path in sorted((root / "outputs/qualification").glob("shape-*/*.json"))]
    framing = {r["id"]: len(r["timings"]["event_ms"]) for r in rows}
    input_tokens = {r["bucket"]: r["usage"]["prompt_tokens"] for r in rows}
    phase_results = phases(model, output)
    if phase_results != read_json(output / "phase-diagnostics.json"):
        raise ValueError("phase diagnostic receipt differs from raw responses")
    return {"client": result, "framing": framing, "input_tokens": input_tokens, "phases": phase_results}


def validate_samples(samples, design):
    summaries = samples["client"]["summaries"]
    shapes = design["shapes"]
    if (len(summaries) != len(shapes) or [s["shape"] for s in summaries] != shapes
            or len(samples["phases"]) != len(shapes) or [s["shape"] for s in samples["phases"]] != shapes
            or set(samples["input_tokens"]) != {f"shape-{s}" for s in shapes}
            or any(type(n) is not int or n <= 0 for n in samples["input_tokens"].values())
            or set(samples["framing"]) != {f"r{r}-s{s}-measured" for r in range(3) for s in shapes}
            or any(type(n) is not int or n < 2 for n in samples["framing"].values())):
        raise ValueError("final client samples lack complete shape/token/framing evidence")
    for summary in summaries:
        if any(type(summary[m]) not in (int, float) or not math.isfinite(summary[m]) or summary[m] <= 0
               for m in design["primary_metrics"]):
            raise ValueError("final client summary metric must be positive and finite")


def summarize(evidence, design=None):
    design = registration() if design is None else design
    roles = {"leader", "worker"} if evidence["configuration"].endswith("-split") else {"leader"}
    placements, builds = evidence["placements"], evidence["builds"]
    if (evidence["schema_version"] != 1 or evidence["protocol"] != design["protocol"]
            or any(not re.fullmatch(r"[0-9a-f]{40}", evidence[k]) for k in ("source_sha", "baseline_sha"))
            or len(placements) != len(roles) or {p["role"] for p in placements} != roles
            or len({p["node"] for p in placements}) != len(roles)
            or len(builds) != len(roles) or {b["role"] for b in builds} != roles):
        raise ValueError("final client identity, placement or role provenance is incomplete")
    policies = []
    for build in builds:
        for name, sha in (("main", evidence["baseline_sha"]), ("candidate", evidence["source_sha"])):
            identity = build[name]
            if identity["stack_commit"] != sha or not re.fullmatch(r"[0-9a-f]{64}", identity["cli_sha256"]):
                raise ValueError("final client executable source identity mismatch")
            policies.append(identity["build_inputs"]["policy"])
    if any(p != policies[0] or p["cargo_profile"] != "release" or p["native_link"] != "static" for p in policies):
        raise ValueError("final client builds require identical release/static policies on every role")
    expected = schedule(evidence["baseline_sha"], evidence["source_sha"], evidence["configuration"], design)
    validate_placement(placements, design["configurations"][evidence["configuration"]])
    runs = evidence["runs"]
    if (evidence["registration"] != design or len(runs) != len(expected)
            or any(any(r.get(k) != v for k, v in d.items())
                   or r["placements"] != evidence["placements"] or r["quality"] != "passed"
                   or r["samples"]["client"]["status"] != "passed"
                   for r, d in zip(runs, expected))):
        raise ValueError("final client acquisition is incomplete, reordered or changed allocation")
    count = design["configurations"][evidence["configuration"]]["pairs_per_phase"]
    for run in runs:
        validate_samples(run["samples"], design)
    by_pair = {(r["experiment"], r["round"], r["arm"]): r["samples"] for r in runs}
    if len({tuple(sorted(r["samples"]["input_tokens"].items())) for r in runs}) != 1:
        raise ValueError("client prompt token shapes changed between source arms")
    decisions, diagnostics = [], []
    for shape in design["shapes"]:
        for metric, direction in design["primary_metrics"].items():
            intervals = {}
            framing_ok = True
            for phase in ("aa", "ab"):
                logs = []
                for block in range(count):
                    a, b = (by_pair[f"client-{phase}", block, arm] for arm in ("a", "b"))
                    relevant = lambda v: {k: n for k, n in v["framing"].items() if f"-s{shape}-" in k}
                    framing_ok &= relevant(a) == relevant(b)
                    values = [v["client"]["summaries"][shape][metric] for v in (a, b)]
                    logs.append(math.log(values[1] / values[0]))
                intervals[phase] = paired_interval(logs)
            decision = decide(intervals["ab"], intervals["aa"], direction)
            if metric == "tpot_ms" and not framing_ok:
                decision.update(claim_verdict="UNPROVEN", comparison="incompatible_event_framing")
            absolute = {arm: math.exp(fmean(math.log(by_pair["client-ab", block, arm]["client"]["summaries"][shape][metric])
                                            for block in range(count))) for arm in ("a", "b")}
            decisions.append({"shape": shape, "metric": metric, "direction": direction,
                              "main": absolute["a"], "candidate": absolute["b"],
                              "aa": intervals["aa"], "ab": intervals["ab"], **decision})
        for metric in ("prefill_ms", "decode_ms"):
            if len({r["samples"]["phases"][shape]["prompt_tokens"] for r in runs}) != 1:
                raise ValueError("phase diagnostic input tokens changed between arms")
            ratios = {phase: [math.log(by_pair[f"client-{phase}", r, "b"]["phases"][shape][metric] /
                                      by_pair[f"client-{phase}", r, "a"]["phases"][shape][metric])
                              for r in range(count)] for phase in ("aa", "ab")}
            diagnostics.append({"shape": shape, "metric": metric, "scope": "server phase diagnostic",
                                **{phase: paired_interval(values)
                                   for phase, values in ratios.items()}})
    return {"claim_verdict": all_endpoints(decisions), "client_endpoints": decisions,
            "server_phase_diagnostics": diagnostics, "scope": design["scope"]}
