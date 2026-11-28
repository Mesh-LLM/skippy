"""Independent main/main release-client sizing; deliberately no final verdict."""

import math
from statistics import fmean, stdev

from .ci_artifacts import read_json
from .inference_client import ROOT

REGISTRATION = ROOT / "ci/inference-client-pilot.json"


def registration():
    return read_json(REGISTRATION)


def schedule(baseline, configuration):
    design = registration()
    if baseline != design["baseline_sha"] or configuration not in design["configurations"]:
        raise ValueError("client pilot requires registered baseline and configuration")
    return [{"experiment": "client", "round": pair, "arm": arm, "source_sha": baseline}
            for pair in range(design["pairs"])
            for arm in (("a", "b") if pair % 2 == 0 else ("b", "a"))]


def summarize(evidence):
    designs = schedule(evidence["baseline_sha"], evidence["configuration"])
    if (evidence["registration"] != registration() or len(evidence["runs"]) != len(designs)
            or any(any(run.get(k) != v for k, v in design.items())
                   or run["placements"] != evidence["placements"] or run["quality"] != "passed"
                   or run["samples"]["status"] != "passed"
                   for run, design in zip(evidence["runs"], designs))):
        raise ValueError("client pilot incomplete, reordered or changed allocation")
    values = {(r["round"], r["arm"]): r["samples"]["summaries"] for r in evidence["runs"]}
    results = []
    for shape in range(3):
        for metric in ("ttft_ms", "tpot_ms", "request_tok_s"):
            logs = [math.log(values[pair, "b"][shape][metric] / values[pair, "a"][shape][metric])
                    for pair in range(registration()["pairs"])]
            results.append({"shape": shape, "metric": metric, "paired_log_ratios": logs,
                            "log_ratio_mean": fmean(logs), "log_ratio_sd": stdev(logs)})
    return {"status": "sizing-only", "independent_pairs": registration()["pairs"],
            "endpoints": results, "final_round_count": None, "performance_verdict": "NOT RUN"}
