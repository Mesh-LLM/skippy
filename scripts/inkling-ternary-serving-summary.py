#!/usr/bin/env python3
"""Summarize the six matched Inkling serving rounds by workload and arm."""

import argparse
import json
import math
from pathlib import Path
import random
import statistics

PREFILL = (512, 2048, 4096, 8192)
ROUNDS = range(1, 7)


def read_metrics(directory, arm, rnd, workload):
    path = directory / f"{arm}-r{rnd}.round.json"
    result = json.loads(path.read_text())
    if (result["arm"], result["round"], result["workload_sha256"]) != (arm, rnd, workload):
        raise ValueError(f"{path}: arm, round, or workload identity mismatch")
    c1, c4, prefill = (result[key] for key in ("c1", "c4", "prefill_and_ttft"))
    if len(c4) != 4 or tuple(row["prompt_tokens"] for row in prefill) != PREFILL:
        raise ValueError(f"{path}: unexpected c4 width or prefill buckets")
    requests = [c1, *c4, *prefill]
    if len({row["id"] for row in requests}) != len(requests):
        raise ValueError(f"{path}: duplicated request ID")
    for row, expected in zip(requests, [(1024, 1024)] * 5 + [(n, 1) for n in PREFILL]):
        if (row["prompt_tokens"], row["completion_tokens"]) != expected or row["cached_tokens"] != 0:
            raise ValueError(f"{path}: request {row['id']} used a different workload")
    loaded = result["loaded_after_warmup"]["footprint_bytes"]
    peak = result["memory_after_workload"]["peak_footprint_bytes"]
    if peak < loaded:
        raise ValueError(f"{path}: peak process footprint is below the loaded sample")

    metrics = {
        "c1_decode_tokens_per_second": c1["client_decode_tokens_per_second"],
        "c4_aggregate_decode_tokens_per_second": result["c4_client_decode_tokens_per_second"],
        "loaded_process_resident_bytes": result["loaded_after_warmup"]["resident_bytes"],
        "loaded_process_footprint_bytes": loaded,
        "peak_process_footprint_bytes": peak,
    }
    exit_report = directory / f"{arm}-r{rnd}.usage.json"
    if exit_report.is_file():
        usage = json.loads(exit_report.read_text())
        peak_resident = usage["peak_resident_bytes"]
        if usage["exit_code"] not in (0, -15) or peak_resident < max(
            metrics["loaded_process_resident_bytes"], result["memory_after_workload"]["resident_bytes"],
        ):
            raise ValueError(f"{exit_report}: invalid host peak resident evidence")
        metrics["peak_process_resident_bytes"] = peak_resident
    for row in prefill:
        bucket = row["prompt_tokens"]
        metrics[f"prefill_{bucket}_tokens_per_second"] = row["engine_prefill_tokens_per_second"]
        metrics[f"ttft_{bucket}_ms"] = row["ttft_ms"]
    if any(not math.isfinite(value) or value <= 0 for value in metrics.values()):
        raise ValueError(f"{path}: invalid measured quantity")
    return [row["id"] for row in requests], metrics


def paired_ratio(baseline, candidate):
    ratios = [alt / ref for ref, alt in zip(baseline, candidate)]
    rng = random.Random(42)
    draws = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(20000))
    return {
        "baseline_median": statistics.median(baseline),
        "comparison_median": statistics.median(candidate),
        "median_round_ratio": statistics.median(ratios),
        "percentile_bootstrap_95": [draws[499], draws[19499]],
        "round_ratios": ratios,
    }


def summarize(directory, baseline, comparison, workload):
    baseline_rounds, comparison_rounds = [], []
    for rnd in ROUNDS:
        left_ids, left = read_metrics(directory, baseline, rnd, workload)
        right_ids, right = read_metrics(directory, comparison, rnd, workload)
        if left_ids != right_ids:
            raise ValueError(f"round {rnd}: request sequence differs between the arms")
        baseline_rounds.append(left)
        comparison_rounds.append(right)
    names = baseline_rounds[0]
    if any(row.keys() != names.keys() for row in baseline_rounds + comparison_rounds):
        raise ValueError("matched rounds have different timing or memory instrumentation")
    metrics = {
        name: paired_ratio(
            [row[name] for row in baseline_rounds],
            [row[name] for row in comparison_rounds],
        )
        for name in names
    }
    return {
        "baseline": baseline, "comparison": comparison, "workload_sha256": workload,
        "rounds": len(ROUNDS), "ratio_direction": "comparison divided by baseline",
        "estimator": "median of paired round ratios with a paired percentile bootstrap",
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--workload-sha256", required=True)
    args = parser.parse_args()
    if args.baseline == args.comparison:
        parser.error("comparison must use two distinct arms")
    report = summarize(args.directory, args.baseline, args.comparison, args.workload_sha256)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
