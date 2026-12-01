#!/usr/bin/env python3
"""Prepare HumanEval+ solutions and summarize paired benchmark verdicts."""
import argparse
import gzip
import json
import math
from pathlib import Path

HUMANEVAL_TASKS = 164
BFCL_TASKS = 200
MARGIN = 0.02


def jsonl(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream)


def unique(rows, key, n):
    keyed = {}
    for row in rows:
        task = row[key]
        if task in keyed:
            raise ValueError(f"duplicate task {task}")
        keyed[task] = row
    if len(keyed) != n:
        raise ValueError(f"expected {n} tasks, received {len(keyed)}")
    return keyed


def prepare(dataset, output, completions):
    with gzip.open(dataset, "rt") as stream:
        cases = unique((json.loads(line) for line in stream), "task_id", HUMANEVAL_TASKS)
    if completions is not None:
        predictions = unique(jsonl(completions), "task_id", HUMANEVAL_TASKS)
        if predictions.keys() != cases.keys():
            raise ValueError("unexpected HumanEval+ task IDs")
    with output.open("x") as stream:
        for task, case in cases.items():
            completion = predictions[task]["completion"] if completions else case["canonical_solution"]
            print(json.dumps({"task_id": task, "solution": case["prompt"] + completion}), file=stream)


def upper_exact(regressions, n):
    if regressions == n:
        return 1.0
    lower, upper = regressions / n, 1.0
    for _ in range(60):
        p = (lower + upper) / 2
        cdf = math.fsum(math.comb(n, k) * p**k * (1 - p)**(n - k) for k in range(regressions + 1))
        if cdf < 0.05:
            upper = p
        else:
            lower = p
    return upper


def compare(baseline, candidate):
    if baseline.keys() != candidate.keys():
        raise ValueError("paired tasks differ")
    n = len(baseline)
    regressions = [task for task in baseline if baseline[task] and not candidate[task]]
    gains = [task for task in baseline if candidate[task] and not baseline[task]]
    upper = upper_exact(len(regressions), n)
    net_loss = (len(regressions) - len(gains)) / n
    return {
        "n": n,
        "baseline_pass": sum(baseline.values()),
        "candidate_pass": sum(candidate.values()),
        "regressions": regressions,
        "gains": gains,
        "net_loss": net_loss,
        "gross_loss_upper_95": upper,
        "margin": MARGIN,
        "gate": "pass" if upper <= MARGIN else "observed_loss_over_margin" if net_loss > MARGIN else "unproven",
    }


def from_evalplus(path):
    with path.open() as stream:
        result = json.load(stream)
    rows = result["eval"]
    if len(rows) != HUMANEVAL_TASKS or any(len(completions) != 1 for completions in rows.values()):
        raise ValueError("expected exactly one scored completion per HumanEval+ task")
    return {task: row[0]["base_status"] == row[0]["plus_status"] == "pass" for task, row in rows.items()}


def from_bfcl(paths):
    by_arm = {}
    for path in paths:
        for row in jsonl(path):
            if type(row.get("valid")) is not bool:
                raise ValueError(f"{path}: BFCL verdict must be a boolean")
            by_arm.setdefault(row["arm"], []).append(row)
    outcomes = {
        arm: {task: row["valid"] for task, row in unique(rows, "id", BFCL_TASKS).items()}
        for arm, rows in by_arm.items()
    }
    expected = {f"multi_turn_base_{index}" for index in range(BFCL_TASKS)}
    for arm, rows in outcomes.items():
        if rows.keys() != expected:
            raise ValueError(f"{arm}: BFCL cases differ from the pinned base dataset")
    return outcomes


def coding_token_ids(paths):
    by_arm = {}
    for path in paths:
        rows = unique(jsonl(path), "task_id", HUMANEVAL_TASKS)
        names = {row["arm"] for row in rows.values()}
        if len(names) != 1:
            raise ValueError(f"expected one arm in {path}")
        arm = names.pop()
        if arm in by_arm:
            raise ValueError(f"duplicate arm {arm}")
        by_arm[arm] = {task: row["prompt_ids"] for task, row in rows.items()}
    reference = by_arm["native"]
    for arm, prompts in by_arm.items():
        if prompts != reference:
            raise ValueError(f"{arm}: prompt tokens do not match native")


def report(args):
    coding_token_ids(args.raw_coding)
    coding = {
        arm: from_evalplus(path) for arm, path in (
            ("native", args.native), ("g64-core", args.g64), ("gsq-rco-iq3-s", args.gsq),
        )
    }
    tools = from_bfcl(args.bfcl)
    pairs = [("native", "g64-core"), ("gsq-rco-iq3-s", "g64-core"), ("native", "gsq-rco-iq3-s")]
    tool_pairs = pairs.copy()
    packed = "iq3-s-layer6-g64"
    matched_iq3 = "gsq-rco-iq3-s-m1"
    for label, path in ((packed, args.packed_bfcl), (matched_iq3, args.matched_iq3_bfcl)):
        if path is None:
            continue
        scored = from_bfcl([path])
        if scored.keys() != {label} or label in tools:
            raise ValueError(f"{path}: expected exactly the {label} arm")
        tools[label] = scored[label]
    if packed in tools:
        tool_pairs.extend((baseline, packed) for baseline in ("native", "g64-core", "gsq-rco-iq3-s"))
    if matched_iq3 in tools:
        tool_pairs.extend((("gsq-rco-iq3-s", matched_iq3), (matched_iq3, "g64-core")))
        if packed in tools:
            tool_pairs.append((matched_iq3, packed))
    result = {
        name: {f"{baseline}--{candidate}": compare(arms[baseline], arms[candidate])
               for baseline, candidate in comparisons}
        for name, arms, comparisons in (
            ("humaneval-plus", coding, pairs),
            ("bfcl-multi-turn-base", tools, tool_pairs),
        )
    }
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    setup = command.add_parser("prepare")
    setup.add_argument("dataset", type=Path)
    setup.add_argument("output", type=Path)
    setup.add_argument("--completions", type=Path)
    summary = command.add_parser("report")
    summary.add_argument("--raw-coding", nargs=3, type=Path, required=True)
    for arm in ("native", "g64", "gsq"):
        summary.add_argument(f"--{arm}", type=Path, required=True)
    summary.add_argument("--bfcl", nargs="+", type=Path, required=True)
    summary.add_argument("--packed-bfcl", type=Path)
    summary.add_argument("--matched-iq3-bfcl", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.dataset, args.output, args.completions)
    else:
        report(args)


if __name__ == "__main__":
    main()
