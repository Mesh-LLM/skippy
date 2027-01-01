"""Audit the scheduled tests and emit paired token traces for InferenceKit."""

import json
import math
import statistics
import sys
from pathlib import Path


def audit(logs, output):
    lines = []
    for path in logs:
        lines.extend(path.read_text().splitlines())
    results = [line.split() for line in lines if line.startswith("test result:")]
    if any(row[2] != "ok." for row in results) or sum(int(row[3]) for row in results) != 2:
        raise ValueError("expected two successful scheduled tests")
    reference, candidate, metrics = [], [], {}
    generations = [line for line in lines if line.startswith("GENERATE ")]
    if len(generations) != 4:
        raise ValueError("missing continuations")
    for name, row in zip(("live", "resident", "host", "disk"), generations, strict=True):
        _, blocks, proposed, suffix = row.split(" ", 3)
        committed, anchor = suffix.rsplit(" ", 1)
        tokens = json.loads(committed) + [int(anchor)]
        accepted = 32 - int(blocks)
        if (len(tokens) != 33 or not 1 <= int(blocks) <= 32
                or not 0 <= accepted <= int(proposed) or int(proposed) <= 0):
            raise ValueError(f"invalid {name} generation")
        metrics[name + "_accepted"] = accepted
        metrics[name + "_proposed"] = int(proposed)
        if name == "live":
            reference.extend([tokens] * 3)
        else:
            candidate.append(tokens)
    switches = [line.split() for line in lines if line.startswith("SWITCH ")]
    if [row[1] for row in switches] != ["Resident", "Host", "Disk"]:
        raise ValueError("wrong switch order")
    for _, tier, ns in switches:
        metrics[tier.lower() + "_switch_ms"] = int(ns) / 1e6
    for flag, name, traces in [("false", "control", reference), ("true", "mixed", candidate)]:
        rows = [list(map(int, line.split()[2:])) for line in lines
                if line.startswith(f"ARRIVAL {flag} ")]
        if [row[0] for row in rows] != list(range(64)):
            raise ValueError(f"missing or reordered {name} arrivals")
        if not all(0 <= wait <= elapsed and cells > 0 for _, wait, elapsed, _, cells in rows):
            raise ValueError(f"invalid {name} measurements")
        traces.append([row[3] for row in rows])
        times = sorted(row[2] / 1e6 for row in rows)
        (end,) = [line.split() for line in lines if line.startswith(f"STREAM_END {flag} ")]
        metrics.update({
            name + "_p50_ms": statistics.median(times),
            name + "_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
            name + "_max_ms": max(times),
            name + "_under_2s": sum(t < 2000 for t in times),
            name + "_max_queue_ms": max(row[1] for row in rows) / 1e6,
            name + "_max_sampled_cells": max(row[4] for row in rows),
            name + "_final_cells": int(end[3]),
            name + "_total_ms": int(end[2]) / 1e6,
        })
    output.mkdir(exist_ok=True, parents=True)
    for label, rows in [("reference", reference), ("candidate", candidate)]:
        (output / f"{label}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if metrics["control_final_cells"] != metrics["mixed_final_cells"]:
        raise ValueError("physical occupancy differs after branch release")
    if reference != candidate:
        raise ValueError("continuation or stream mismatch")
    return metrics


if __name__ == "__main__":
    print(json.dumps(audit([Path(p) for p in sys.argv[2:]], Path(sys.argv[1])), indent=2))
