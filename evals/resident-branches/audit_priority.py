"""Audit both sides of each fixed-rate replay, including work after the last reply."""

import json
import math
import statistics
import sys
from pathlib import Path


def arm(lines, label):
    def rows(kind):
        return [
            list(map(int, line.split()[2:]))
            for line in lines if line.startswith(f"{kind} {label} ")
        ]

    arrivals = rows("ARRIVAL")
    chunks = rows("CHUNK")
    ((total, final_cells),) = rows("STREAM_END")
    if [row[0] for row in arrivals] != list(range(64)):
        raise ValueError("missing or reordered foreground arrivals")
    if [row[1] for row in chunks] != list(range(1, 17)):
        raise ValueError("missing or reordered background chunks")
    for turn, wait, elapsed, _, cells in arrivals:
        if not 0 <= wait <= elapsed <= total - turn * 150_000_000 or cells <= 0:
            raise ValueError("invalid foreground timing or occupancy")
    for turn, number, _, finish in chunks:
        earliest = number * 4 - 1
        if not earliest <= turn < 64 or (label == "true" and turn != earliest):
            raise ValueError("wrong background release schedule")
        if not turn * 150_000_000 + arrivals[turn][2] <= finish <= total:
            raise ValueError("background execution outside the measured interval")
        if turn < 63 and finish > (turn + 1) * 150_000_000 + arrivals[turn + 1][1]:
            raise ValueError("chunk completed after the next foreground start")
    times = sorted(row[2] / 1e6 for row in arrivals)
    metrics = {
        "p50_ms": statistics.median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "worst_ms": max(times),
        "under_2s": sum(t < 2000 for t in times),
        "worst_wait_ms": max(row[1] for row in arrivals) / 1e6,
        "mean_service_ms": statistics.mean((r[2] - r[1]) / 1e6 for r in arrivals),
        "foreground_ms": 63 * 150 + arrivals[-1][2] / 1e6,
        "total_ms": total / 1e6,
        "early_chunks": sum(row[0] < 63 for row in chunks),
        "first_chunk_ms": chunks[0][3] / 1e6,
        "peak_sampled_cells": max(row[4] for row in arrivals),
        "final_cells": final_cells,
    }
    return metrics, [[row[3] for row in arrivals], [row[2] for row in chunks]]


def audit(output, logs):
    samples = []
    traces = {"eager": [], "priority": []}
    for log in logs:
        lines = log.read_text().splitlines()
        (result,) = [line for line in lines if line.startswith("test result:")]
        if not result.startswith("test result: ok. 1 passed; 0 failed"):
            raise ValueError("incomplete pair")
        labels = [line.split()[1] for line in lines if line.startswith("STREAM_END ")]
        if sorted(labels) != ["priority", "true"]:
            raise ValueError("expected one eager and one priority arm")
        sample = {"order": "AB" if labels[0] == "true" else "BA"}
        for label in labels:
            name = "eager" if label == "true" else "priority"
            sample[name], tokens = arm(lines, label)
            traces[name].extend(tokens)
        if sample["eager"]["final_cells"] != sample["priority"]["final_cells"]:
            raise ValueError("occupancy drift after release")
        samples.append(sample)
    if not samples or traces["eager"] != traces["priority"]:
        raise ValueError("unpaired or divergent predictions")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in traces.items():
        (output / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return samples


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), list(map(Path, sys.argv[2:]))), indent=2))
