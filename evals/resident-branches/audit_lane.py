"""Check the public Rust lane transcript and summarize fresh forks."""

import json
import statistics
import sys
from pathlib import Path


def audit(path):
    lines = path.read_text().splitlines()
    assert any("one_lane_diverges_restores_and_reclaims ... ok" in s for s in lines)
    predictions = []
    for label in ("REFERENCE", "RESUMED"):
        (row,) = [line for line in lines if line.startswith(label + " ")]
        predictions.append(json.loads(row.split(" ", 1)[1]))
    assert predictions[0] == predictions[1] and len(predictions[0]) == 32
    assert all(type(n) is int and n >= 0 for n in predictions[0])
    groups = {}
    for line in lines:
        if line.startswith("FORK_NS "):
            _, depth, trial, ns = line.split()
            samples = groups.setdefault(int(depth), {})
            assert int(trial) not in samples and int(ns) > 0
            samples[int(trial)] = int(ns) / 1_000_000
    assert sorted(groups) == [8192, 32768, 46779, 64512]
    rows = []
    for depth, samples in sorted(groups.items()):
        assert sorted(samples) == list(range(100))
        values = sorted(samples.values())
        rows.append(
            {
                "tokens": depth,
                "fork_median_ms": statistics.median(values),
                "fork_p95_ms": values[94],
                "fork_max_ms": values[-1],
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
