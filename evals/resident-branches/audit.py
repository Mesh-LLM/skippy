"""Audit a one-lane native branch run. Timing samples are microseconds."""
import json
import math
import statistics
import sys
from pathlib import Path


def audit(path):
    lines = path.read_text().splitlines()
    assert lines.count("BRANCH_ISOLATION PASS") == 1
    assert "BRANCH_CAPS bits=31" in lines
    for label in ("right-after-left", "left-after-right"):
        row, = [s for s in lines if s.startswith(f"FULL_VOCAB label={label} ")]
        fields = dict(item.split("=") for item in row.split()[1:])
        assert int(fields["steps"]) == 32 and float(fields["max_abs"]) <= 1e-6
    groups = {}
    for line in lines:
        if not line.startswith(("BRANCH_US ", "FULL_US ")):
            continue
        kind, depth, trial, size, *times = line.split()
        samples = groups.setdefault((kind, int(depth)), {})
        assert int(trial) not in samples
        assert len(times) == (4 if kind == "BRANCH_US" else 1)
        values = [float(v) / 1000 for v in times]
        assert int(size) > 0 and all(math.isfinite(v) and v > 0 for v in values)
        samples[int(trial)] = (int(size), values)
    rows = []
    for depth in (8192, 32768, 46779, 64512):
        row = {"tokens": depth}
        for kind, names, stride in [
            ("FULL_US", ["export"], 20),
            ("BRANCH_US", ["freeze", "first_write", "restore", "release"], 1),
        ]:
            samples = groups.pop((kind, depth))
            assert sorted(samples) == list(range(0, 100, stride))
            size, = {s[0] for s in samples.values()}
            row[names[0] + "_bytes"] = size
            for i, name in enumerate(names):
                values = sorted(s[1][i] for s in samples.values())
                row[name + "_median_ms"] = statistics.median(values)
                if stride == 1:
                    row[name + "_p95_ms"] = values[94]
        rows.append(row)
    assert not groups
    return rows


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
