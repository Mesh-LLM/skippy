"""Check paired branch exports, cold replay and optional chain rollover."""

import json
import statistics
import sys
from pathlib import Path


def events(log):
    lines = Path(log).read_text().splitlines()
    results = [line for line in lines if line.startswith("test result:")]
    if len(results) != 1 or not results[0].startswith("test result: ok. 1 passed; 0 failed;"):
        raise ValueError("expected one completed hardware test")
    return lines


def tokens(text, count):
    row = json.loads(text)
    if len(row) != count or any(type(n) is not int or n < 0 for n in row):
        raise ValueError("incomplete prediction stream")
    return row


def rollover(log, reference, candidate):
    lines = events(log)
    depths = [list(map(int, line.split()[1:])) for line in lines if line.startswith("DEPTH ")]
    if [d for d, _, _ in depths] != list(range(1, 11)):
        raise ValueError("incomplete checkpoint chain")
    for depth, copied, size in depths:
        if not 0 < copied <= size or (depth == 9) != (copied == size):
            raise ValueError("wrong chain rollover")
    for name, rows in (("SESSION_REFERENCE", reference), ("SESSION_ACTUAL", candidate)):
        (line,) = [s for s in lines if s.startswith(name + " ")]
        rows.append(tokens(line.split(" ", 1)[1], 32))


def audit(output, log, chain=None):
    lines = events(log)
    (stats,) = [s for s in lines if s.startswith("FANOUT ")]
    prefix, count, cells, logical, physical = map(int, stats.split()[1:])
    if (prefix, count) not in ((4109, 8), (49152, 2)) or cells != prefix or not 0 < physical < logical:
        raise ValueError("invalid fanout or occupancy")
    captures = [s.split(" ", 7) for s in lines if s.startswith("CAPTURE ")]
    if len(captures) != 2 * count:
        raise ValueError("incomplete pair")
    reference, candidate = [], []
    metrics = dict(prefix=prefix, children=count, logical_bytes=logical, host_bytes=physical)
    for index, row in enumerate(captures):
        _, child, inherits, copied, size, duration, used, predictions = row
        i = index // 2
        delta = (index + i) % 2 == 1
        if int(child) != i or inherits != str(delta).lower() or int(used) != prefix + 32:
            raise ValueError("wrong arm, order or KV occupancy")
        if not 0 < int(copied) <= int(size) or (int(copied) < int(size)) != delta:
            raise ValueError("unexpected export extent")
        if int(duration) <= 0 or size != captures[index ^ 1][4]:
            raise ValueError("invalid duration or unmatched image")
        arm = "delta" if delta else "root"
        metrics[f"{arm}_{i}_ms"] = int(duration) / 1e6
        metrics[f"{arm}_{i}_bytes"] = int(copied)
        (candidate if delta else reference).append(tokens(predictions, 17))
    replay = [tokens(line[7:], 17) for line in lines if line.startswith("REPLAY ")]
    reference.extend(reference[::-1])
    candidate.extend(replay)
    if chain:
        rollover(chain, reference, candidate)
    if reference != candidate:
        raise ValueError("mismatched continuation")
    for arm in ("root", "delta"):
        metrics[arm + "_median_ms"] = statistics.median(metrics[f"{arm}_{i}_ms"] for i in range(count))
    metrics["matching_predictions"] = sum(map(len, reference))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("reference", reference), ("candidate", candidate)):
        (output / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))
    return metrics


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), *sys.argv[2:]), indent=2))
