"""Recompute tiered results and produce paired token files for InferenceKit."""

import json
import statistics
import sys
from pathlib import Path


def audit(log, output, *, legacy=False):
    lines = log.read_text().splitlines()
    if not any(line.startswith("test result: ok. 1 passed; 0 failed") for line in lines):
        raise ValueError("incomplete tiered test")

    def single(label):
        (row,) = [line.removeprefix(label + " ") for line in lines if line.startswith(label + " ")]
        return row

    def samples(label, tier, count):
        rows = [line.split() for line in lines if line.startswith(f"{label} {tier} ")]
        if [int(row[2]) for row in rows] != list(range(count)):
            raise ValueError(f"missing or duplicate {tier} {label}")
        return [int(row[3]) for row in rows]

    reference = json.loads(single("TIER_REFERENCE"))
    if len(reference) != 32:
        raise ValueError("incomplete reference")
    results = {}
    actual = []
    for tier in ["Resident", "Host", "Disk"]:
        times = samples("RESTORE_NS", tier, 5)
        clones = samples("CLONE_1000_NS", tier, 20)
        results[tier + "_switch_median_ms"] = statistics.median(times) / 1e6
        results[tier + "_switch_max_ms"] = max(times) / 1e6
        results[tier + "_clone_median_ns"] = statistics.median(clones) / 1000
        for trial in range(5):
            actual.append(json.loads(single(f"TIER_ACTUAL {tier} {trial}")))
    actual.append(json.loads(single("TIER_ACTUAL Reopen 0")))
    direct = [reference] * 5 + [json.loads(single(f"DIRECT {i}")) for i in range(11)]
    if actual != direct or any(len(row) != 32 for row in actual):
        raise ValueError("unmatched direct import")
    matches = [int(line.split()[1]) for line in lines if line.startswith("BYTE_MATCH ")]
    first, host, shared = map(int, single("SHARING").split())
    logical, disk_first, disk, before, after = map(int, single("SEGMENTS").split())
    if not (0 < first < host < logical and 0 < disk_first < disk < logical and before < after):
        raise ValueError("unexpected storage amplification")
    child_matches = [] if legacy else [logical - first] * 2
    if matches != child_matches + [first] * 11:
        raise ValueError("missing byte comparisons")
    if logical - host != shared:
        raise ValueError("inconsistent host sharing")
    results.update(
        direct_matched_predictions=32 * len(actual),
        uninterrupted_matched_predictions=sum(
            a == b for row in actual for a, b in zip(row, reference)
        ),
        uninterrupted_matched_sequences=actual.count(reference),
        exact_state_matches=len(matches),
        first_offload_ms=int(single("OFFLOAD_NS")) / 1e6,
        host_first_bytes=first,
        host_pair_bytes=host,
        shared_bytes=shared,
        logical_bytes=logical,
        disk_first_bytes=disk_first,
        disk_pair_bytes=disk,
        first_segments=before,
        pair_segments=after,
    )
    if any(line.startswith("CHILD_SAVE_NS ") for line in lines):
        results["child_save_ms"] = int(single("CHILD_SAVE_NS")) / 1e6
    label = "REUSED_BYTES" if legacy else "SUFFIX_BUFFER"
    if any(line.startswith(label + " ") for line in lines):
        length, capacity = map(int, single(label).split())
        if not 0 < length <= capacity or host + capacity > 512 << 20:
            raise ValueError("export buffer exceeds the test mirror budget")
        results["retained_capacity_bytes"] = capacity
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("reference", [reference] * len(actual)), ("candidate", actual), ("direct", direct)]:
        (output / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return results


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--legacy-full-child"]):
        raise ValueError("unexpected tiered audit arguments")
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2]), legacy=len(sys.argv) == 4), indent=2))
