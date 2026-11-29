#!/usr/bin/env python3
"""Extract INKLING2_RESULT records from a jianyang job log into artifact JSONs.

The inkling2-metal-baseline job does not retain its artifact directory
(templates.yaml retain: never); the INKLING2_RESULT lines in the job log are
the record. This script turns a saved `jy logs` transcript back into one JSON
file per tag under --out-dir, reassembling INKLING2_RESULT_PART chunks in
order, so gate1_summary.py and the other analysis scripts consume a fleet run
exactly like a local one.

  python3 fleet_log_extract.py target/inkling2-gate1-fleet.log \
      --out-dir target/inkling2-gate1-fleet

Jianyang log lines carry an `[out] ` / `[err] ` prefix; both are accepted.
A tag appearing more than once (requeued phase, retried attempt) keeps its
last complete record. Exit is non-zero if no records were extracted.
"""
import argparse
import json
import os
import re
import sys

RESULT = re.compile(r"^INKLING2_RESULT (\S+) ([\[{].*[\]}])$")
PARTS = re.compile(r"^INKLING2_RESULT_PARTS (\S+) (\d+)$")
PART = re.compile(r"^INKLING2_RESULT_PART (\S+) (\d+) (\d+) (.*)$")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    singles, parts, announced = {}, {}, {}
    with open(args.log, "r", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            for prefix in ("[out] ", "[err] "):
                if line.startswith(prefix):
                    line = line[len(prefix):]
                    break
            match = RESULT.match(line)
            if match:
                singles[match.group(1)] = match.group(2)
                continue
            match = PARTS.match(line)
            if match:
                announced[match.group(1)] = int(match.group(2))
                continue
            match = PART.match(line)
            if match:
                tag, index, count, chunk = match.groups()
                parts.setdefault(tag, {})[int(index)] = (int(count), chunk)

    os.makedirs(args.out_dir, exist_ok=True)
    written, failures = [], []
    for tag, payload in singles.items():
        if tag in parts:
            continue  # the split form is the complete record
        write(args.out_dir, tag, payload, written, failures)
    for tag, chunks in parts.items():
        ordered = [chunks[i] for i in sorted(chunks)]
        expected = ordered[0][0] if ordered else announced.get(tag, 0)
        if len(ordered) != expected or len(set(c[0] for c in ordered)) != 1:
            failures.append("%s: %d/%d parts" % (tag, len(ordered), expected))
            continue
        write(args.out_dir, tag, "".join(c[1] for c in ordered), written, failures)

    for name in written:
        print("extracted %s -> %s" % (name, os.path.join(args.out_dir, name)))
    for name in failures:
        print("FAILED %s" % name, file=sys.stderr)
    if failures or not written:
        print("no complete records extracted" if not written else "incomplete records present", file=sys.stderr)
        return 1
    return 0


def write(out_dir, tag, payload, written, failures):
    path = os.path.join(out_dir, tag + ".json")
    try:
        json.loads(payload)
    except ValueError as error:
        failures.append("%s: invalid JSON (%s)" % (tag, error))
        return
    with open(path, "w") as f:
        f.write(payload + "\n")
    written.append(tag + ".json")


if __name__ == "__main__":
    sys.exit(main())
