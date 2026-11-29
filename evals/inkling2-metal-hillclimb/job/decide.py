#!/usr/bin/env python3
"""Decide candidate 1 acceptance from the quality-gate job logs.

Compares the 20-prompt greedy digest of the base-equivalent control (branch
inkling2-metal-hillclimb-base: pre-existing fusions on, patch 0060 absent) with
the candidate digest from job_pvf3896gax5x95k (d82f3fc6...). Equal digests mean
the row L2-clip fusions are bit-exact on the M3 Ultra and the gate passes.

Usage: decide.py <base-job-id> [--candidate-digest d82f3fc6...]
"""
import argparse
import json
import os
import re
import subprocess
import sys

CANDIDATE_DIGEST = "d82f3fc6b2b359cfd53c77624f15bd2f814356fb3a0bfeb259d2cef2aae90dc2"


def job_log(job_id):
    out = subprocess.run(["jy", "logs", job_id], capture_output=True, text=True).stdout
    return out


def digests(log):
    found = {}
    for line in log.splitlines():
        m = re.match(r"\[out\] INKLING2_Q_DIGEST (\S+) (\S+)", line)
        if m:
            found[m.group(1)] = m.group(2)
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job_id")
    p.add_argument("--candidate-digest", default=CANDIDATE_DIGEST)
    args = p.parse_args()

    log = job_log(args.job_id)
    ds = digests(log)
    print("digests:", json.dumps(ds, indent=1))

    if not ds:
        print("VERDICT: INCOMPLETE - no digests in job log yet")
        return 2

    base = ds.get("ab_cand")
    if not base:
        print("VERDICT: INCOMPLETE - base-equivalent candidate digest missing")
        return 2

    if base == args.candidate_digest:
        print("VERDICT: ACCEPT - base-equivalent control matches the candidate digest;")
        print("the row L2-clip fusions are bit-exact on the M3 Ultra (20/20 greedy prompts)")
        return 0

    print("VERDICT: REJECT - digests differ; the fusions flip greedy tokens on the M3 Ultra")
    return 1


if __name__ == "__main__":
    sys.exit(main())
