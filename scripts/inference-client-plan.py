#!/usr/bin/env python3
"""Report a legacy fixed-width heuristic from an audited pilot; not admission evidence."""

import argparse
import sys
from pathlib import Path

from lib.ci_artifacts import digest, read_json, write_json
from lib.inference_client_power import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    proof = args.pilot / "raw-evidence-verified.json"
    evidence = args.pilot / "client-pilot.json"
    result = plan(read_json(evidence), read_json(proof))
    result.update(pilot_receipt_sha256=digest(evidence), independent_audit_sha256=digest(proof))
    write_json(args.output, result)
    print(f'{result["configuration"]}: {result["status"]}; {result["pairs_per_phase"]} pairs per phase; '
          f'estimated {result["estimated_duration_s"] / 3600:.2f}h / 4h lease; INADMISSIBLE for final registration')


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
