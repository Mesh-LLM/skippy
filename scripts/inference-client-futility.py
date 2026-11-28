#!/usr/bin/env python3
"""Screen an audited sizing pilot analytically; cannot authorize final acquisition."""

import argparse
from pathlib import Path

from lib.ci_artifacts import digest, read_json, write_json
from lib.inference_client_futility import screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pilot, audit = args.pilot / "client-pilot.json", args.pilot / "raw-evidence-verified.json"
    result = screen(read_json(pilot), read_json(audit))
    result.update(pilot_sha256=digest(pilot), audit_sha256=digest(audit))
    write_json(args.output, result)
    print(f'{result["configuration"]}: {result["status"]}; not positive power or admission evidence')


if __name__ == "__main__":
    main()
