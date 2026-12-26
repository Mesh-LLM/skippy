#!/usr/bin/env python3
"""Create a private engine crate from the CPU table example and register it."""

import argparse
import sys
from pathlib import Path

from lib.engine_descriptor import EngineDataError
from lib.engine_starter import create, next_steps

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="engine ID; the crate becomes skippy-engine-<id>")
    args = parser.parse_args()
    try:
        package = create(ROOT, args.id)
    except (EngineDataError, OSError) as error:
        print(f"engine-new: {error}", file=sys.stderr)
        for note in getattr(error, "__notes__", ()):
            print(f"engine-new: {note}", file=sys.stderr)
        return 1
    print(next_steps(args.id, package))
    return 0


if __name__ == "__main__":
    sys.exit(main())
