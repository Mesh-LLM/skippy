#!/usr/bin/env python3
"""Preserve macOS peak resident bytes when a benchmark's server exits."""

import argparse
import json
from pathlib import Path
import resource
import signal
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid_file", type=Path)
    parser.add_argument("usage_file", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("the report uses Darwin's byte units for ru_maxrss")
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command:
        parser.error("the server command is required")

    with args.pid_file.open("x") as pid_file, args.usage_file.open("x") as usage_file:
        child = subprocess.Popen(args.command)

        def relay(signum, _frame):
            child.send_signal(signum)

        signal.signal(signal.SIGTERM, relay)
        signal.signal(signal.SIGINT, relay)
        try:
            pid_file.write(f"{child.pid}\n")
            pid_file.flush()
            code = child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        json.dump({
            "pid": child.pid,
            "exit_code": code,
            "peak_resident_bytes": usage.ru_maxrss,
        }, usage_file)
        usage_file.write("\n")

    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main())
