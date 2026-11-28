#!/usr/bin/env python3
"""Unprivileged stock-affinity scheduling preflight; raw profiles stay private."""

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from lib.ci_artifacts import digest, source, write_json
from lib.ci_process import command
from lib.inference_scheduling_probe import summarize


def target(output):
    ready, reply, finish = threading.Event(), threading.Event(), threading.Event()
    worker_id = []
    def worker():
        worker_id.append(threading.get_native_id())
        for _ in range(32):
            if not ready.wait(5):
                raise RuntimeError("probe worker rendezvous timed out")
            ready.clear()
            end = time.thread_time_ns() + 200_000
            while time.thread_time_ns() < end:
                pass
            reply.set()
        finish.set()
    thread = threading.Thread(target=worker)
    thread.start()
    libc = ctypes.CDLL(None)
    libc.usleep.argtypes, libc.usleep.restype = [ctypes.c_uint], ctypes.c_int
    markers = []
    for i in range(32):
        ready.set()
        before = time.monotonic_ns()
        result = libc.usleep((2000, 5000, 11000, 17000)[i % 4])
        after = time.monotonic_ns()
        if result or not reply.wait(5):
            raise RuntimeError("probe main rendezvous/sleep failed")
        reply.clear()
        markers.append({"before_ns": before, "after_ns": after})
    thread.join(timeout=5)
    if thread.is_alive() or not finish.is_set():
        raise RuntimeError("probe worker did not finish")
    write_json(output, {"pid": os.getpid(), "main_tid": threading.get_native_id(),
                        "worker_tid": worker_id[0], "markers": markers})


def preflight(output):
    output.mkdir(parents=True, exist_ok=True)
    nsys = shutil.which("nsys")
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LD_LIBRARY_PATH") if key in os.environ}
    env.update(LANG="C.UTF-8", HF_HUB_OFFLINE="1")
    proof = {"status": "NOT RUN", "diagnostic_only": True, "source_sha": os.environ.get("JIANYANG_COMMIT"),
             "environment_names": sorted(env), "raw_profiles_uploaded": False,
             "budget": {"max_usd": 0, "max_duration_s": 600, "no_preemption": True}}
    def run(args, timeout=45):
        return command([nsys, *args], timeout=timeout, overrides=env, inherit_env=False,
                       capture_stdout=True, stderr=subprocess.STDOUT)
    try:
        if platform.system() != "Linux" or platform.node() != "spark-a29c":
            raise ValueError("scheduling preflight requires the original spark-000586 host")
        if not nsys:
            raise ValueError("installed Nsight unavailable; scheduling NOT RUN")
        if source() != proof["source_sha"]:
            raise ValueError("scheduling preflight source differs from immutable job admission")
        proof["script_sha256"] = digest(Path(__file__))
        proof["subject"] = "Synthetic Python threads only; no Skippy/model binary built or qualified"
        proof["nsys_version"] = run(["--version"])
        help_text = run(["profile", "--help"])
        (output / "nsys-profile-help.txt").write_text(help_text)
        if any(flag not in help_text for flag in ("--duration", "--cpuctxsw", "--sample", "--force-overwrite")):
            raise ValueError("installed profile lacks documented required flags")
        try:
            proof["environment_status"] = run(["status", "--environment"])
        except subprocess.CalledProcessError as error:
            # A status check may reject CPU sampling while process-tree
            # context switches remain usable. The actual capture decides.
            proof["environment_status_error"] = str(error)
            proof["environment_status_log"] = str(error.output)[-4000:]
        with tempfile.TemporaryDirectory(prefix="skippy-private-scheduling-") as temporary:
            private = Path(temporary)
            if private.resolve().is_relative_to(output.resolve()):
                raise ValueError("private profiler directory must be outside uploaded artifacts")
            proof["capture_log"] = run(["profile", "--trace=osrt", "--sample=none", "--cpuctxsw=process-tree",
                                         "--duration=3", "--force-overwrite=true", "--output=" + str(private / "capture"),
                                         sys.executable, str(Path(__file__).resolve()), "--target", str(private / "probe.json")])
            reports = list(private.glob("*.nsys-rep"))
            if len(reports) != 1:
                raise ValueError("preflight lacks exactly one completed private report")
            database = private / "capture.sqlite"
            proof["export_log"] = run(["export", "--type=sqlite", "--force-overwrite=true",
                                        "--output=" + str(database), str(reports[0])])
            proof["raw_report_sha256"] = digest(reports[0])
            proof["sqlite_sha256"] = digest(database)
            probe = json.loads((private / "probe.json").read_text())
            proof["result"] = summarize(database, probe)
            proof["status"] = "preflight-capable"
    except BaseException as error:
        proof["error"] = str(error)
        raise
    finally:
        write_json(output / "scheduling-preflight.json", proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    if args.target:
        target(args.target)
    elif args.output:
        preflight(args.output)
    else:
        parser.error("output or --target required")


if __name__ == "__main__":
    main()
