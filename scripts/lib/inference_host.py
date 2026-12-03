"""Wait for a Spark to be ready before judging a candidate on it.

A Spark shares one unified memory pool between the CPU and the GPU. A job
that starts while the previous job's processes are still exiting, or while
another tenant holds the GPU, can fail CUDA initialisation before the
candidate has run at all. That failure belongs to the lab, not the candidate.

Native execution exits with HOST_UNAVAILABLE_EXIT when the host never becomes
ready, so the controller records the leg as an infrastructure outcome and
retries it instead of reporting a regression.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

# EX_TEMPFAIL: the host was unavailable; the same work may succeed later.
HOST_UNAVAILABLE_EXIT = 75
READY_BUDGET = 300
POLL = 5
# CUDA context creation failing for lack of memory happens before any model
# allocation, so a candidate cannot cause it.
CUDA_INIT_OOM = re.compile(r"CUDA error: out of memory\s*\n[^\n]*in function ggml_cuda_init\b")


class HostUnavailable(RuntimeError):
    """The Spark was not ready for qualification; the candidate is unjudged."""


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("MemAvailable missing")


def gpu_processes():
    """PIDs of compute processes on the GPU, or None when nvidia-smi cannot say."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in output.splitlines() if line.strip().isdigit()]


def wait_until_ready(required, budget=READY_BUDGET):
    """Wait for enough free memory and an idle GPU; raise HostUnavailable otherwise."""
    deadline = time.monotonic() + budget
    while True:
        memory, processes = available_memory(), gpu_processes()
        reasons = []
        if memory < required:
            reasons.append(f"{memory / 1024**3:.1f} GiB free of {required / 1024**3:.1f} GiB required")
        if processes:
            reasons.append(f"GPU busy with {len(processes)} other process(es)")
        if not reasons:
            return
        if time.monotonic() + POLL > deadline:
            raise HostUnavailable("Spark not ready after waiting: " + "; ".join(reasons))
        print(f"Waiting for the Spark to be ready: {'; '.join(reasons)}", file=sys.stderr, flush=True)
        time.sleep(POLL)


def cuda_init_failed(log):
    """Whether a server log shows CUDA failing to initialise for lack of memory."""
    try:
        with Path(log).open("rb") as stream:
            text = stream.read(4 * 1024 * 1024).decode("utf-8", errors="replace")
    except OSError:
        return False
    return CUDA_INIT_OOM.search(text) is not None
