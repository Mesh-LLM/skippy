"""Timestamp diagnostic curl content events; never the final benchmark client."""

import json
import os
import selectors
import subprocess
import time

from .ci_process import DEADLINE, start, stop
from .inference_checks import ENDPOINT


def capture_stream(request):
    args = ["curl", "--fail", "--silent", "--show-error", "--noproxy", "*", "--no-buffer",
            "--max-time", "180", "-H", "Content-Type: application/json", "--data-binary",
            json.dumps(request), ENDPOINT + "/v1/chat/completions"]
    child = start(args, stdout=subprocess.PIPE)
    raw, pending, events, errors = bytearray(), b"", [], []
    deadline = min(time.monotonic() + 182, DEADLINE.get() or float("inf"))
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            while True:
                if not selector.select(max(0, deadline - time.monotonic())):
                    raise subprocess.TimeoutExpired(args, 182)
                chunk = os.read(child.stdout.fileno(), 65536)
                stamp = time.perf_counter_ns()
                if not chunk:
                    break
                raw.extend(chunk)
                if len(raw) > 8 * 1024 * 1024:
                    raise ValueError("diagnostic stream exceeds bounded capture")
                pending += chunk
                lines = pending.split(b"\n")
                pending = lines.pop()
                for line in lines:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    try:
                        item = json.loads(line[6:])
                    except ValueError as error:
                        errors.append(str(error))
                        continue
                    if any(isinstance(c.get("delta", {}).get("content"), str)
                           and c["delta"]["content"] for c in item.get("choices", [])):
                        events.append(stamp)
        if child.wait(timeout=max(0, deadline - time.monotonic())):
            raise subprocess.CalledProcessError(child.returncode, args)
        return {"raw_sse": raw.decode("utf-8"), "content_event_ns": events, "event_parse_errors": errors}
    finally:
        stop(child)
        child.stdout.close()
