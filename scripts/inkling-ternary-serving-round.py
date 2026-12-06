#!/usr/bin/env python3
"""Run one exact-token Skippy serving round with client timing and memory samples."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlparse


def request(base, model, workload, barrier=None):
    url = urlparse(base)
    payload = json.dumps({
        "model": model,
        "prompt": workload["prompt"],
        "max_tokens": workload["max_tokens"],
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=900)
    if barrier is not None:
        barrier.wait(timeout=30)

    first_token = None
    usage = {}
    timings = {}
    done = False
    start = time.perf_counter_ns()
    try:
        connection.request(
            "POST", url.path.rstrip("/") + "/v1/completions",
            body=payload, headers={"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{workload['id']}: server HTTP {response.status}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                body = line[5:].strip()
                if body == b"[DONE]":
                    done = True
                    break
                event = json.loads(body)
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("timings"):
                    timings = event["timings"]
                if first_token is None and any(choice.get("text") for choice in event.get("choices", [])):
                    first_token = time.perf_counter_ns()
        end = time.perf_counter_ns()
    finally:
        connection.close()

    if not done or first_token is None:
        raise RuntimeError(f"{workload['id']}: incomplete text stream")
    expected = workload["prompt_tokens"], workload["max_tokens"]
    got = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if got != expected:
        raise RuntimeError(f"{workload['id']}: expected {expected} input and output tokens, got {got}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached != 0:
        raise RuntimeError(f"{workload['id']}: expected zero cached tokens, got {cached}")
    result = {
        "id": workload["id"], "phase": workload["phase"],
        "prompt_tokens": got[0], "completion_tokens": got[1], "cached_tokens": cached,
        "ttft_ms": (first_token - start) / 1e6, "request_ms": (end - start) / 1e6,
        "interval_ns": {"start": start, "first_token": first_token, "end": end},
        "server_timings": timings,
    }
    if got[1] > 1:
        result["client_decode_tokens_per_second"] = (got[1] - 1) * 1e9 / (end - first_token)
    if workload["phase"] == "prefill_ttft":
        prompt_ms = timings.get("prompt_ms")
        if not prompt_ms or timings.get("prompt_n") != got[0]:
            raise RuntimeError(f"{workload['id']}: missing exact engine prefill timing")
        result["engine_prefill_tokens_per_second"] = got[0] * 1000 / prompt_ms
    return result


def footprint(args):
    return json.loads(subprocess.check_output([args.footprint.resolve(), str(args.pid)], text=True))


def run_round(args):
    data = args.workload.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.sha256:
        raise ValueError("workload does not match the pinned digest")
    rows = [row for line in data.splitlines() if (row := json.loads(line))["round"] == args.round]
    expected_order = ["warmup", "c1", "c4", "c4", "c4", "c4", "prefill_ttft", "prefill_ttft", "prefill_ttft", "prefill_ttft"]
    if [row["phase"] for row in rows] != expected_order:
        raise ValueError("missing or misordered workload")

    request(args.url, args.model, rows[0])
    loaded = footprint(args)
    c1 = request(args.url, args.model, rows[1])
    barrier = threading.Barrier(4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        c4 = list(pool.map(lambda row: request(args.url, args.model, row, barrier), rows[2:6]))
    prefill = [request(args.url, args.model, row) for row in rows[6:]]
    first = min(row["interval_ns"]["first_token"] for row in c4)
    last = max(row["interval_ns"]["end"] for row in c4)
    tokens = sum(row["completion_tokens"] - 1 for row in c4)
    return {
        "round": args.round, "arm": args.arm, "workload_sha256": args.sha256,
        "loaded_after_warmup": loaded, "memory_after_workload": footprint(args),
        "c1": c1, "c4": c4, "c4_client_decode_tokens_per_second": tokens * 1e9 / (last - first),
        "prefill_and_ttft": prefill,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--round", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--footprint", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    result = run_round(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
