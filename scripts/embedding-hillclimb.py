#!/usr/bin/env python3
"""Capture a fixed EnterpriseRAG sample and compare two embedding servers."""

import argparse
import hashlib
import json
import math
import random
import sqlite3
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path


def capture(args):
    # Read the benchmark's graph without taking ownership of its live run.
    connection = sqlite3.connect(f"file:{args.graph_db}?mode=ro", uri=True)
    try:
        candidates = connection.execute(
            "SELECT title, body FROM nodes WHERE length(body) BETWEEN 120 AND 1600 "
            "ORDER BY id LIMIT 4000"
        ).fetchall()
    finally:
        connection.close()
    if len(candidates) < args.inputs:
        raise ValueError(f"only {len(candidates)} candidate passages")
    sample = random.Random(args.seed).sample(candidates, args.inputs)
    passages = [f"{title}\n\n{body}" for title, body in sample]
    Path(args.output).write_text(json.dumps(passages, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"inputs": len(passages), "characters": [len(p) for p in passages],
                      "sha256": hashlib.sha256(Path(args.output).read_bytes()).hexdigest()}))


def percentile(values, percent):
    ordered = sorted(values)
    return ordered[max(0, (len(ordered) * percent + 99) // 100 - 1)]


def request(url, model, passages, dimensions):
    payload = json.dumps({"model": model, "input": passages, "encoding_format": "float"}).encode()
    start = time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(
        url.rstrip("/") + "/v1/embeddings", data=payload,
        headers={"Content-Type": "application/json"}), timeout=120
    ) as response:
        result = json.load(response)
    latency = time.perf_counter() - start
    rows = result["data"]
    if [row["index"] for row in rows] != list(range(len(passages))):
        raise ValueError("embedding response changed input order")
    vectors = [row["embedding"] for row in rows]
    if any(len(vector) != dimensions for vector in vectors):
        raise ValueError("embedding response changed dimension")
    for vector in vectors:
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-4:
            raise ValueError(f"embedding response is not normalized: {norm}")
    return latency, result["usage"]["prompt_tokens"], vectors


def expected_native_calls(token_counts, mode, max_inputs, max_tokens):
    if mode == "serial":
        return len(token_counts)
    calls = 0
    packed_inputs = 0
    packed_tokens = 0
    for count in token_counts:
        if count > max_tokens:
            if packed_inputs:
                calls += 1
                packed_inputs = packed_tokens = 0
            calls += 1
            continue
        if packed_inputs and (packed_inputs == max_inputs or packed_tokens + count > max_tokens):
            calls += 1
            packed_inputs = packed_tokens = 0
        packed_inputs += 1
        packed_tokens += count
    return calls + bool(packed_inputs)


def compare(args):
    passages = json.loads(Path(args.passages).read_text())
    if len(passages) != 16 or not all(isinstance(p, str) and p for p in passages):
        raise ValueError("passages must contain 16 nonempty strings")
    token_counts = [request(args.candidate, args.model, [passage], args.dimensions)[1]
                    for passage in passages]
    observations = {"control": [], "candidate": []}
    references = {}
    log_offsets = {}
    for label in observations:
        path = getattr(args, f"{label}_log")
        if path is not None:
            log_offsets[label] = path.stat().st_size
    for pair in range(-args.warmup, args.pairs):
        order = ("control", "candidate") if pair % 2 == 0 else ("candidate", "control")
        for label in order:
            url = getattr(args, label)
            latency, tokens, vectors = request(url, args.model, passages, args.dimensions)
            if label in references:
                delta = max(abs(a - b) for first, second in zip(references[label], vectors)
                            for a, b in zip(first, second))
                if delta > args.tolerance:
                    raise ValueError(f"{label} changed vectors between requests: {delta}")
            references[label] = vectors
            if pair >= 0:
                observations[label].append((latency, tokens))
    delta = max(abs(a - b) for first, second in zip(references["control"], references["candidate"])
                for a, b in zip(first, second))
    if delta > args.tolerance:
        raise ValueError(f"control/candidate vectors differ: {delta}")
    report = {"model": args.model, "dimensions": args.dimensions, "inputs_per_request": 16,
              "pairs": args.pairs, "warmup": args.warmup, "max_vector_delta": delta,
              "token_counts": token_counts, "pack_max_inputs": args.pack_max_inputs,
              "pack_max_tokens": args.pack_max_tokens,
              "passages_sha256": hashlib.sha256(Path(args.passages).read_bytes()).hexdigest()}
    for label, values in observations.items():
        seconds = [value[0] for value in values]
        tokens = [value[1] for value in values]
        report[label] = {"latencies_s": seconds, "tokens_per_request": tokens,
                         "p50_s": statistics.median(seconds), "p95_s": percentile(seconds, 95),
                         "vectors_per_s": 16 * len(values) / sum(seconds),
                         "tokens_per_s": sum(tokens) / sum(seconds),
                         "native_decode_calls_per_request": expected_native_calls(
                             token_counts, getattr(args, f"{label}_mode"),
                             args.pack_max_inputs, args.pack_max_tokens)}
        pid = getattr(args, f"{label}_pid")
        if pid is not None:
            rss = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
            report[label]["rss_kib_after"] = int(rss)
        if label in log_offsets:
            with getattr(args, f"{label}_log").open("rb") as stream:
                stream.seek(log_offsets[label])
                log = stream.read().decode(errors="replace")
            report[label]["lane_discards"] = log.count("Discarding Skippy runtime lane")
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("capture")
    sample.add_argument("--graph-db", required=True, type=Path)
    sample.add_argument("--output", required=True, type=Path)
    sample.add_argument("--inputs", type=int, default=16)
    sample.add_argument("--seed", type=int, default=31078)
    sample.set_defaults(run=capture)
    benchmark = commands.add_parser("compare")
    benchmark.add_argument("--passages", required=True, type=Path)
    benchmark.add_argument("--control", required=True)
    benchmark.add_argument("--candidate", required=True)
    benchmark.add_argument("--control-mode", choices=("serial", "packed"), default="packed")
    benchmark.add_argument("--candidate-mode", choices=("serial", "packed"), default="packed")
    benchmark.add_argument("--pack-max-inputs", type=int, default=16)
    benchmark.add_argument("--pack-max-tokens", type=int, default=2048)
    benchmark.add_argument("--control-pid", type=int)
    benchmark.add_argument("--candidate-pid", type=int)
    benchmark.add_argument("--control-log", type=Path)
    benchmark.add_argument("--candidate-log", type=Path)
    benchmark.add_argument("--model", required=True)
    benchmark.add_argument("--output", required=True, type=Path)
    benchmark.add_argument("--dimensions", type=int, default=384)
    benchmark.add_argument("--pairs", type=int, default=6)
    benchmark.add_argument("--warmup", type=int, default=2)
    benchmark.add_argument("--tolerance", type=float, default=1e-5)
    benchmark.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
