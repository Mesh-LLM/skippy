#!/usr/bin/env python3
"""Collect an Inkling 2 hill-climb job log into local files.

  python3 collect.py JOB_ID [--follow] [--attempt N]

Writes job/logs/JOB_ID[-attempt-N].log (raw), results/<tag>.json for every
`INKLING2_RESULT <tag> <json>` line (or its `INKLING2_RESULT_PART` pieces), and baseline-outputs/<quant>/qNN.json plus a readable
.qNN.txt for every `INKLING2_Q NN <json>` line. Never contacts the node.
"""
import argparse
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JY = os.path.expanduser("~/.local/bin/jy")


def fetch(job_id, attempt=None):
    cmd = [JY, "logs", job_id]
    if attempt:
        cmd += ["--attempt", str(attempt)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def parse(text):
    results, quality, notes = {}, [], []
    parts = {}   # tag -> {index: piece}; a result longer than the job log's line limit arrives in parts
    for line in text.splitlines():
        if line.startswith("[out] INKLING2_RESULT_PART ") or line.startswith("[err] INKLING2_RESULT_PART "):
            _, _, body = line.partition("INKLING2_RESULT_PART ")
            tag, index, total, piece = body.split(" ", 3)
            if tag in results:
                continue   # the same run logged twice (a retry); keep the first copy
            slot = parts.setdefault(tag, {"total": int(total), "pieces": {}})
            slot["pieces"][int(index)] = piece
            if len(slot["pieces"]) == slot["total"]:
                payload = "".join(slot["pieces"][i] for i in range(1, slot["total"] + 1))
                try:
                    results[tag] = json.loads(payload)
                except ValueError:
                    notes.append(("unparsed parts", tag))
            continue
        if line.startswith("[out] INKLING2_RESULT ") or line.startswith("[err] INKLING2_RESULT "):
            _, _, body = line.partition("INKLING2_RESULT ")
            tag, _, payload = body.partition(" ")
            if payload.startswith("{"):
                try:
                    results.setdefault(tag, json.loads(payload))
                except ValueError:
                    notes.append(("unparsed", tag))
            else:
                notes.append((tag, payload))
        elif line.startswith("[out] INKLING2_Q "):
            body = line[len("[out] INKLING2_Q "):]
            num, _, payload = body.partition(" ")
            try:
                quality.append(json.loads(payload))
            except ValueError:
                notes.append(("unparsed Q", num))
        elif line.startswith("[out] INKLING2_NOTE") or line.startswith("[out] INKLING2_LEDGER"):
            notes.append(("note", line[6:]))
    return results, quality, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    ap.add_argument("--attempt", type=int)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "job", "logs"), exist_ok=True)
    name = args.job_id + ("-%d" % args.attempt if args.attempt else "")
    while True:
        text = fetch(args.job_id, args.attempt)
        if text is None:
            print("log fetch failed"); return 1
        with open(os.path.join(ROOT, "job", "logs", name + ".log"), "w") as f:
            f.write(text)
        results, quality, notes = parse(text)
        for tag, data in results.items():
            with open(os.path.join(ROOT, "results", tag + ".json"), "w") as f:
                f.write(json.dumps(data, separators=(",", ":")) + "\n")
        if quality:
            quant = "IQ4_NL"
            out = os.path.join(ROOT, "baseline-outputs", quant)
            os.makedirs(out, exist_ok=True)
            for q in quality:
                with open(os.path.join(out, "q%02d.json" % q["i"]), "w") as f:
                    json.dump(q, f, indent=1, ensure_ascii=False)
                with open(os.path.join(out, "q%02d.txt" % q["i"]), "w") as f:
                    f.write("PROMPT: %s\n\n" % q["prompt"])
                    if q.get("reasoning"):
                        f.write("<reasoning>\n%s\n</reasoning>\n\n" % q["reasoning"])
                    f.write("%s\n" % q.get("text", ""))
            with open(os.path.join(ROOT, "baseline-outputs", quant, "outputs.jsonl"), "w") as f:
                for q in quality:
                    f.write(json.dumps(q, separators=(",", ":"), ensure_ascii=False) + "\n")
        print("%s lines=%d results=%s quality=%d" % (time.strftime("%H:%M:%S"), len(text.splitlines()),
                                                   sorted(results), len(quality)))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
