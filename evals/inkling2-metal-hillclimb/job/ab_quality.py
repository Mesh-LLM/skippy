#!/usr/bin/env python3
"""Greedy quality gate for the Inkling 2 Mini Metal hill climb.

Runs the same fixed 20-prompt greedy set as extra_bench.py --phases quality, but
keeps the full completion text in the job log: one INKLING2_Q line per prompt
carries status, finish_reason, completion_tokens and the text (json-encoded),
plus one INKLING2_Q_DIGEST line with the sha256 of every text concatenated.
The digest of the control phase and the baseline build must match for the
candidate to count as lossless.
Standard library only (Python >= 3.9); imports bench.py from the hill-climb scripts.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import bench  # noqa: E402
from extra_bench import PROMPTS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:19339")
    parser.add_argument("--model-id", default="inkling2-mini")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    server = bench.Server(args.base_url, args.model_id)
    outs = []
    for i, prompt in enumerate(PROMPTS):
        r = server.chat(prompt, args.max_tokens, ignore_eos=False)
        body = r.get("text") or r.get("reasoning") or ""
        o = {
            "i": i,
            "prompt": prompt,
            "status": r.get("status"),
            "finish_reason": r.get("finish_reason"),
            "completion_tokens": r.get("completion_tokens"),
            "chars": len(body),
            "text": body,
        }
        outs.append(o)
        bench.log("quality %02d: status %s finish %s tokens %s chars %s" % (
            i + 1, o["status"], o["finish_reason"], o["completion_tokens"], o["chars"]))

    digest = hashlib.sha256()
    for o in outs:
        digest.update(o["text"].encode("utf-8", "surrogatepass"))
    for o in outs:
        line = {k: v for k, v in o.items() if k != "prompt"}
        print("INKLING2_Q %s %s" % (args.tag, json.dumps(line, separators=(",", ":"))), flush=True)
    print("INKLING2_Q_DIGEST %s %s" % (args.tag, digest.hexdigest()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
