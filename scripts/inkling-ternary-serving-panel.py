#!/usr/bin/env python3
"""Build a deterministic, exact-token Inkling serving workload before timing."""

import argparse
from contextlib import contextmanager
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import subprocess

PREFIX = (
    "<|message_system|><|content_text|>You are a helpful assistant.<|end_message|>"
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>"
)
SUFFIX = "<|end_message|><|message_model|><|content_text|>"
ARMS = ("iq4-nl", "gsq-iq3-s", "stock-ternary")
ORDERS = tuple(itertools.permutations(ARMS))
PREFILL_BUCKETS = (512, 2048, 4096, 8192)
CONTEXT = 12288


def exact_prompt(body, count, encode):
    # The chat envelope is fixed. Truncate a seeded body near the target with
    # sufficient text on both sides, then verify the full rendered prompt.
    low, high = 0, len(body)
    if len(encode(PREFIX + body + SUFFIX)) <= count:
        raise ValueError(f"fixture body too short for {count} tokens")
    while high - low > 1:
        middle = (low + high) // 2
        if len(encode(PREFIX + body[:middle] + SUFFIX)) < count:
            low = middle
        else:
            high = middle
    # BPE can merge across a trailing character, so token count is locally
    # nonmonotonic. Check nearby endings without altering the fixed envelope.
    for end in range(max(0, high - 24), min(len(body), high + 24)):
        prompt = PREFIX + body[:end] + SUFFIX
        ids = encode(prompt)
        if len(ids) == count:
            return prompt, ids
    raise ValueError(f"could not construct an exact {count}-token fixture")


def commands(round_number):
    moves = [("warmup", 512, 64), ("c1", 1024, 1024)]
    moves += [("c4", 1024, 1024)] * 4
    moves += [("prefill_ttft", length, 1) for length in PREFILL_BUCKETS]
    for slot, (phase, prompt, output) in enumerate(moves):
        yield phase, prompt, output, 8100 + 100 * round_number + slot


def build(encode, source, panel):
    rows = []
    for round_number in range(len(ORDERS)):
        for phase, count, output, seed in commands(round_number):
            # Place the request itself first so different seeds have different
            # scoped prompts even when only 512 input tokens are retained.
            body = panel[seed % len(panel)] + "\n\n" + source(seed, 980)
            prompt, tokens = exact_prompt(body, count, encode)
            token_digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
            rows.append({
                "id": f"{round_number + 1}-{seed}", "round": round_number + 1,
                "phase": phase, "prompt_tokens": count, "max_tokens": output,
                "prompt": prompt, "token_ids_sha256": token_digest,
            })
    if len({row["token_ids_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("the benchmark contains duplicate prompt sequences")
    return rows


@contextmanager
def make_encoder(args):
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        yield lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        return

    with subprocess.Popen(args.native, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        def encode(text):
            process.stdin.write(text.encode().hex() + "\n")
            process.stdin.flush()
            return json.loads(process.stdout.readline())

        try:
            yield encode
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("native tokenizer failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokenizer", type=Path)
    source.add_argument("--native", nargs=2, metavar=("COMMAND", "MODEL"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    hillclimb = Path(__file__).resolve().parents[1] / "evals/inkling2-metal-hillclimb/scripts/bench.py"
    historical = runpy.run_path(str(hillclimb))
    with make_encoder(args) as encode:
        rows = build(encode, historical["text"], historical["PANEL"])
    with args.output.open("x") as output:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=output)
    print(json.dumps({
        "workload_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "rows": len(rows),
        "context_tokens": CONTEXT,
        "orders": ORDERS,
    }, indent=2))


if __name__ == "__main__":
    main()
