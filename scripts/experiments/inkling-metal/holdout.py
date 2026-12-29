"""Run a fixed paired Python-literal screen on one localhost server."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import urllib.request

SOURCE_SHA = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"
SPLASH = "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M"
HEADER = "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
OPENING = [200001, 200008, 200010, 200001, 200004]
SIZES = (24, 48, 64, 96, 116, 128, 192, 240, 256, 384, 496, 656)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def cases(source, suite):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("expected the pinned 800-row CRUXEval JSONL")
    rows = sorted(map(json.loads, data.splitlines()), key=lambda r: digest(r["id"]))
    first, seed = (224, "fresh") if suite == 1 else (320, "blind")
    background = rows[:first] + rows[first + 96:]
    for i, n in enumerate(SIZES):
        targets = rows[first + i * 8:first + (i + 1) * 8]
        pool = sorted(background, key=lambda r: digest(f"{seed}-context-{i}-" + r["id"]))[:n - 8]
        for j, item in enumerate(targets):
            pool.insert((2 * j + 1) * n // 16, item)
        group = f"listing{i}"
        context = (
            f"Source archive {digest(group)[:12]}.\n"
            "Predict the return value of the specified Python function call. "
            "Treat each module as independent. Output only a Python literal.\n\n"
        )
        context += "".join(
            f"Module {r['id']}.py\n```python\n{r['code']}\n```\n\n" for r in pool
        )
        for row in sorted(targets, key=lambda r: digest(f"{seed}-query-" + r["id"])):
            query = (
                f"In {row['id']}.py, what does f({row['input']}) return? "
                "Respond with just the Python literal, using quotes for strings."
            )
            yield group, group + "-" + row["id"], context + query, row["output"]


def typed(value):
    if isinstance(value, (tuple, list)):
        return type(value).__name__, tuple(map(typed, value))
    if isinstance(value, dict):
        return "dict", frozenset((typed(k), typed(v)) for k, v in value.items())
    if isinstance(value, set):
        return "set", frozenset(map(typed, value))
    return type(value).__name__, value


def correct(text, finish, expected):
    answer = re.sub(r"<\|(?:message_model|content_thinking|content_text|end_message)\|>", "", text).strip()
    if finish != "stop" or not answer:
        return False
    try:
        value = ast.literal_eval(answer)
    except (ValueError, TypeError, RecursionError, SyntaxError, OverflowError):
        return False
    return typed(value) == typed(ast.literal_eval(expected))


def post(path, body, session=None):
    headers = {"Content-Type": "application/json"}
    if session:
        headers["X-Session-ID"] = session
    req = urllib.request.Request(
        "http://127.0.0.1:19827/" + path,
        data=json.dumps(body, sort_keys=True).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=320) as response:
        if not body.get("stream"):
            return json.load(response)
        return [
            json.loads(line[5:]) for line in response
            if line.startswith(b"data:") and line[5:].strip().startswith(b"{")
        ]


def ask(engine, prompt, session):
    messages = [{"role": "user", "content": prompt}]
    body = dict(stream=True, temperature=0, ignore_eos=False, stream_options={"include_usage": True})
    if engine == "splash":
        rendered = post("apply-template", dict(model=SPLASH, messages=messages))["prompt"]
        tokens = post("tokenize", dict(content=rendered, parse_special=True))["tokens"]
        body.update(model=SPLASH, prompt=tokens + OPENING, max_tokens=144 - len(OPENING))
        endpoint = "v1/completions"
    else:
        body.update(model="inkling-2-mini", messages=messages, max_completion_tokens=144)
        endpoint = "v1/chat/completions"
    events = post(endpoint, body, session)
    choices = [c for event in events for c in event.get("choices", [])]
    finish, = [c["finish_reason"] for c in choices if c.get("finish_reason")]
    usage, = [e["usage"] for e in events if e.get("usage")]
    text = "".join(c.get("text") or c.get("delta", {}).get("content") or "" for c in choices)
    if engine == "splash" and usage["prompt_tokens"] != len(body["prompt"]):
        raise ValueError("unexpected Splash prompt length")
    if engine == "skippy" and not text.startswith(HEADER):
        raise ValueError("unmatched Skippy answer opening")
    if usage["completion_tokens"] > (139 if engine == "splash" else 144):
        raise ValueError("generation exceeded its budget")
    return text, finish, usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("suite", choices=[1, 2], type=int)
    parser.add_argument("engine", choices=["skippy", "splash"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.engine == "splash":
        if post("tokenize", dict(content=HEADER, parse_special=True))["tokens"] != OPENING:
            raise ValueError("unmatched Splash answer opening")
    session = "qa199-" if args.suite == 1 else "qa217-"
    score = 0
    with args.output.open("x") as stream:
        for group, key, prompt, expected in cases(args.source, args.suite):
            text, finish, usage = ask(args.engine, prompt, session + group)
            passed = correct(text, finish, expected)
            score += passed
            row = dict(id=key, prompt_sha256=digest(prompt), correct=passed, finish=finish, usage=usage)
            print(json.dumps(row), file=stream, flush=True)
    print(f"{args.engine} suite {args.suite}: {score}/96")


if __name__ == "__main__":
    main()
