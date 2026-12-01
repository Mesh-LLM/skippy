#!/usr/bin/env python3
"""Generate paired HumanEval+ completions from native Inkling and fitted layer 6."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import mlx.core as mx
from mlx_vlm import load
import numpy as np

SEED = 42
MAX_TOKENS = 256
CLOSE_FENCE = re.compile(r"\n[ \t]*```")
NEXT_STATEMENT = re.compile(r"\n(?:def |class |if __name__|print\(|assert |from |import )")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_text(tok, prompt):
    messages = [
        {"role": "system", "content": "Complete the Python function. Return only Python code."},
        {"role": "user", "content": prompt},
    ]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, reasoning_effort="none",
    ) + "<|message_model|><|content_text|>```python\n" + prompt


def complete(model, tok, ids, ending):
    state = model.make_cache()
    logits = model.language_model(mx.array([ids]), cache=state).logits[0, -1, :]
    tokens = []
    reason = "limit"
    for _ in range(MAX_TOKENS):
        token = int(mx.argmax(logits).item())
        if token in ending:
            reason = "eos"
            break
        tokens.append(token)
        if len(tokens) % 8 == 0:
            text = tok.decode(tokens, skip_special_tokens=False)
            if CLOSE_FENCE.search(text) or NEXT_STATEMENT.search(text):
                reason = "source_boundary"
                break
        logits = model.language_model(mx.array([[token]]), cache=state).logits[0, -1, :]
    text = tok.decode(tokens, skip_special_tokens=False)
    stops = [m.start() for pattern in (CLOSE_FENCE, NEXT_STATEMENT) if (m := pattern.search(text))]
    if stops:
        text = text[:min(stops)]
    return text, len(tokens), reason


def load_fitted_switch(base, files):
    sys.path.insert(0, str(base))
    from screen import FloatProjection

    projections = {}
    for bank, names in (("gate_up", ("gate_proj", "up_proj")), ("down", ("down_proj",))):
        stem = f"blk.6.ffn_{bank}_exps"
        t = files / f"{stem}.trits.npy"
        s = files / f"{stem}.scales.npy"
        trits = np.load(t, mmap_mode="r", allow_pickle=False)
        scales = np.load(s, mmap_mode="r", allow_pickle=False)
        shape = (128, 2304, 2304 if bank == "gate_up" else 1152)
        if trits.shape != shape or scales.shape != (*shape[:-1], shape[-1] // 64):
            raise ValueError(f"incompatible fitted layout for {stem}")
        print("GOAL_FIT_SHA", t.name, sha256(t), flush=True)
        print("GOAL_FIT_SHA", s.name, sha256(s), flush=True)
        rows = shape[1] // len(names)
        for i, name in enumerate(names):
            portion = slice(i * rows, (i + 1) * rows)
            t = mx.array(np.ascontiguousarray(trits[:, portion])).reshape(128, rows, -1, 64)
            s = mx.array(np.ascontiguousarray(scales[:, portion])).astype(mx.float32)
            w = (t.astype(mx.float32) * s[..., None]).reshape(128, rows, shape[-1])
            mx.eval(w)
            projections[name] = FloatProjection(w)
    return projections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.dataset, "rt") as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != 164 or len({r["task_id"] for r in rows}) != 164:
        raise ValueError("expected all 164 HumanEval+ tasks")
    mx.random.seed(SEED)
    mx.set_default_device(mx.gpu)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_default_device(mx.cpu)
    model, processor = load(str(args.workspace / "reference-weights"), trust_remote_code=False, strict=True)
    mx.set_default_device(mx.gpu)
    tok = processor.tokenizer
    switch = model.language_model.model.layers[6].mlp.switch_mlp
    fitted = load_fitted_switch(args.workspace, args.workspace / "fitted/g64")
    native = {name: getattr(switch, name) for name in fitted}
    stop_ids = {tok.convert_tokens_to_ids(s) for s in ("<|end_message|>", "<|content_model_end_sampling|>")}
    print("GOAL_HUMANEVAL_READY", mx.device_info(), flush=True)
    history = []
    for i, row in enumerate(rows):
        ids = tok.encode(input_text(tok, row["prompt"]), add_special_tokens=False)
        for label, arm in ((("native", native), ("g64-core", fitted)) if i % 2 == 0
                           else (("g64-core", fitted), ("native", native))):
            for name, module in arm.items():
                setattr(switch, name, module)
            completion, generated, reason = complete(model, tok, ids, stop_ids)
            item = {
                "arm": label, "task_id": row["task_id"], "completion": completion,
                "n_generated": generated, "reason": reason, "prompt_ids": ids,
            }
            history.append(item)
            with (args.output / f"{label}.jsonl").open("a") as stream:
                stream.write(json.dumps(item, ensure_ascii=True) + "\n")
        if (i+1) % 10 == 0 or i+1 == len(rows):
            print("GOAL_HUMANEVAL_PROGRESS", i+1, len(rows), flush=True)
    if len(history) != 328:
        raise RuntimeError("incomplete paired generation")


if __name__ == "__main__":
    main()
