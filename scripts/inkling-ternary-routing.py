#!/usr/bin/env python3
"""Compare routes on the three Inkling 2 loop passes under the fitted layer-6 weights."""
import argparse
import gzip
import json
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.inkling2 import language
import numpy as np

from humaneval import input_text, load_fitted_switch


def capture(model, ids):
    original = language._route
    selected = []

    def collect(*args):
        indices, weights = original(*args)
        selected.append((indices, weights))
        return indices, weights

    language._route = collect
    try:
        mx.eval(model.language_model.model(mx.array([ids]), cache=model.make_cache()))
    finally:
        language._route = original
    if len(selected) != 48:
        raise RuntimeError(f"expected 48 routed layer visits, got {len(selected)}")
    indices = np.asarray(mx.stack([pair[0] for pair in selected])).squeeze(axis=1)
    weights = np.asarray(mx.stack([pair[1] for pair in selected])).squeeze(axis=1)
    if indices.shape != (48, len(ids), 8) or weights.shape != indices.shape:
        raise RuntimeError(f"unexpected route tensor shape: {indices.shape}")
    return indices, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.dataset, "rt") as source:
        all_rows = sorted(map(json.loads, source), key=lambda row: int(row["task_id"].rsplit("/", 1)[1]))
    if len(all_rows) != 164:
        raise ValueError("expected pinned HumanEval+ data")
    rows = all_rows[::7]
    mx.random.seed(42)
    mx.set_default_device(mx.gpu)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_default_device(mx.cpu)
    model, processor = load(str(args.workspace / "reference-weights"), trust_remote_code=False, strict=True)
    mx.set_default_device(mx.gpu)
    text_model = model.language_model.model
    schedule = list(text_model.layer_indices)
    visits = [i for i, layer in enumerate(schedule) if layer == 6]
    if len(schedule) != 48 or len(visits) != 3:
        raise ValueError("expected 48 execution visits and three visits to layer 6")
    switch = text_model.layers[6].mlp.switch_mlp
    fitted = load_fitted_switch(args.workspace, args.workspace / "fitted/g64")
    native = {name: getattr(switch, name) for name in fitted}
    total = 0
    routes = np.zeros(48, dtype=np.int64)
    identical = np.zeros_like(routes)
    top = np.zeros_like(routes)
    case_ids = []
    for i, row in enumerate(rows):
        ids = processor.tokenizer.encode(input_text(processor.tokenizer, row["prompt"]), add_special_tokens=False)
        for name, module in native.items():
            setattr(switch, name, module)
        before, before_weights = capture(model, ids)
        if i < 3:
            repeat, repeat_weights = capture(model, ids)
            if not np.array_equal(before, repeat) or not np.array_equal(before_weights, repeat_weights):
                raise RuntimeError(f"native routing A/A mismatch for {row['task_id']}")
        for name, module in fitted.items():
            setattr(switch, name, module)
        after, after_weights = capture(model, ids)
        if not np.array_equal(before[:visits[0]+1], after[:visits[0]+1]):
            raise RuntimeError("routing changed before the first ternary projection")
        overlap = (before[..., None] == after[..., None, :]).any(axis=-1).sum(axis=-1)
        routes += overlap.sum(axis=-1)
        identical += (overlap == 8).sum(axis=-1)
        a = np.take_along_axis(before, before_weights.argmax(axis=-1)[..., None], axis=-1)
        b = np.take_along_axis(after, after_weights.argmax(axis=-1)[..., None], axis=-1)
        top += (a == b).sum(axis=(1, 2))
        total += len(ids)
        case_ids.append(row["task_id"])
    report = {
        "heldout_prompt_ids": case_ids, "tokens_per_visit": total,
        "native_aa_cases": 3, "fitted_layer_visits": visits,
        "per_visit": [
            {"visit": i, "physical_layer": layer, "overlap_fraction": float(routes[i] / (8 * total)),
             "identical_route_sets": int(identical[i]), "identical_highest_weight_expert": int(top[i])}
            for i, layer in enumerate(schedule)
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("GOAL_ROUTING_READY", len(case_ids), total, visits, flush=True)


if __name__ == "__main__":
    main()
