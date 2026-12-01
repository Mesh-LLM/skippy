#!/usr/bin/env python3
"""Fit and screen two native Inkling 2 Mini expert layers on MLX Metal."""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm import load
import numpy as np

CORE, TAIL = 6, 20
EXPERTS = 128
BANKS = {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
ASSISTANT = "<|message_model|><|content_text|>"
END = "<|end_message|>"
MAX_SAMPLES = 256


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def render(tok, system, user):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, reasoning_effort="none",
    ) + ASSISTANT


def as_float(array):
    return np.asarray(array.astype(mx.float32))


class Tap(nn.Module):
    def __init__(self, original, callback):
        super().__init__()
        self.original = original
        self._callback = callback

    def __call__(self, x, indices, sorted_indices=False):
        self._callback(x, indices, sorted_indices)
        return self.original(x, indices, sorted_indices=sorted_indices)


class FloatProjection(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.freeze()

    def __call__(self, x, indices, sorted_indices=False):
        out = mx.gather_mm(
            x.astype(mx.float32), self.weight.swapaxes(-1, -2),
            rhs_indices=indices, sorted_indices=sorted_indices,
        )
        return out.astype(x.dtype)


def capture(model, examples, supplement, switch, layer, bank, output):
    name = BANKS[bank][0]
    original = getattr(switch, name)
    visits = 3 if layer == CORE else 1
    tagged = []
    visit_counts = np.zeros((visits, EXPERTS), dtype=np.int64)
    kinds = defaultdict(lambda: np.zeros((visits, EXPERTS), dtype=np.int64))
    sample_id = None
    sample_kind = None
    visit = 0

    def record(x, indices, sorted_indices):
        nonlocal visit
        if not sorted_indices or visit >= visits:
            raise RuntimeError(f"unexpected activation path at layer {layer} {bank}")
        ids = np.asarray(indices).reshape(-1).copy()
        values = as_float(x).reshape(-1, x.shape[-1]).astype(np.float16)
        if values.shape[0] != ids.size or not np.isfinite(values).all():
            raise RuntimeError(f"invalid routed activation shape {x.shape}, ids {indices.shape}")
        counts = np.bincount(ids, minlength=EXPERTS)
        visit_counts[visit] += counts
        kinds[sample_kind][visit] += counts
        tagged.append((sample_id, visit, ids, values))
        visit += 1

    setattr(switch, name, Tap(original, record))
    try:
        used_examples = []
        for sample_id, (sample_kind, ids) in enumerate(examples + supplement):
            if sample_id >= len(examples) and visit_counts.sum(axis=0).min() >= 16:
                break
            visit = 0
            state = model.make_cache()
            result = model.language_model.model(mx.array([ids]), cache=state)
            mx.eval(result)
            if visit != visits:
                raise RuntimeError(f"expected {visits} visits, captured {visit}")
            used_examples.append(sample_id)
    finally:
        setattr(switch, name, original)

    # The unchanged core input uses the same expert sample for both fits.
    rng = np.random.default_rng(821)
    ids = np.concatenate([row[2] for row in tagged])
    acts = np.concatenate([row[3] for row in tagged])
    positions = np.concatenate([np.full(row[2].size, row[1], dtype=np.int8) for row in tagged])
    source_rows = np.concatenate([np.full(row[2].size, row[0], dtype=np.int16) for row in tagged])
    sampled = np.zeros((EXPERTS, MAX_SAMPLES, acts.shape[1]), dtype=np.float16)
    sampled_passes = np.full((EXPERTS, MAX_SAMPLES), -1, dtype=np.int8)
    sampled_examples = np.full((EXPERTS, MAX_SAMPLES), -1, dtype=np.int16)
    used = np.zeros(EXPERTS, dtype=np.int32)
    for expert in range(EXPERTS):
        picks = np.flatnonzero(ids == expert)
        if len(picks) > MAX_SAMPLES:
            picks = rng.choice(picks, size=MAX_SAMPLES, replace=False)
        used[expert] = len(picks)
        sampled[expert, :len(picks)] = acts[picks]
        sampled_passes[expert, :len(picks)] = positions[picks]
        sampled_examples[expert, :len(picks)] = source_rows[picks]
    np.savez(output, features=sampled, loop_pass=sampled_passes,
             calibration_example=sampled_examples, fitted_sample_counts=used)
    counts = visit_counts.sum(axis=0)
    report = {
        "layer": layer, "bank": bank, "activation_file": str(output),
        "per_pass_expert_routes": visit_counts.tolist(),
        "per_kind_pass_expert_routes": {key: value.tolist() for key, value in kinds.items()},
        "expert_coverage": int(np.count_nonzero(counts)), "minimum_routes": int(counts.min()),
        "experts_below_16": np.flatnonzero(counts < 16).tolist(),
        "fitted_sample_counts": used.tolist(),
        "calibration_example_count": len(used_examples),
    }
    print("STEP2_COVERAGE", json.dumps({
        "layer": layer, "bank": bank, "experts": report["expert_coverage"],
        "minimum_routes": report["minimum_routes"], "sparse": report["experts_below_16"],
        "activation_file": output.name,
    }), flush=True)
    return sampled, used, report


def effective_weights(projection, chunk):
    weights = mx.dequantize(
        projection.weight[chunk], projection.scales[chunk], projection.get("biases"),
        group_size=projection.group_size, bits=projection.bits, mode=projection.mode, dtype=mx.float32,
    )
    if "weight_scale_2" in projection:
        outer = projection.weight_scale_2
        weights = weights * (outer if outer.size == 1 else outer[chunk, None, None])
    elif "weight_global_scale" in projection:
        raise ValueError("unexpected reciprocal outer-scale representation")
    return weights


def covariance(sampled, used, group):
    n_experts, rows, width = sampled.shape
    groups = width // group
    features = mx.array(sampled).astype(mx.float32).reshape(n_experts, rows, groups, group)
    features = features.transpose(0, 2, 1, 3)
    counts = mx.array(used, dtype=mx.float32)
    h = features.swapaxes(-1, -2) @ features
    pooled = mx.sum(h, axis=0) / mx.maximum(mx.sum(counts), 1)
    # Sixteen pooled pseudo-observations regularize sparse experts.
    h = (h + 16 * pooled[None]) / (counts[:, None, None, None] + 16)
    h += mx.eye(group) * (mx.mean(mx.diagonal(h, axis1=-2, axis2=-1), axis=-1)[..., None, None] * 1e-4)
    mx.eval(h)
    return h


@mx.compile
def choose_grid(weights, h):
    weighted = weights @ h
    rms = mx.sqrt(mx.mean(weights * weights, axis=-1, keepdims=True))
    best_gain = mx.zeros_like(rms)
    best_scale = mx.zeros_like(rms)
    best_trits = mx.zeros_like(weights)
    for threshold in (0.35, 0.60, 0.85, 1.10):
        proposed = mx.where(mx.abs(weights) > threshold * rms, mx.sign(weights), 0)
        numerator = mx.sum(proposed * weighted, axis=-1, keepdims=True)
        denominator = mx.sum((proposed @ h) * proposed, axis=-1, keepdims=True)
        scale = mx.maximum(numerator / mx.maximum(denominator, 1e-15), 0)
        scale = scale.astype(mx.float16).astype(mx.float32)
        gain = 2 * scale * numerator - scale * scale * denominator
        replace = gain > best_gain
        best_gain = mx.where(replace, gain, best_gain)
        best_scale = mx.where(replace, scale, best_scale)
        best_trits = mx.where(replace, proposed, best_trits)
    total_energy = mx.sum(weights * weighted)
    residual = total_energy - mx.sum(best_gain)
    return best_trits.astype(mx.int8), best_scale.squeeze(-1).astype(mx.float16), residual, total_energy


def fit_bank(switch, layer, bank, group, sample, folder):
    sampled, used, report = sample
    h = covariance(sampled, used, group)
    names = BANKS[bank]
    originals = [getattr(switch, name) for name in names]
    width = originals[0].input_dims
    rows = sum(p.output_dims for p in originals)
    stem = f"blk.{layer}.ffn_{bank}_exps"
    trits_path = folder / f"{stem}.trits.npy"
    scales_path = folder / f"{stem}.scales.npy"
    trits_file = np.lib.format.open_memmap(trits_path, mode="w+", dtype="i1", shape=(EXPERTS, rows, width))
    scales_file = np.lib.format.open_memmap(
        scales_path, mode="w+", dtype="<f2", shape=(EXPERTS, rows, width // group),
    )
    residual, energy = 0., 0.
    for first in range(0, EXPERTS, 2):
        chunk = slice(first, first + 2)
        original = mx.concatenate([effective_weights(p, chunk) for p in originals], axis=1)
        blocks = original.reshape(2, rows, width // group, group).transpose(0, 2, 1, 3)
        trits, scales, loss, ref = choose_grid(blocks, h[chunk])
        mx.eval(trits, scales, loss, ref)
        scale_values = np.asarray(scales)
        if not np.isfinite(scale_values).all():
            raise ValueError(f"nonfinite fitted scale in {stem}, expert {first}")
        trits_file[chunk] = np.asarray(trits).transpose(0, 2, 1, 3).reshape(2, rows, width)
        scales_file[chunk] = scale_values.transpose(0, 2, 1)
        residual += float(loss.item())
        energy += float(ref.item())
    trits_file.flush()
    scales_file.flush()
    offset = 0
    for name, p in zip(names, originals, strict=True):
        size = p.output_dims
        trits = mx.array(np.ascontiguousarray(trits_file[:, offset:offset + size]))
        scales = mx.array(np.ascontiguousarray(scales_file[:, offset:offset + size]))
        weights = (trits.reshape(EXPERTS, size, width // group, group).astype(mx.float32)
                   * scales[..., None].astype(mx.float32)).reshape(EXPERTS, size, width)
        mx.eval(weights)
        setattr(switch, name, FloatProjection(weights))
        offset += size
    result = {
        "coverage": report, "group": group, "block_weighted_nmse": residual / energy,
        "trits_sha256": digest(trits_path), "scales_sha256": digest(scales_path),
        "trits_file": str(trits_path), "scales_file": str(scales_path),
        "logical_shape": [EXPERTS, rows, width], "stock_q2_bytes": EXPERTS * rows * width // 64 * 18,
    }
    print("STEP2_FIT", layer, bank, group, result["block_weighted_nmse"], flush=True)
    mx.clear_cache()
    return result


def float_control(switch, originals):
    for name, p in originals.items():
        parts = []
        for first in range(0, EXPERTS, 8):
            array = effective_weights(p, slice(first, first + 8))
            mx.eval(array)
            parts.append(array)
        weights = mx.concatenate(parts, axis=0)
        mx.eval(weights)
        setattr(switch, name, FloatProjection(weights))


def score(model, tok, panel, label, out, teacher_only=False):
    results = []
    ending = {
        tok.convert_tokens_to_ids(END),
        tok.convert_tokens_to_ids("<|content_model_end_sampling|>"),
    }
    for row in panel["heldout"]:
        raw = render(tok, panel["system"], row["prompt"])
        if raw != row["rendered"]:
            raise ValueError(f"template mismatch on {row['id']}")
        prompt = tok.encode(raw, add_special_tokens=False)
        full = tok.encode(raw + row["answer"], add_special_tokens=False)
        if full[:len(prompt)] != prompt or len(full) <= len(prompt):
            raise ValueError(f"unstable answer token boundary on {row['id']}")
        targets = full[len(prompt):]
        state = model.make_cache()
        out_logits = model.language_model(mx.array([full[:-1]]), cache=state).logits
        logits = out_logits[0, len(prompt) - 1:, :].astype(mx.float32)
        expected = mx.array(targets)
        nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, expected[:, None], axis=-1)[:, 0]
        top1 = mx.argmax(logits, axis=-1)
        mx.eval(nll, top1)
        losses = nll.tolist()
        if not np.isfinite(losses).all():
            raise ValueError(f"nonfinite teacher-forced scores on {row['id']}")
        generated = []
        if not teacher_only:
            state = model.make_cache()
            logits = model.language_model(mx.array([prompt]), cache=state).logits[0, -1, :]
            for _ in range(panel["greedy_max_tokens"]):
                token = int(mx.argmax(logits).item())
                if token in ending:
                    break
                generated.append(token)
                logits = model.language_model(mx.array([[token]]), cache=state).logits[0, -1, :]
        results.append({
            "id": row["id"], "prompt_ids": prompt, "answer_ids": targets, "nll": losses,
            "top1_ids": top1.tolist(), "generated_ids": generated,
            "generated_text": tok.decode(generated, skip_special_tokens=False),
        })
        if len(results) % 12 == 0:
            print("STEP2_SCORE", label, len(results), flush=True)
    save_json(out / f"{label}.json", results)
    print("STEP2_SCORE_DONE", label, len(results), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("fits", type=Path)
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    fits, out = args.fits, args.artifacts
    fits.mkdir()
    mx.set_default_device(mx.gpu)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_default_device(mx.cpu)
    model, processor = load(str(args.snapshot), trust_remote_code=False, strict=True)
    mx.set_default_device(mx.gpu)
    tok = processor.tokenizer
    layers = model.language_model.model.layers
    switches = {i: layers[i].mlp.switch_mlp for i in (CORE, TAIL)}
    original = {
        i: {name: getattr(switch, name) for names in BANKS.values() for name in names}
        for i, switch in switches.items()
    }
    if len(layers) != 24 or len(model.make_cache()) != 48:
        raise ValueError("expected 24 physical layers and 48 execution visits")
    for i, mode in ((CORE, "nvfp4"), (TAIL, "mxfp8")):
        if any(p.mode != mode for p in original[i].values()):
            raise ValueError(f"unexpected weight mode at layer {i}")

    def restore_original():
        for i, switch in switches.items():
            for name, p in original[i].items():
                setattr(switch, name, p)
        gc.collect()
        mx.clear_cache()

    def calibration_tokens(rows):
        return [
            (row["kind"], tok.encode(
                render(tok, panel["system"], row["prompt"]) + row["answer"] + END,
                add_special_tokens=False,
            ))
            for row in rows
        ]

    examples = calibration_tokens(panel["calibration"])
    supplement = calibration_tokens(panel.get("calibration_supplement", []))
    if min(len(ids) for _, ids in examples) < 16:
        raise ValueError("calibration inputs must traverse the sorted prefill path")
    save_json(out / "runtime.json", {
        "device": mx.device_info(), "physical_layers": len(layers),
        "execution_visits": len(model.make_cache()), "calibration_examples": len(examples),
        "calibration_tokens": sum(len(ids) for _, ids in examples), "panel_sha256": digest(args.panel),
    })

    baseline = score(model, tok, panel, "native", out)
    repeat = score(model, tok, panel, "native-aa", out, teacher_only=True)
    if any(a["nll"] != b["nll"] or a["top1_ids"] != b["top1_ids"] for a, b in zip(baseline, repeat, strict=True)):
        raise RuntimeError("native teacher-forced A/A differed")

    for i, switch in switches.items():
        float_control(switch, original[i])
    score(model, tok, panel, "exact-float", out)
    restore_original()

    core_sample = capture(
        model, examples, supplement, switches[CORE], CORE, "gate_up", fits / "core-gate-up-native.npz",
    )
    fit_report = {}
    for group in (64, 128):
        folder = fits / f"g{group}"
        folder.mkdir()
        fitted = [fit_bank(switches[CORE], CORE, "gate_up", group, core_sample, folder)]
        for layer, bank in ((CORE, "down"), (TAIL, "gate_up"), (TAIL, "down")):
            sample = capture(
                model, examples, supplement, switches[layer], layer, bank, folder / f"layer-{layer}-{bank}.npz",
            )
            fitted.append(fit_bank(switches[layer], layer, bank, group, sample, folder))
            if layer == CORE:
                score(model, tok, panel, f"g{group}-core", out)
        score(model, tok, panel, f"g{group}-both", out)
        fit_report[f"g{group}"] = fitted
        save_json(out / "fit-report.json", fit_report)
        restore_original()


if __name__ == "__main__":
    main()
