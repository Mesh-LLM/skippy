#!/usr/bin/env python3
"""Rank the kernels of one Inkling 2 Mini decode step from results/profile_IQ4_NL.json.

The profile's 66-step averages mix in warm-up steps (some expert GEMM buffers take
1-2.7 ms there and never in steady state), and its by_visit split keys on a layer label
that most command buffers do not carry. This script works from the two raw decode steps
kept in the file instead: it segments them into layer visits at the buffers that carry a
layer label, ranks command buffers by size signature (class, nodes, input bytes) and
names each signature from the checkpoint's per-layer tensor sizes.

  python3 analyze_profile.py [--profile results/profile_IQ4_NL.json] [--step-ms 34.08]
"""
import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MB = 1e6
FULL_ATTN = {5, 11, 17, 23}
LOOP = set(range(6, 18))


def weight_sizes(inv, layer):
    """bytes/1e6 of each weight a visit of `layer` streams: {rounded MB: [names]}."""
    sizes = collections.defaultdict(list)
    for name, bytes_ in inv["by_layer_pattern_bytes"][str(layer)].items():
        sizes[round(bytes_ / MB, 3)].append(name.replace(".weight", ""))
    return sizes


def name_buffer(cls, mb, nodes, sizes, expert_share):
    """Name a (class, input MB, nodes) signature by the nearest weight size of its layer
    class; expert tensors are stored for all 128 experts, so their signature size is the
    whole tensor."""
    if cls != "matmul":
        return None
    if not sizes:
        return None
    dist, size, names = min((abs(s - mb) / s, s, n) for s, n in sizes.items())
    if dist > 0.06:
        return None
    for n in names:
        if n in ("ffn_gate_up_exps", "ffn_down_exps"):
            return "MoE %s (MUL_MAT_ID IQ4_NL, top-8 of 128)" % n
    return " / ".join(sorted(names))[:70]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", default=os.path.join(ROOT, "results", "profile_IQ4_NL.json"))
    ap.add_argument("--inventory", default=os.path.join(ROOT, "results", "gguf_inventory_IQ4_NL.json"))
    ap.add_argument("--step-ms", type=float, default=None, help="unprofiled c1 step time (default: profile wall median)")
    ap.add_argument("--top", type=int, default=22)
    args = ap.parse_args()
    prof = json.load(open(args.profile))
    inv = json.load(open(args.inventory))
    per = prof["per_step"]
    step_ms = args.step_ms or per["wall_ms_median"]
    big = {l for l in range(inv["max_layer_index"] + 1) if inv["by_layer_category_bytes"][str(l)]["routed_experts"] > 7e8}
    sizes_small = weight_sizes(inv, 0)
    sizes_big = weight_sizes(inv, max(big))
    sizes_small = {k: v for k, v in sizes_small.items() if "ffn_gate_up_exps" not in v and "ffn_down_exps" not in v}
    sizes_big = {k: v for k, v in sizes_big.items() if "ffn_gate_up_exps" not in v and "ffn_down_exps" not in v}

    steps = prof["raw_last_steps"]
    # Execution order of the 48 layer visits: 0-5, three passes over 6-17, then 18-23.
    order = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))

    def is_down(r):  # the MoE down-projection buffer: exactly one per visit, in visit order
        return r[0] == "matmul" and r[2] == 1 and (191.0e6 < r[3] < 191.5e6 or 360.5e6 < r[3] < 361.5e6)

    visits_all = []
    for step in steps:
        anchors = [i for i, r in enumerate(step) if is_down(r)]
        assert len(anchors) == len(order), "expected %d MoE down buffers, found %d" % (len(order), len(anchors))
        bounds = [-1] + anchors
        # a visit runs from after the previous visit's down projection through its own
        visits_all.append([{"layer": order[k], "rows": step[bounds[k] + 1: bounds[k + 1] + 1]} for k in range(len(order))])

    print("profile: %d steps x %.0f command buffers; 66-step wall median %.1f ms / mean %.1f ms (mean is pulled up by warm-up steps);"
          " raw steps used below: %d" % (prof["decode_step_count"], per["command_buffers"], per["wall_ms_median"], per["wall_ms_mean"], len(steps)))
    print("unprofiled c1 step: %.2f ms\n" % step_ms)

    # ---- per visit kind
    kinds = collections.defaultdict(lambda: {"n": 0, "ms": 0.0, "buf": 0, "other_ms": 0.0, "cls": collections.defaultdict(float)})
    for visits in visits_all:
        for i, v in enumerate(visits):
            l = v["layer"]
            if 6 <= l <= 17:
                kind = "loop pass %s (L6-17)" % ("1" if i < 18 else "2-3")
            else:
                kind = "single, %s%s" % ("full-attn" if l in FULL_ATTN else "SWA", ", large experts" if l in big else "")
            k = kinds[kind]
            k["n"] += 1
            k["buf"] += len(v["rows"])
            k["ms"] += sum(r[4] for r in v["rows"])
            k["other_ms"] += sum(r[4] for r in v["rows"] if r[0] == "other")
            for r in v["rows"]:
                k["cls"][r[0]] += r[4]
    print("per layer visit (steady state, profiled GPU time; a visit = post-MoE tail of the previous layer + attention + router + experts):")
    print("  %-34s %5s %9s %8s %10s   %s" % ("visit kind", "count", "ms/visit", "buffers", "other ms", "ms by class"))
    for kind, k in sorted(kinds.items(), key=lambda kv: -kv[1]["n"]):
        print("  %-34s %5d %9.3f %8.1f %10.3f   %s" % (kind, k["n"], k["ms"] / k["n"], k["buf"] / k["n"], k["other_ms"] / k["n"],
              ", ".join("%s %.3f" % (c, v / k["n"]) for c, v in sorted(k["cls"].items(), key=lambda kv: -kv[1]))))
    g1, g23 = kinds.get("loop pass 1 (L6-17)"), kinds.get("loop pass 2-3 (L6-17)")
    if g1 and g23:
        extra_ms, extra_buf = g23["ms"] / g23["n"] - g1["ms"] / g1["n"], g23["buf"] / g23["n"] - g1["buf"] / g1["n"]
        print("  gated loop pass over pass 1: %+.3f ms, %+.1f buffers per visit -> %.2f ms per step; rank-64 weights are 9.47 MB per visit = %.0f us at peak bandwidth"
              % (extra_ms, extra_buf, extra_ms * g23["n"] / len(steps), 1000 * 9.47 / 815.76))
    print()

    # ---- per signature over the raw steps
    sig = collections.defaultdict(lambda: {"ms": 0.0, "n": 0, "cls": None, "nodes": None, "mb": None, "layers": collections.Counter()})
    for visits in visits_all:
        for v in visits:
            for r in v["rows"]:
                key = (r[0], r[2], r[3])
                s = sig[key]
                s["ms"] += r[4]
                s["n"] += 1
                s["cls"], s["nodes"], s["mb"] = r[0], r[2], r[3] / MB
                s["layers"][("big" if v["layer"] in big else "std", "loop" if v["layer"] in LOOP else "single")] += 1
    nsteps = len(steps)
    total = sum(s["ms"] for s in sig.values()) / nsteps
    ranked = sorted(sig.items(), key=lambda kv: -kv[1]["ms"])
    print("\ntop %d command-buffer signatures per decode step (mean of the %d raw steps; %%d of %.2f ms GPU time):" % (args.top, nsteps, total))
    print("%3s %-58s %-9s %5s %7s %8s %8s %7s %9s %8s" % ("#", "kernel (named by weight size)", "class", "nodes", "buf/step", "us/buf", "ms/step", "gpu %", "us/visit", "MB/buf"))
    for i, (key, s) in enumerate(ranked[: args.top], 1):
        name = None
        if s["cls"] == "matmul":
            expert = 382.0 < s["mb"] < 383.0 or 191.0 < s["mb"] < 191.5 or 721.5 < s["mb"] < 722.5 or 360.5 < s["mb"] < 361.5
            if expert:
                name = "MoE ffn_%s_exps (MUL_MAT_ID IQ4_NL, top-8 of 128)" % ("gate_up" if s["mb"] > 300 else "down")
            elif s["mb"] > 480:
                name = "LM head output.weight (2304x201024 Q8_0)"
            else:
                n1 = name_buffer("matmul", s["mb"], s["nodes"], sizes_small, None)
                n2 = name_buffer("matmul", s["mb"], s["nodes"], sizes_big, None)
                name = n1 if n1 == n2 else (n1 or n2)
        if not name:
            name = "%s: %d node%s, %.2f MB" % ({"other": "elementwise/norm/conv/softmax", "recurrent": "short-conv recurrent op",
                                               "attention": "attention core (flash)", "kv_write": "KV write"}.get(s["cls"], s["cls"]),
                                             s["nodes"], "s" if s["nodes"] != 1 else "", s["mb"])
        per_visit = 1000 * s["ms"] / nsteps / 48.0
        print("%3d %-58s %-9s %5d %7.1f %8.1f %8.3f %7.2f %9.1f %8.2f" % (
            i, name[:58], s["cls"], s["nodes"], s["n"] / nsteps, 1000 * s["ms"] / s["n"], s["ms"] / nsteps, 100 * s["ms"] / nsteps / total, per_visit, s["mb"]))

    # ---- buckets
    buckets = collections.defaultdict(lambda: {"ms": 0.0, "n": 0})
    for key, s in sig.items():
        cls, nodes, b = key
        mb = b / MB
        if cls == "matmul" and (382.0 < mb < 383.0 or 191.0 < mb < 191.5 or 721.5 < mb < 722.5 or 360.5 < mb < 361.5):
            k = "MoE expert GEMMs (gate_up + down)"
        elif cls == "matmul" and mb > 480:
            k = "LM head"
        elif cls == "matmul":
            k = "dense matmuls (attention proj, router, loop gates)"
        elif cls == "attention":
            k = "attention core (flash KQ + V)"
        elif cls == "kv_write":
            k = "KV write"
        elif cls == "recurrent":
            k = "short-conv recurrent ops"
        else:
            k = "other (norms, clip chains, gates, softmax, adds, conv im2col)"
        buckets[k]["ms"] += s["ms"]
        buckets[k]["n"] += s["n"]
    print("\nby kernel family (profiled GPU time per step; the profiled step is %.1f ms of GPU time against %.2f ms unprofiled):" % (total, step_ms))
    for k, v in sorted(buckets.items(), key=lambda kv: -kv[1]["ms"]):
        print("  %-52s %7.3f ms  %5.1f %%  %6.1f buffers/step  %6.1f us/buffer  %7.1f us/visit" % (
            k, v["ms"] / nsteps, 100 * v["ms"] / nsteps / total, v["n"] / nsteps, 1000 * v["ms"] / v["n"], 1000 * v["ms"] / nsteps / 48))
    # warm-up outliers from the 66-step table
    out = [s for s in prof["by_signature"] if s["buffers_per_step"] < 3 and s["ms_per_buffer"] and s["ms_per_buffer"] > 0.3]
    print("\nwarm-up-only buffers (present in <3 of 66 steps-equivalent, >0.3 ms each; absent from the raw steady-state steps): %.1f ms/step over %d signatures"
          % (sum(s["ms_per_step"] for s in out), len(out)))


if __name__ == "__main__":
    main()
