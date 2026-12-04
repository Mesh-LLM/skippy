#!/usr/bin/env python3
"""Compare paired F16 and Turbo4 decode results per context depth."""
import argparse
import glob
import json
import os
import sys


def load(directory, arm, ctx):
    path = os.path.join(directory, f"{arm}-{ctx}.json")
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()

    depths = sorted({
        int(os.path.basename(p).split("-")[1].split(".")[0])
        for p in glob.glob(os.path.join(args.dir, "*-*.json"))
    })
    if not depths:
        sys.exit("no results found")

    rows = []
    for ctx in depths:
        f16 = load(args.dir, "f16", ctx)
        tq = load(args.dir, "turbo4", ctx)
        if not f16 or not tq:
            continue
        f16_tps = f16["decode_tokens_per_s_median"]
        tq_tps = tq["decode_tokens_per_s_median"]
        rows.append({
            "context": ctx,
            "f16_decode_tps": round(f16_tps, 2),
            "turbo4_decode_tps": round(tq_tps, 2),
            "turbo4_pct_of_f16": round(100.0 * tq_tps / f16_tps, 2),
            "f16_prefill_tps": round(f16["prefill_tokens_per_s_median"], 1),
            "turbo4_prefill_tps": round(tq["prefill_tokens_per_s_median"], 1),
        })

    print(json.dumps({"rows": rows}, indent=2))
    print()
    print(f"{'ctx':>6} {'f16 tok/s':>10} {'t4 tok/s':>10} {'t4 % of f16':>12}")
    for row in rows:
        print(f"{row['context']:>6} {row['f16_decode_tps']:>10} "
              f"{row['turbo4_decode_tps']:>10} {row['turbo4_pct_of_f16']:>11}%")


if __name__ == "__main__":
    main()
