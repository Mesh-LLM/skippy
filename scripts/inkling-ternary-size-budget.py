#!/usr/bin/env python3
"""Project stock Q2_0 file sizes from pinned Inkling 2 Mini GGUF inventories."""

import argparse
import hashlib
import json
from pathlib import Path
import re

BANK = re.compile(r"blk\.(\d+)\.ffn_(gate_up|down)_exps\.weight")
CONTROLS = ("iq4-nl", "gsq-iq3-s", "gsq-q2-k-xl")
EXPERT_ALIGNMENT = 32


def load_inventory(path, pin):
    raw = path.read_bytes()
    inventory = json.loads(raw)
    if inventory["file_bytes"] != pin["bytes"] or inventory["sha256"] != pin["sha256"]:
        raise ValueError(f"{path}: source identity differs from the Step 1 manifest")
    if inventory["architecture"] != "inkling2_loop":
        raise ValueError(f"{path}: expected the Inkling 2 Loop architecture")

    banks = []
    for tensor in inventory["tensors"]:
        match = BANK.fullmatch(tensor["name"])
        if match is None:
            if re.match(r"blk\.\d+\.ffn_(gate_up|down)_exps\.", tensor["name"]):
                raise ValueError(f"unexpected expert scale or companion tensor {tensor['name']}")
            continue

        layer, projection = int(match[1]), match[2]
        width = 2304 if projection == "gate_up" else 1152
        elements = width * 2304 * 128
        if tensor["shape"] != [width, 2304, 128] or tensor["elements"] != elements:
            raise ValueError(f"unexpected expert layout {tensor['name']}")
        packed_bytes = elements // 64 * 18
        if tensor["bytes"] % EXPERT_ALIGNMENT or packed_bytes % EXPERT_ALIGNMENT:
            raise ValueError(f"unexpected payload alignment {tensor['name']}")
        banks.append({
            "layer": layer,
            "projection": projection,
            "source_type": tensor["dtype"],
            "source_bytes": tensor["bytes"],
            "packed_bytes": packed_bytes,
            "saved_bytes": tensor["bytes"] - packed_bytes,
        })

    expected = {(layer, projection) for layer in range(24) for projection in ("gate_up", "down")}
    if len(banks) != 48 or {(bank["layer"], bank["projection"]) for bank in banks} != expected:
        raise ValueError(f"{path}: expected both expert banks in each physical layer")
    return sorted(banks, key=lambda bank: (bank["layer"], bank["projection"])), hashlib.sha256(raw).hexdigest()


def scenario(banks, source_size):
    saving = sum(bank["saved_bytes"] for bank in banks)
    return {"banks": len(banks), "projected_bytes": source_size - saving, "saved_bytes": saving}


def minimum_down_banks(banks, source_size, target_size):
    selected = []
    projected = source_size
    for bank in sorted(banks, key=lambda bank: (-bank["saved_bytes"], bank["layer"])):
        if projected < target_size:
            break
        selected.append(bank)
        projected -= bank["saved_bytes"]
    return {
        "physical_layers": [bank["layer"] for bank in selected],
        "target_bytes": target_size,
        "beats_target": projected < target_size,
        **scenario(selected, source_size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventories", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    pins = json.loads(args.manifest.read_text())["checkpoint_pins"]
    result = {}
    for label in CONTROLS:
        size = pins[label]["bytes"]
        banks, inventory_sha = load_inventory(args.inventories / f"{label}-inventory.json", pins[label])
        smaller = [bank for bank in banks if bank["saved_bytes"] > 0]
        down = [bank for bank in smaller if bank["projection"] == "down"]
        result[label] = {
            "source_file_bytes": size,
            "source_sha256": pins[label]["sha256"],
            "source_inventory_sha256": inventory_sha,
            "bank_inventory": banks,
            "scenarios": {
                "layer_6": scenario([bank for bank in banks if bank["layer"] == 6], size),
                "all_48_banks": scenario(banks, size),
                "all_banks_with_smaller_payload": scenario(smaller, size),
                "smaller_banks_outside_repeated_core": scenario(
                    [bank for bank in smaller if bank["layer"] not in range(6, 18)], size,
                ),
                "smaller_down_banks": scenario(down, size),
            },
        }
        target = pins["gsq-q2-k-xl"]["bytes"]
        if label == "gsq-iq3-s":
            result[label]["down_banks_to_beat_gsq_q2_k_xl"] = minimum_down_banks(down, size, target)

    print(json.dumps({"kind": "file_size_projection", "controls": result}, indent=2))


if __name__ == "__main__":
    main()
