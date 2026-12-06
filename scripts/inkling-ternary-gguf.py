#!/usr/bin/env python3
"""Overlay fitted ternary Inkling 2 Mini banks on a converted, monolithic GGUF.

Use the pinned llama.cpp gguf-py on PYTHONPATH. Supply pairs named
<tensor stem>.trits.npy and <tensor stem>.scales.npy (e.g.
blk.0.ffn_gate_up_exps.trits.npy). Trits are int8 [expert, output, input];
gate rows precede up rows, as in the output of the Inkling converter.
Scales are little-endian FP16 [expert, output, input/group], for group 64
or 128, and include any original per-expert outer weight scale.
"""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import gguf
import numpy as np

BANK = re.compile(r"blk\.(0|[1-9][0-9]*)\.ffn_(gate_up|down)_exps")
BLOCK_WEIGHTS = 64
BLOCK_BYTES = 18
SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)
CHUNK_EXPERTS = 2


def pack_q2(trits, scales):
    if trits.dtype != np.int8 or trits.shape[-1] % BLOCK_WEIGHTS:
        raise ValueError("expected int8 trits with input width divisible by 64")
    if scales.dtype != np.dtype("<f2") or scales.shape[:-1] != trits.shape[:-1]:
        raise ValueError("expected little-endian FP16 scales for each expert row")
    groups = scales.shape[-1]
    if not groups or trits.shape[-1] not in (64 * groups, 128 * groups):
        raise ValueError("expected scale groups of 64 or 128 trits")
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("scales must be finite and nonnegative")
    if trits.min() < -1 or trits.max() > 1:
        raise ValueError("trits must be -1, 0, or +1")
    if trits.shape[-1] == 128 * groups:
        scales = np.repeat(scales, 2, axis=-1)
    codes = (trits + 1).astype(np.uint8).reshape(*scales.shape, 16, 4)
    data = np.empty((*scales.shape, BLOCK_BYTES), dtype=np.uint8)
    data[..., :2] = scales.copy(order="C").view(np.uint8).reshape(*scales.shape, 2)
    data[..., 2:] = np.bitwise_or.reduce(codes << SHIFTS, axis=-1)
    return data


def unpack_q2(data):
    codes = (data[..., 2:, None] >> SHIFTS) & 3
    if (codes == 3).any():
        raise ValueError("Q2_0 payload contains the unused fourth code")
    scales = data[..., :2].copy().view("<f2").squeeze(-1)
    trits = codes.reshape(*data.shape[:-1], BLOCK_WEIGHTS).astype(np.int8) - 1
    return trits, scales


def replacements(directory, source, temporary, reference):
    tensors = {t.name: t for t in source.tensors}
    prepared, removed = {}, set()
    files = set(directory.glob("*.npy"))
    for path in sorted(directory.glob("*.trits.npy")):
        stem = path.name.removesuffix(".trits.npy")
        layer_bank = BANK.fullmatch(stem)
        name = f"{stem}.weight"
        companion = directory / f"{stem}.scales.npy"
        files -= {path, companion}
        if layer_bank is None or name not in tensors or not companion.is_file():
            raise ValueError(f"invalid or incomplete overlay for {name}")
        trits = np.load(path, mmap_mode="r", allow_pickle=False)
        scales = np.load(companion, mmap_mode="r", allow_pickle=False)
        shape = tuple(reversed(tensors[name].shape.tolist()))
        expected_width = 2304 if layer_bank[2] == "gate_up" else 1152
        if shape != (128, 2304, expected_width) or trits.shape != shape:
            raise ValueError(f"{name}: expected Inkling 2 Mini dimensions, got {shape} and {trits.shape}")
        bank_scale = f"{stem}.scale"
        if f"{stem}.input_scale" in tensors:
            raise ValueError(f"{name}: input activation scaling requires a separate conversion")
        if bank_scale in tensors:
            if tensors[bank_scale].shape.tolist() != [128]:
                raise ValueError(f"{bank_scale}: expected one outer weight scale per expert")
            removed.add(bank_scale)
        qtype = gguf.GGMLQuantizationType.F16 if reference else gguf.GGMLQuantizationType.Q2_0
        packed_shape = (*shape[:-1], shape[-1] // BLOCK_WEIGHTS * BLOCK_BYTES)
        output = np.lib.format.open_memmap(
            temporary / f"{stem}.npy", mode="w+",
            dtype="<f2" if reference else "u1",
            shape=shape if reference else packed_shape,
        )
        for first in range(0, shape[0], CHUNK_EXPERTS):
            chunk = slice(first, first + CHUNK_EXPERTS)
            packed = pack_q2(trits[chunk], scales[chunk])
            decoded, recovered = unpack_q2(packed)
            expected = scales[chunk]
            if expected.shape[-1] != recovered.shape[-1]:
                expected = np.repeat(expected, 2, axis=-1)
            if not np.array_equal(decoded.reshape(trits[chunk].shape), trits[chunk]):
                raise ValueError(f"{name}: trit round-trip changed")
            if not np.array_equal(recovered.view("<u2"), expected.view("<u2")):
                raise ValueError(f"{name}: scale bit patterns changed")
            if reference:
                output[chunk] = (decoded * recovered[..., None]).reshape(trits[chunk].shape)
            else:
                output[chunk] = packed.reshape(output[chunk].shape)
        output.flush()
        prepared[name] = (output, qtype)
    if not prepared or files:
        raise ValueError(f"expected complete bank pairs; unmatched input files: {sorted(files)}")
    return prepared, removed


def export(base, inputs, output, reference=False):
    if output.exists():
        raise FileExistsError(output)
    source = gguf.GGUFReader(base)
    architecture = source.get_field("general.architecture")
    if (
        source.endianess != gguf.GGUFEndian.LITTLE
        or architecture is None
        or architecture.contents() != "inkling2_loop"
        or any(key.startswith("split.") for key in source.fields)
    ):
        raise ValueError("expected a little-endian monolithic Inkling 2 Loop GGUF")
    with tempfile.TemporaryDirectory(prefix=".inkling-ternary-", dir=output.parent) as tmp:
        temporary = Path(tmp)
        prepared, removed = replacements(inputs, source, temporary, reference)
        pending = temporary / "model.gguf"
        writer = gguf.GGUFWriter(pending, "inkling2_loop")
        writer.data_alignment = int(source.alignment)
        for key, field in source.fields.items():
            if key == "general.architecture" or key.startswith("GGUF."):
                continue
            subtype = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(key, field.contents(), field.types[0], subtype)
        for tensor in source.tensors:
            if tensor.name not in removed:
                data, qtype = prepared.get(tensor.name, (tensor.data, tensor.tensor_type))
                writer.add_tensor(tensor.name, data, raw_dtype=qtype)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        result = gguf.GGUFReader(pending)
        seen = {tensor.name: tensor for tensor in result.tensors}
        if set(seen) != {tensor.name for tensor in source.tensors} - removed:
            raise ValueError("output tensor roster changed unexpectedly")
        report = []
        for tensor in source.tensors:
            if tensor.name in removed:
                continue
            actual = seen[tensor.name]
            data, qtype = prepared.get(tensor.name, (tensor.data, tensor.tensor_type))
            if (
                actual.tensor_type != qtype
                or not np.array_equal(actual.shape, tensor.shape)
                or actual.n_bytes != data.nbytes
                or actual.data_offset % source.alignment
            ):
                raise ValueError(f"{tensor.name}: invalid emitted shape, type, length, or offset")
            before, after = data.view(np.uint8).reshape(-1), actual.data.view(np.uint8).reshape(-1)
            for first in range(0, actual.n_bytes, 16 * 1024 * 1024):
                chunk = slice(first, first + 16 * 1024 * 1024)
                if not np.array_equal(before[chunk], after[chunk]):
                    raise ValueError(f"{tensor.name}: output payload differs")
            if tensor.name in prepared:
                report.append({
                    "name": actual.name,
                    "type": qtype.name,
                    "shape": actual.shape.tolist(),
                    "bytes": actual.n_bytes,
                    "offset": actual.data_offset,
                })
        for key, field in source.fields.items():
            if not key.startswith("GGUF."):
                written = result.get_field(key)
                if written is None or field.types != written.types or field.contents() != written.contents():
                    raise ValueError(f"GGUF metadata changed: {key}")
        os.link(pending, output)
    return {"output": str(output), "banks": report, "removed_outer_scales": sorted(removed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("banks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-f16", action="store_true", help="expand the same trits and scales for parity")
    args = parser.parse_args()
    print(json.dumps(export(args.base, args.banks, args.output, args.reference_f16)))


if __name__ == "__main__":
    main()
