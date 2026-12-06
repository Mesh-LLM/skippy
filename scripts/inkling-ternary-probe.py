#!/usr/bin/env python3
"""Qualify packed Inkling expert matmuls against a float oracle on CPU and Metal."""
import argparse
import ctypes as c
import json
from pathlib import Path

import gguf
import numpy as np

PTR, INT, I64, SIZE = c.c_void_p, c.c_int, c.c_int64, c.c_size_t
TYPE = gguf.GGMLQuantizationType


class Init(c.Structure):
    _fields_ = [("size", SIZE), ("buffer", PTR), ("no_alloc", c.c_bool)]


def function(lib, name, result, *args):
    method = getattr(lib, name)
    method.restype, method.argtypes = result, args
    return method


class Graph:
    def __init__(self, lib_dir, device):
        base = c.CDLL(str(lib_dir / "libggml-base.dylib"))
        driver = c.CDLL(str(lib_dir / f"libggml-{device}.dylib"))
        self.backend = function(driver, f"ggml_backend_{device}_init", PTR)()
        if not self.backend:
            raise RuntimeError(f"{device} backend unavailable")
        self.name = function(base, "ggml_backend_name", c.c_char_p, PTR)(self.backend).decode()
        self.init = function(base, "ggml_init", PTR, Init)
        self.free = function(base, "ggml_free", None, PTR)
        self.backend_free = function(base, "ggml_backend_free", None, PTR)
        self.alloc = function(base, "ggml_backend_alloc_ctx_tensors", PTR, PTR, PTR)
        self.buffer_free = function(base, "ggml_backend_buffer_free", None, PTR)
        self.make2d = function(base, "ggml_new_tensor_2d", PTR, PTR, INT, I64, I64)
        self.make3d = function(base, "ggml_new_tensor_3d", PTR, PTR, INT, I64, I64, I64)
        self.matmul = function(base, "ggml_mul_mat_id", PTR, PTR, PTR, PTR, PTR)
        self.new_graph = function(base, "ggml_new_graph", PTR, PTR)
        self.expand = function(base, "ggml_build_forward_expand", None, PTR, PTR)
        self.supports = function(base, "ggml_backend_supports_op", c.c_bool, PTR, PTR)
        self.compute = function(base, "ggml_backend_graph_compute", INT, PTR, PTR)
        self.set = function(base, "ggml_backend_tensor_set", None, PTR, PTR, SIZE, SIZE)
        self.get = function(base, "ggml_backend_tensor_get", None, PTR, PTR, SIZE, SIZE)

    def run(self, packed, shape, values, ids):
        experts, rows, width = shape
        tokens, used = ids.shape
        ctx = self.init(Init(1024 * 1024, None, True))
        if not ctx:
            raise RuntimeError("graph context allocation failed")
        buffer = None
        try:
            weights = self.make3d(ctx, TYPE.Q2_0, width, rows, experts)
            inputs = self.make3d(ctx, TYPE.F32, width, values.shape[1], tokens)
            routes = self.make2d(ctx, TYPE.I32, used, tokens)
            output = self.matmul(ctx, weights, inputs, routes)
            if not self.supports(self.backend, output):
                raise RuntimeError(f"{self.name} does not support this packed indexed operation")
            graph = self.new_graph(ctx)
            self.expand(graph, output)
            buffer = self.alloc(ctx, self.backend)
            if not buffer:
                raise RuntimeError("backend tensor allocation failed")
            for tensor, source in ((weights, packed), (inputs, values), (routes, ids)):
                self.set(tensor, source.ctypes.data, 0, source.nbytes)
            status = self.compute(self.backend, graph)
            if status != 0:
                raise RuntimeError(f"{self.name} graph execution returned {status}")
            result = np.empty((tokens, used, rows), dtype=np.float32)
            self.get(output, result.ctypes.data, 0, result.nbytes)
            return result
        finally:
            if buffer:
                self.buffer_free(buffer)
            self.free(ctx)


def qualify(model, lib_dir, layer=0):
    loaded = gguf.GGUFReader(model)
    names = {f"blk.{layer}.ffn_{bank}_exps.weight" for bank in ("gate_up", "down")}
    banks = [
        tensor for tensor in loaded.tensors
        if tensor.name in names
    ]
    if len(banks) != 2 or any(t.tensor_type != TYPE.Q2_0 for t in banks):
        raise ValueError(f"probe requires the packed layer-{layer} gate/up and down banks")
    cpu, metal = (Graph(lib_dir, device) for device in ("cpu", "metal"))
    try:
        rng = np.random.default_rng(17)
        for bank in banks:
            shape = tuple(reversed(bank.shape.tolist()))
            for tokens in (1, 8, 64, 128):
                used = 8
                fanout = 1 if shape[-1] == 2304 else used
                # A power-of-two scale makes the CPU's quantized activations exact.
                values = rng.integers(-1, 2, (tokens, fanout, shape[-1])).astype("f4") * (127 / 128)
                ids = rng.integers(0, shape[0], (tokens, used), dtype=np.int32)
                ids[:, 0] = ids[:, 1]
                ids[::3, -1] = -1
                expected = np.zeros((tokens, used, shape[1]), dtype=np.float32)
                dense = {int(i): gguf.dequantize(bank.data[i], TYPE.Q2_0) for i in np.unique(ids) if i >= 0}
                for token, row in enumerate(ids):
                    for slot, expert in enumerate(row):
                        if expert >= 0:
                            expected[token, slot] = dense[expert] @ values[token, slot % fanout]
                stats = {}
                for backend in (cpu, metal):
                    got = backend.run(bank.data, shape, values, ids)
                    if not np.isfinite(got).all() or not np.all(got[ids < 0] == 0):
                        raise RuntimeError(f"{backend.name}: nonfinite output or nonzero masked row")
                    error = np.abs(got - expected)
                    limit = 3e-5 + 1e-5 * np.abs(expected)
                    if np.any(error > limit):
                        raise RuntimeError(f"{backend.name}: {bank.name}, {tokens} tokens: max error {error.max()}")
                    stats[backend.name] = float(error.max())
                print(json.dumps({"bank": bank.name, "shape": shape, "tokens": tokens,
                                  "routes": used, "activation_fanout": fanout,
                                  "masked_routes": int((ids < 0).sum()), "max_abs_error": stats}), flush=True)
    finally:
        cpu.backend_free(cpu.backend)
        metal.backend_free(metal.backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("native_lib_dir", type=Path)
    parser.add_argument("--layer", type=int, choices=range(24), metavar="0–23", default=0)
    args = parser.parse_args()
    qualify(args.gguf, args.native_lib_dir.resolve(), args.layer)


if __name__ == "__main__":
    main()
