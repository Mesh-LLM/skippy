# Configuration

Skippy's standalone configuration is owned by the `skippy` command. It does
not read MeshLLM configuration files or depend on a plugin host.

## Serving settings

Use `skippy serve --help` for the complete option list and
`skippy serve --print-effective-config` to inspect the resolved launch without
loading a model. Settings resolve in this order:

1. command-line options;
2. `SKIPPY_SERVE_*` environment variables;
3. a versioned TOML file supplied with `--settings`;
4. Skippy defaults.

The [serving settings reference](SERVING_SETTINGS.md) documents every TOML
section, environment mapping, default, and mode constraint.

## Models and publication

Hugging Face cache and authentication follow the standard `HF_HOME`,
`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, and token settings. Remote curated
catalog reads use `meshllm/catalog` by default.
`SKIPPY_MODEL_CATALOG=namespace/name` selects another Hugging Face dataset
repository with the same catalog format.
Layer-package publication also requires `SKIPPY_PACKAGE_BUCKET` and an explicit
authenticated destination.

## Native runtimes

The CLI discovers verified runtimes beside the executable and in the platform
cache directory. Override discovery with `--runtime-bundle` or
`SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR`; override the cache with
`--runtime-cache` or `SKIPPY_NATIVE_RUNTIME_CACHE_DIR`.

Private release assets are not fetched anonymously. Download a complete bundle
with an authenticated GitHub client, verify it, and point Skippy at the local
runtime bundle.

### Experimental Inkling 2 Mini prefill on Metal

The native Metal runtime has two independent, opt-in prefill optimizations for
Apple GPU family 10. Both can change logits and generated text. Leave them
unset to keep the default arithmetic. Set them before loading the model and
use a fresh process and separate prompt caches when comparing settings.

- `INKLING2_PREFILL_INT8=1` quantizes eligible dense projections in groups
  of 256 values and routed expert products by row. It needs a positive
  `INKLING2_PREFILL_CACHE_MIB` limit. This limit covers the cached expert
  panels, their scales and the dense copies. It excludes the original model,
  KV cache and temporary activations. If the extra data does not fit, the
  runtime keeps the exact panels that fit. Check the model-load log for
  `dense matrices for INT8 prefill` to confirm that packing succeeded.
- `GGML_METAL_CTL_SPLIT_K=1` splits eligible controller projections into
  eight partial sums for microbatches of 64 through 512 tokens. It changes
  the order of floating-point addition independently of the panel budget.

For example, Inkling 2 Mini UD-Q4_K_M required 11,648.85 MiB for 20 expert
pairs with scales and 144 dense copies on an M5 Max. To try both settings in
a shell for a fresh model load, run

```sh
export INKLING2_PREFILL_CACHE_MIB=11649
export INKLING2_PREFILL_INT8=1
export GGML_METAL_CTL_SPLIT_K=1
```

The on-disk GGUF is unchanged. Single-token decoding can read the same
cached panels. Its kernels and prompt state can both differ. Measurements
cover single-device inference only.

#### Repeated prompt shapes with plain decoding

If requests often have the same prompt length and use one sequence, try
these settings in a dedicated process before loading the model.

```sh
export LLAMA_GRAPH_SLOTS=1
export LLAMA_GRAPH_SLOT_TOKENS=1
```

This gives single-token decode a separate scheduler. The main scheduler
can then reuse the previous prompt graph when the input shape and memory
layout match. Every prompt token is processed again. Changing the prompt
length can require a rebuild.

With a 4,608-token context and Q8_0 keys and values, the extra scheduler
reserved about 20 MiB of compute buffers outside the panel cache limit.
Check the load log for `parked decode graphs`. Both variables override
[graph settings](SERVING_SETTINGS.md#mode-and-resource-constraints) for every
context in the process, including speculative verification. Unset both
to restore the runtime's choice.

### Optional DFlash lookup

Local DFlash can propose continuations from repeated text within the current
request. Set `SKIPPY_DFLASH_HISTORY_ROWS` to enable response lookup. The
verification window is capped at the batch size and 64 rows, including the
anchor. A window below four rows disables lookup. With history enabled,
`SKIPPY_DFLASH_PROMPT_ROWS` also permits prompt lookup up to the history
window size. For example, to test a 32-row response window and a 16-row
prompt window in a fresh process, run

```sh
export SKIPPY_DFLASH_HISTORY_ROWS=32
export SKIPPY_DFLASH_PROMPT_ROWS=16
```

The target verifies each proposal. The row settings are independent of
`--dflash-max-tokens` and the adaptive neural draft width. With a seven-token
neural limit, a 32-row lookup can verify 31 proposed tokens and the anchor
if the batch and remaining response budget allow it.

Two consecutive lookups with no accepted draft tokens pause both lookup
sources for eight more output tokens. Any accepted draft token resets the
miss count. Neural and serial decoding continue during the pause.

Both settings default to off. Check
normal stopping and text quality separately from fixed-length throughput.
The [Inkling research kit](../scripts/experiments/inkling-metal/README.md)
records the comparisons and keeps the wide prefill and cache experiments
out of the default build.

## Repository automation

Build, test, and release settings are expressed through the root `Justfile` and
shell and Python commands under `scripts/`. See [CONTRIBUTING.md](../CONTRIBUTING.md).
