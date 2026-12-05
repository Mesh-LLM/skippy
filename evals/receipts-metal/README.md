# Metal receipt rounding: kernel calibration

This tool captures the arithmetic of the Metal Q8_0 kernels, which the
`Raw`, `F16Weights` and `MetalTensor` profiles model. It is a **kernel
calibration**, not end-to-end receipt qualification. Receipts on Metal are
admitted only for Q8_0 matrices on the GPU, prefill kernel and macOS
combinations that passed the served
audits in
[`docs/design/RECEIPTS_MEASUREMENTS.md`](../../docs/design/RECEIPTS_MEASUREMENTS.md#metal-2026-12-02-m5-max-qualification-on-skippy)
and the
[lab runs of 2026-12-03](../../docs/design/RECEIPTS_MEASUREMENTS.md#metal-2026-12-03-apple-m-series-qualification-on-skippy).
A pass of this fixture alone does not qualify another weight type. Neither Metal profile is selected for CPU or CUDA.

## Result

On Apple M5 Max / macOS 27.2.1, Q8_0 matrix products from the prepared
llama.cpp pin `8954f194837d2ec4d5f67f20c81b84abe63883ba`, with the patch queue
from Skippy #180 (`5b554478292a319549ce1a5822eee598d8fcfa84`), fit the
profiles below. New captures on 2026-12-02 at the pin
`918fe468dbaae80bcdaf975c1b368023f2578ead` were the same bytes.

- Decode: ordinary dequantized weights and f32 activations (`Raw`).
- Legacy prefill: both weights and activations rounded to f16 (`F16Weights`).
- Tensor-API prefill: weights rounded to f16, activations with their low 13
  fraction bits discarded, preserving the f32 exponent (`MetalTensor`).
  This is an observed arithmetic model, not an Apple API guarantee or a
  claim about every device or input range. In particular it is **not** the
  usual round-to-nearest f16 conversion.

Captured 2026-11-25, K=256, M=16, N=17. Relative error uses the production
matrix check and its activation-derived floor; no near-tie repair was used:

| Prefill path | Maximum error against Raw | Maximum error against the Metal profile |
|---|---:|---:|
| Tensor API | 4.23438e-4 | 7.56634e-8 |
| Legacy | 4.23677e-4 | 9.27801e-8 |

The offline regression requires error below 2e-6 (well below the unchanged
production tolerance of 1e-3), checks decode separately, and rejects outputs
scaled by 5%. This negative control is **not** a wrong-model serving audit.
The legacy mode was tested on the same M5; this does not qualify older Macs.
This fixture makes no performance or recording overhead claim.

## Reproduce

All native inputs come from the repository's prepared source; this tool
adds no dependencies and downloads no models. Metal absence is a failure,
not a passing skip. An older device without the tensor API may fail the
tensor-profile comparison; that is not qualification for that device.

```sh
just receipts-metal-build
captures=$(mktemp -d)
env -u GGML_METAL_TENSOR_DISABLE target/receipts-metal/receipts-metal-capture \
  > "$captures/tensor.f32le" 2> "$captures/tensor.log"
GGML_METAL_TENSOR_DISABLE=1 target/receipts-metal/receipts-metal-capture \
  > "$captures/legacy.f32le" 2> "$captures/legacy.log"
SKIPPY_METAL_CAPTURE_DIR="$captures" just with-lld cargo test --locked -p skippy-receipts -- --nocapture
```

Check every command's exit status before treating the next as evidence.
Keep the logs: they identify the device and compiled kernels. Default
`cargo test -p skippy-receipts` uses the checked-in captures, requires no
Metal device, and must not be described as a new hardware run. Setting
`SKIPPY_METAL_CAPTURE_DIR` requires both fresh files; missing or truncated
captures fail instead of falling back to saved fixtures.

### Fixture format and provenance

The files under `crates/skippy-receipts/tests/fixtures/metal/` are generated
synthetic data from `capture.cpp` under the repository's Apache-2.0 license,
not model weights or user prompts. Each is 34,944 bytes, little-endian f32:

1. 16 rows of 256 Q8_0 weights, dequantized by ggml to f32 (4,096 floats).
2. 17 input columns of 256 values (4,352 floats).
3. Metal output for the first input as decode (16 floats).
4. Metal output for all inputs as prefill (272 floats).

SHA-256:

- `tensor.f32le`: `243884fd23df294a296f763ed6483b8459044e364cfce84fc5a9cafaa639249b`
- `legacy.f32le`: `86cfd49af7e76a0ad555a8c9ccdd752e1fb6704b897ac1fe146a98760a75c9e1`

The test reads these outputs; it never generates its expected output with
the Rust rounding implementation under test.

## Qualification status

Metal was enabled for one configuration after these gates. The evidence is
in the measurement that the first section links.

| Gate | Status on Apple M5 Max, 2026-12-02 |
|---|---|
| Weight rounding in the output head: guide rows, full-row checks and head-key projections of `rᵀround(W)` | Done. A Q8_0 head key holds a second vector set, and the cache loader rebuilds a key without it |
| Served turn, signed receipt, opening, audit and offline recheck with Q8_0, on both kernel paths | Pass for short and long prefill, decode, sampling, a cached prefix and a two-stage split. More than one lane is not measured |
| A lower quantization that claims Q8_0 fails live and offline | Pass in the ignored native control on both kernel paths. Serving refuses the Q6_K file before it records |
| Receipts on and off on one release build | Decode is 1% to 4% slower, against a budget of 3%. The cost of prefill is inside the noise. Openings took 0.14 s to 1.5 s. Memory is not measured |
| Admission only for qualified combinations | Exact device description, Q8_0 for every matrix of the loaded files, full offload to one GPU, no host experts. Everything else serves without receipts |

Still without receipts on Metal: Q4_K, which has a separate dequantization
mismatch, every other K-quant, F32, F16 and BF16 matrices, partial offload,
MoE host experts, and every combination of Metal GPU, prefill kernel and
release of macOS that has not passed the qualification.

On an Apple M4, llama.cpp turns the tensor API off, and a capture there
on 2026-12-02 was the same bytes as `legacy.f32le`. With
`GGML_METAL_TENSOR_ENABLE` set, the tensor kernel of the M4 multiplies f16
weights with unrounded f32 activations, which no profile models: audits
pass there with a margin of 3.7 times, not 300.

On 2026-12-03 the captures ran on an Apple M1, M1 Ultra, M2, M3 Ultra and
M6. The default kernel of the M6 gave the bytes of `tensor.f32le`, and
the default kernel of each of the others the bytes of `legacy.f32le`.
An Apple M5 Pro gave the bytes of `tensor.f32le` by default and of
`legacy.f32le` with the tensor API off.

Serving admits a GPU, a prefill kernel and a release of macOS only
together, and only after they passed. To qualify a new GPU or a new
release of macOS, run on that machine the captures above, the ignored
control `metal_q8_positive_and_q6_as_q8_numerical_rejection` and the
served audits, once for each prefill kernel to admit
(`GGML_METAL_TENSOR_DISABLE` selects the older one). Add the result to
the measurements, and then one entry for each kernel that passed to
`QUALIFIED` in `crates/skippy-serving/src/receipts/metal_kernel.rs`. A
capture that differs from both fixtures needs a profile first.
