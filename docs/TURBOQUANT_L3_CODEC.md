# TurboQuant as a lossy L3 KV codec

The durable prefix cache (L3) keeps each prefix as a content-addressed
segment. With the default codec it stores the exact KV page the runtime
exported (`native-kv-page`), and an L3 hit restores it bit for bit. Two
opt-in codecs replace that page with a smaller lossy archive:

| `kv_cache.codec` | Archive | Where it is encoded and decoded | KV page types accepted |
|---|---|---|---|
| `native` (default) | none, the exact page | not applicable | all |
| `cachegen` | CacheGen | the device, on Metal | `f32`/`f16` K with `f32`/`f16` V, excluding `f16` K with `f16` V |
| `turboquant` | TurboQuant: Q8_0 keys, 4-bit rotated values | the host, in pure Rust | `f16` or `f32` for both K and V |

Both lossy codecs apply to single-component pages only. A page the selected
codec does not accept, including a page whose V rows are block-quantized
(`turbo4`), is stored as the exact native page instead.

Each archive is recorded in the L3 manifest with its codec name and version,
its class (`lossy`), the length of the page it decodes to, and a calibration
digest. A lossy segment never satisfies an exact lookup, and each codec has its
own exact-state identity, so switching `kv_cache.codec` off, or switching
between codecs, never restores a page written by the other.

TurboQuant's archive contains no tiles and no per-model calibration; the
calibration digest is the BLAKE3 digest of the archive bytes.

## How the TurboQuant codec uses the host

The codec converts one layer at a time. A layer's keys and values do not depend
on any other layer, so the layers of a page are handed to the available cores
from a shared queue, and both encoding and decoding take all cores of the host
while they run. The page is read and written directly; nothing but one row of
`f32` values per core is allocated.

Writing half floats is the largest single cost of a decode. On AArch64 the
codec writes them with the hardware conversion, which rounds to nearest even
like the software conversion it replaces; NaN samples and other architectures
use the software conversion.

## Measurement

Run on 2026-12-24 from branch `feat/turbo4-l3-codec` with the `ci-perf` build
profile. The machine-readable result is
[`turboquant-l3-qwen3-4b-19k-summary.json`](turboquant-l3-qwen3-4b-19k-summary.json).

- Hardware: Apple M5 Max, 128 GiB, 18 cores, Metal backend, local disk.
- Model: `unsloth/Qwen3-4B-Instruct-2507-GGUF` `Q4_K_M`,
  `sha256:3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`,
  all 36 layers, 1024 K and V channels per token.
- Baseline: the exact `native-kv-page` segment for the same exported page.
- Workload: one 19,000-token deterministic synthetic prefix with `f16` K and
  `f16` V (a 19,001-token, 2,801,664,000-byte KV page), persisted to and read
  from disk, then 64 teacher-forced continuation steps.
- Command: `skippy-correctness state-handoff --state-payload-kind
  kv-recurrent --prefix-token-count 19000 --cache-hit-repeats 3` with
  `--cachegen-gate` or `--turboquant-gate`.

The exact page gives a cache-hit first token in 156 ms against 10,273 ms to
recompute the prefix (66x).

| Metric | Exact native page | CacheGen archive | TurboQuant archive |
|---|---:|---:|---:|
| Stored bytes | 2,801,664,000 | 735,439,216 | 1,105,344,080 |
| Fraction of native bytes | 1.000 | 0.263 | 0.395 |
| Encode | not needed | 2,770 ms | 364 ms |
| Host decode of the archive | not needed | not decoded on the host | 129 ms |
| Persist, including encode | 289 ms | 2,874 ms | 474 ms |
| Read from disk | 182 ms | 48 ms | 70 ms |
| Import into the runtime | 233 ms | 166 ms | 256 ms |
| Restore to first token | 441 ms | 229 ms | 340 ms |
| p99 decode | 26.2 ms | 14.7 ms | 14.6 ms |
| Key NMSE against the exported page | 0 | 0.0366 | 0.00080 |
| Value NMSE against the exported page | 0 | 0.0705 | 0.0022 |
| Greedy tokens agreeing with the exact page | 64 of 64 | 64 of 64 | 64 of 64 |
| Mean absolute entropy drift | 0 | 1.28e-3 | 1.73e-6 |
| Maximum absolute top-logprob drift | 0 | 9.11e-3 | 1.90e-6 |
| Acceptance gate | passes | passes | passes |

Each lossy column is compared with the native arm of its own run, measured in
the same process. The native column shows the arm paired with the TurboQuant
run; the arm paired with the CacheGen run persisted in 236 ms, read in 185 ms,
imported in 239 ms and reached its first token in 448 ms. The exact page's disk
timings move between runs because its 2.8 GB write competes with other disk
traffic.

The TurboQuant import is its host decode followed by the native page import.
The host decode is also timed on its own above.

## Reading the result

- **Accuracy.** TurboQuant reproduced every greedy token of the exact page on
  this workload, with key and value error 45.7 and 32.2 times lower than
  CacheGen, and next-token drift about three orders of magnitude smaller.
- **Size.** TurboQuant stores 39.5% of the exact page and CacheGen 26.3%. Both
  also shrink the read and write traffic to and from disk by the same factor.
- **Restore latency.** TurboQuant restores to the first token 1.3 times faster
  than the exact page and CacheGen 1.9 times faster. TurboQuant decodes at
  about 20 GB/s of KV page across the cores of this host, so its restore costs
  the smaller read, a short decode and the same page import as the exact page.
- **Persist latency.** Writing a TurboQuant segment takes 1.6 times as long as
  writing the exact page: the 364 ms encode costs more than the 2.8 GB to
  1.1 GB reduction saves on a disk this fast. CacheGen encoding is slower still.

The first implementation of the codec converted every layer in sequence on one
thread and wrote each half float in software. It took 7,149 ms to encode and
6,752 ms to decode this page, so a restore reached its first token in 6,989 ms
against 638 ms for the exact page and failed the gate. Those figures are kept
in the summary file as `turboquant_gate_single_threaded_superseded`.

## Follow-ups not covered

- Measure both codecs over a throughput-limited store, on a longer prefix, and
  on a host with fewer cores than this one.
- The hardware half-float conversion is implemented for AArch64 only; other
  architectures were not measured.
- Storing block-quantized (`q8_0` key, `turbo4` value) pages as TurboQuant
  archives. Those pages are already about 39% of the `f16` size and are exact,
  so transcoding them to the TurboQuant archive saves nothing.
