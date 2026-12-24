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
own exact-state identity namespace, so switching `kv_cache.codec` off, or
switching between codecs, never restores a page written by the other.

TurboQuant's archive contains no tiles and no per-model calibration; the
calibration digest is the BLAKE3 digest of the archive bytes.

## Measurement

Run on 2026-12-24 from branch `feat/turbo4-l3-codec` with the `ci-perf` build
profile. The machine-readable result is
[`turboquant-l3-qwen3-4b-19k-summary.json`](turboquant-l3-qwen3-4b-19k-summary.json).

- Hardware: Apple M5 Max, 128 GiB, Metal backend, local disk.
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

The exact page gives a cache-hit first token in 153 ms against 9,870 ms to
recompute the prefix (64.6x).

| Metric | Exact native page | CacheGen archive | TurboQuant archive |
|---|---:|---:|---:|
| Stored bytes | 2,801,664,000 | 735,439,216 | 1,105,344,080 |
| Fraction of native bytes | 1.000 | 0.263 | 0.395 |
| Encode | not needed | 3,121 ms | 7,149 ms |
| Persist, including encode | 239 / 827 ms | 3,241 ms | 7,510 ms |
| Read from disk | 211 / 295 ms | 65 ms | 62 ms |
| Import into the runtime | 279 / 316 ms | 266 ms | 6,900 ms |
| Restore to first token | 516 / 638 ms | 347 ms | 6,989 ms |
| Continuation decode | 74.8 / 77.9 tok/s | 75.7 tok/s | 73.7 tok/s |
| p99 decode | 25.6 / 26.4 ms | 15.4 ms | 27.4 ms |
| Key NMSE against the exported page | 0 | 0.0366 | 0.00080 |
| Value NMSE against the exported page | 0 | 0.0705 | 0.0022 |
| Greedy tokens agreeing with the exact page | 64 of 64 | 64 of 64 | 64 of 64 |
| Mean absolute entropy drift | 0 | 1.28e-3 | 1.73e-6 |
| Maximum absolute top-logprob drift | 0 | 9.11e-3 | 1.90e-6 |
| Acceptance gate | passes | passes | fails on restore to first token |

The native column lists the arm paired with the CacheGen run, then the arm
paired with the TurboQuant run. The exact page's persist and read times differ
between the two runs because the 2.8 GB write competes with other disk traffic;
the lossy archives were written in the same process as their paired native arm.

The TurboQuant import is its host decode followed by the native page import.
The import alone took about as long as the encode, so the codec runs at
roughly 390 MB/s of KV page on encode and 415 MB/s on decode on this host.

## Reading the result

- **Accuracy.** TurboQuant reproduced every greedy token of the exact page on
  this workload, with key and value error 45.7 and 32.2 times lower than
  CacheGen, and next-token drift about three orders of magnitude smaller.
- **Size.** TurboQuant stores 39.5% of the exact page and CacheGen 26.3%. Both
  also shrink the read and write traffic to and from disk by the same factor.
- **Latency.** CacheGen decodes on the device and restores to the first token
  1.5 times faster than the exact page. TurboQuant is encoded and decoded on
  the host in a single thread, and on a host whose disk moves the exact page
  faster than the codec converts it, encoding costs 9.1 times the exact
  persist and restoring costs 11.0 times the exact restore to first token.
  That is why TurboQuant fails the gate's restore-to-first-token criterion
  here. Steady-state decoding is unaffected.

On this host TurboQuant trades restore latency for accuracy and disk space.
It is expected to pay off where storage capacity or storage bandwidth, rather
than host compute, limits the L3 tier: slower disks, remote or replicated L3,
and longer prefixes. That case was not measured here.

## Follow-ups not covered

- Encode and decode TurboQuant archives with a thread pool. The work is
  independent per layer, so this is the first change to make for latency.
- Measure both codecs over a throughput-limited store and on a longer prefix.
- Storing block-quantized (`q8_0` key, `turbo4` value) pages as TurboQuant
  archives. Those pages are already about 39% of the `f16` size and are exact,
  so transcoding them to the TurboQuant archive saves nothing.
