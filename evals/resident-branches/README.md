> 👨🏻‍🚀 Written using an agent and person. Not ready for a human to review.

# Single-lane resident branches

This experiment exercises the [embedded Rust API](../../crates/skippy-serving/src/kv_integration/resident_branches.rs)
and the native operations it wraps. See the [design](../../docs/design/RESIDENT_BRANCHES.md)
for the larger scheduling proposal and the [incremental checkpoint replay](LINEAGE.md)
for multi-generation and multi-branch coverage.

## Using the API

Open a dedicated local causal stage with one lane, unified KV, full sliding
window allocation, resident caching enabled and no projector or native MTP.
The ignored Rust test gives a complete example for Inkling 2 Mini. Use at
least three cache entries and enough checkpoint bytes for all three if you
want to exchange two parked paths and a live path.

```rust
use skippy_serving::kv_integration::resident_branches::ResidentLane;

let mut lane = ResidentLane::open(&config)?;
lane.append(&shared_input)?;
let mut foreground = lane.fork()?;
lane.append(&summary_input)?;
lane.switch(&mut foreground)?; // now holds the paused summary
let next = lane.append(&question)?;
lane.release(foreground)?; // cancel the summary
```

A fork retains the evaluated target and leaves the child live. Calling
`fork` twice without writing reuses the boundary. The token returned by
`append` is a prediction. Feed it exactly once if continuing greedily.
A switch exchanges the handle with the outgoing path. Each resident handle
pins its rows until explicit offload or release of its last clone. Dropped handles are collected
on the next operation. Local handles expire with the lane. A failed forward or
failed rollback requires a new lane and replay from the caller's inputs.
The [tiered API and results](TIERED.md) cover RAM and disk backing, including
attachment on another runtime in the same process. The [worker tests](SCHEDULED.md)
cover an exclusive iteration worker, greedy DFlash2 and fixed-rate arrivals.
The caller owns transcript merging. Restart and shared server scheduling
remain outside this API.

The attention cache already supports sharing through sequence ownership.
The native patch identifies rotation matrices initialized by the KV allocator.
Their read declarations no longer force a full image. Writes and unknown
derived state retain their existing restrictions. This classification also
affects ordinary prefix-cache selection in builds containing the patch.
Recurrent state can share a cell or use a pooled host copy. The byte query
charges a logical checkpoint plus token IDs even for shared cells. It does
not measure physical allocation or transfer.

## Reproduce

Set `SKIPPY_BRANCH_MODEL` to the local path of
`Inkling-2-Mini-UD-Q4_K_M.gguf` from `unsloth/Inkling-2-Mini-GGUF` at
revision `8078d149286eec7193795413b9e0643da6d11fa1`. The measured file has
SHA-256 `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae`.

The native harness uses one 65,536-token lane,
2,048-token batches and microbatches, Q8_0 keys and values, flash attention
and synthetic token IDs. Run from the repository root.

```sh
set -eu
export LLAMA_STAGE_BACKEND=cuda SKIPPY_LLAMA_BACKEND=cuda LLAMA_STAGE_BUILD_TESTS=ON
just llama-prepare
just with-lld scripts/build-llama.sh --build-only
bin="$(scripts/build-llama.sh --print-build-dir)/bin"
"$bin/test-skippy-kv-page-export"
SKIPPY_TEST_RESIDENT_BRANCHES=1 SKIPPY_TEST_BRANCH_TIMING=1 \
  "$bin/skippy-recurrent-retention" "$SKIPPY_BRANCH_MODEL" gpu >native.log 2>&1
python3 evals/resident-branches/audit.py native.log

SKIPPY_BRANCH_TIMING=1 just with-lld cargo test --locked -p skippy-serving \
  --lib resident_branches -- --include-ignored --nocapture >lane.log 2>&1
python3 evals/resident-branches/audit_lane.py lane.log
grep '^REFERENCE ' lane.log | cut -d' ' -f2- >reference.jsonl
grep '^RESUMED ' lane.log | cut -d' ' -f2- >resumed.jsonl
scripts/inferencekit.sh correctness --reference reference.jsonl --candidate resumed.jsonl --json
```

For Metal, set both `LLAMA_STAGE_BACKEND` and `SKIPPY_LLAMA_BACKEND` to
`metal` before building and use the same commands. For CPU isolation, build
with the CPU backend, omit `gpu` and unset `SKIPPY_TEST_BRANCH_TIMING`.
The CPU isolation check prints `BRANCH_ISOLATION PASS`. The native audit
requires the additional timing samples from the GPU run.

## What the timers include

Each depth has two warm-ups and 100 fresh saves. The native trial saves,
processes one divergent token, restores the original sequence, then drops
the snapshot. Every twentieth trial also sizes, allocates and fills a full
state image. Export medians have only five observations. The Rust test times
`fork()` through handle creation, including admission and token tracking,
then releases it before the next measurement. It uses a separate history.
The p95 is the 95th sorted observation. Neither timer includes the subsequent
write or the end-to-end cost of switching two dirty paths.

## Fresh Rust forks

Both backends met the target of less than 10 ms p95 at each depth in this
screen. This table includes the Rust owner and admission work. The Metal
Rust run used a different M5 Pro from the native comparison. Do not subtract
these measurements to estimate wrapper overhead.

| Backend | Tokens | Median ms | p95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: |
| M5 Pro 48 GiB | 8,192 | 0.42 | 0.44 | 0.48 |
| M5 Pro 48 GiB | 32,768 | 1.72 | 1.76 | 1.76 |
| M5 Pro 48 GiB | 46,779 | 2.46 | 2.50 | 2.50 |
| M5 Pro 48 GiB | 64,512 | 3.48 | 3.54 | 3.57 |
| GB10 CUDA | 8,192 | 1.08 | 1.11 | 1.15 |
| GB10 CUDA | 32,768 | 3.63 | 3.67 | 3.70 |
| GB10 CUDA | 46,779 | 5.36 | 5.40 | 5.45 |
| GB10 CUDA | 64,512 | 7.69 | 7.76 | 7.87 |

Each backend matched its own uninterrupted run on all 32 predictions.
The two reference runs differed on prediction 13. Cross-device equivalence
is a separate question. An earlier development build measured 9.29 ms p95
at 64,512 tokens on the GB10. The table uses the final source, including the
invalid-token and failed-switch tests. Treat the variation as run-to-run
noise until isolated with a paired comparison.

## Native measurements

The 64 GiB M5 Pro and GB10 each ran the same native test once. All times
below are milliseconds. A paired full export includes a size query and a
newly allocated output buffer. Timings are warm observations from one machine
per backend. They do not estimate the tail under memory pressure.

| Backend | Tokens | Export median | Save median | Save p95 | Restore p95 | First write p95 | Drop p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Metal | 8,192 | 5.69 | 0.36 | 0.41 | 0.83 | 20.69 | 0.30 |
| Metal | 32,768 | 16.66 | 1.52 | 1.55 | 2.95 | 24.17 | 1.30 |
| Metal | 46,779 | 22.41 | 2.16 | 2.23 | 4.09 | 25.89 | 1.85 |
| Metal | 64,512 | 30.32 | 2.98 | 3.06 | 6.12 | 30.86 | 2.70 |
| CUDA | 8,192 | 53.42 | 0.87 | 0.89 | 1.07 | 26.25 | 0.35 |
| CUDA | 32,768 | 136.58 | 3.51 | 3.65 | 5.33 | 43.19 | 2.08 |
| CUDA | 46,779 | 205.28 | 4.98 | 5.24 | 7.31 | 53.10 | 2.85 |
| CUDA | 64,512 | 228.34 | 6.94 | 7.21 | 9.85 | 61.70 | 3.89 |

At 46,779 tokens the full image was 907,867,664 bytes. Native resident
accounting charged 4,022,144 bytes, including 3,835,028 for recurrent state
and 187,116 for token IDs. The Rust handle also retains a token slice.
Physical memory still grows as divergent branches consume free rows.
A full context can leave no room for a divergent write. Peak process memory
and recurrent cell versus host-buffer frequency were not measured.

## Correctness and placement

The native test forks an eight-token prefix into two different ten-token
prefixes. On CPU, CUDA and Metal, exported KV and recurrent snapshots
matched byte for byte on restore. Each 32-step continuation had zero maximum
absolute logit error across the vocabulary against its original continuation
at the same placement. The timing sweeps check restored token history at
each depth. The full-vocabulary comparisons use the short divergent paths.

An initial CUDA comparison failed the 1e-6 threshold with maximum absolute
error 1.2248596 when the second branch remained parked for only one of
the two continuations. A further attempt to recompute the suffix with the
sibling already present also changed the layout and differed by 1.31771946.
In a separate diagnostic, recording both attention tiers showed that the
second tier placed the next 32 tokens in rows 12–43 instead of 10–41.
A clean model evaluated the original prefix in the same batches and reserved
empty rows 10 and 11 in that tier with `receipt_pin`. Its row indices matched
the sibling case and the maximum absolute error was zero. This tests one
specific placement effect. Bitwise equivalence across arbitrary placements
is outside the [cache contract](../../docs/PROMPT_CACHE.md).

The Rust test checks branch divergence, reference reuse, capacity refusal,
invalid tokens, a handle with a copied native ID, a missing destination,
rollback, continued use and physical occupancy after release. It separately
compares 32 predictions across a restore. Other local tests overlapped parts
of the CUDA runs. The synthetic results leave sustained traffic, recovery of
speculative decoding, long-context response quality and user-visible latency
unqualified.
