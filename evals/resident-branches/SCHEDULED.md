> 👨🏻‍🚀 Written using an agent and person. Not ready for a human to review.

# Branches on the iteration worker

This is a single-owner embedded test. The scheduler owns the runtime and the
caller decides when to switch. A branch retains a committed target boundary.
A new pin and every load re-anchor the draft. The caller must keep the pending
prediction with each handle. See the [contract](../../docs/design/RESIDENT_BRANCHES.md).

## Reproduce

Use the [native setup](README.md) and [target identity](TIERED.md). The draft
is `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` from
`maternion/Inkling-2-Mini-DFlash2-GGUF`, revision
`376876d5c1a89df5d7987fa0c2bcbf125e920f3d`. Its SHA-256 is
`fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168`.
Compile in `ci-perf`, with a native runtime configured for the device under
test. Run one hardware test at a time.

```sh
export SKIPPY_BRANCH_DRAFT="$DRAFT"
just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib scheduled_branch_ -- --include-ignored --nocapture --test-threads=1 >worker.log 2>&1
python3 evals/resident-branches/audit_scheduled.py audit worker.log
scripts/inferencekit.sh correctness --reference audit/reference.jsonl --candidate audit/candidate.jsonl --json
just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib warm_draft_nested_exchange -- --include-ignored --nocapture --test-threads=1
```

## Continuation and load

Both tests use Inkling 2 Mini, unified Q8_0 KV, full SWA, one 65,536-token
lane and 2,048-token batches and microbatches. The continuation case freezes
a synthetic 4,096-token prefix, then decodes 32 greedy tokens on the live
child. It repeats from resident, RAM and disk and compares every committed
token plus the pending prediction. The 512 MiB mirror is trimmed before disk.
The test counts actual proposed tokens. Each block consumes one anchor,
so the number of accepted proposals equals 32 minus the number of blocks.

The stream case runs control first, then interleaved, with a fresh warmed
lane for each. Each arm submits 64 numbered color prompts at fixed 150 ms
intervals. After each fourth prompt the interleaved arm switches, appends 64
background tokens, then switches back. The final chunk counts toward total
time. Both arms feed each prediction into the next request. This measures
one detokenized token per prompt, including queueing, tokenization, worker
calls and rendering. The stream uses target prefill with the draft attached.
Only the separate continuation test requests speculative blocks. P95 is
nearest-rank. Sampled cell counts follow each foreground answer and exclude
the last background chunk. These are synthetic screens with a fixed run
order, one pair per backend and no estimate of run-to-run variance.

## Additional CUDA controls

The cold synthetic case accepted only 1 of 182 proposals per continuation
on GB10. A separate warm case uses repeated English text, two nested pins,
a return to the original prefix and a common 12-line suffix after restore.
It compares against a fresh uninterrupted run with no fork. Both consumed
32 identical inputs, returned the same pending prediction and accepted all
28 draft tokens across four verification blocks. This deliberately easy
case exercises retirement of full blocks. Neither acceptance rate estimates
natural-language workloads.

An attention-only control uses Qwen2.5-0.5B-Instruct Q4_K_M, SHA-256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
Run the test with `SKIPPY_BRANCH_MODEL` and `SKIPPY_BRANCH_SHA256` set
to that file and hash. The scheduled lane uses no draft, 16,384 cells and
a 256 MiB mirror.

```sh
just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib dense_worker_exchange -- --include-ignored --nocapture --test-threads=1
```

All three tiers matched all 32 fixed-input predictions each. The initial
8,192-cell configuration correctly refused the RAM exchange. Retaining 4,128
outgoing cells for rollback and importing 4,096 required 8,224 cells.

A separate Linux repeat sampled process VmRSS about every 50 ms between the
first and last stream events. Observed peaks were 2,196,004 KiB (187 samples,
control) and 2,702,184 KiB (190 samples, interleaved). These exclude startup
and do not measure total GPU memory. The second arm can retain allocator
pages from the first. The difference cannot be attributed to branches alone.

## Verification policy and failures

The first CUDA check diverged when a newly pinned live child kept draft
features that the restored child did not have. Both children now re-anchor
the draft at a new pin. The paired comparison begins after that pin.
A cold child need not reproduce an uninterrupted warm draft on arbitrary
inputs.

Batched verification on the Radeon 8060S matched the resident continuation
but diverged at the 18th committed token following RAM restore. That failed
run stopped before the disk check. Its independent stream test finished
with p95 of 1,626.6 ms alone and 6,985.6 ms interleaved, with 64 and 20
requests under two seconds respectively. The exact cause of the token
difference is unresolved. The branch path now uses one target row per
verification step on ROCm. It still evaluates real proposals. A rejected
token never enters the target cache and no batched acceleration is claimed.
The stream uses the same target prefill in both builds, so changes in stream
latency cannot be attributed to the verification policy.

The CUDA and ROCm results below use the revised implementation. The Metal
pair ran on a 64 GiB M5 Pro before the ROCm fallback was added and used the
same batched verification path. The tests compare within-device results,
with one observation per tier. Host and disk switch times include staging.

| Device | Resident ms | RAM ms | Disk ms | Accepted / proposed per continuation |
|---|---:|---:|---:|---:|
| CUDA GB10 | 1.80 | 52.54 | 230.59 | 1/182 |
| Metal M5 Pro | 0.84 | 11.58 | 164.03 | 5/162 |
| ROCm 8060S | 3.62 | 28.96 | 129.26 | 4/161 |

| Device | Background work | p50 ms | p95 ms | Δ p95 ms | Max ms | Under 2 s | Max sampled cells | Total s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA GB10 | None | 95.7 | 111.1 | — | 118.8 | 64/64 | 5,055 | 9.55 |
| CUDA GB10 | 16 × 64 tokens | 115.4 | 209.7 | +98.6 | 227.3 | 64/64 | 6,015 | 9.70 |
| Metal M5 Pro | None | 135.1 | 227.4 | — | 242.3 | 64/64 | 5,055 | 9.59 |
| Metal M5 Pro | 16 × 64 tokens | 229.6 | 381.5 | +154.1 | 440.1 | 64/64 | 6,015 | 9.97 |
| ROCm 8060S | None | 872.9 | 1,636.8 | — | 1,711.1 | 64/64 | 5,055 | 11.16 |
| ROCm 8060S | 16 × 64 tokens | 3,503.7 | 7,026.9 | +5,390.1 | 7,139.5 | 20/64 | 6,015 | 16.90 |

The ROCm warm test also matched the no-fork run and accepted 28/28 drafts.
Every stream pair returned identical foreground predictions. Both arms
ended with 5,055 occupied cells on each device. Hardware tests overlapped
some local build and test activity. The 150 ms interval is shorter than
the average foreground service time on the 8060S even without background
work. The fixed schedule allows queueing delay to accumulate. It missed the
two-second target for 44 of 64 interleaved requests on both ROCm runs.
The slowest reply on the revised ROCm build took 7,139 ms. Of that time,
6,955 ms elapsed before tokenization began. Increasing the interval or
reducing background work would change the load, so neither was done here.

## Foreground priority replay

Run `branch_priority_pair` with the same model, draft and native configuration
as above. The eager arm always offers an idle slot after every fourth
prompt. The priority arm checks for already arrived work before each
background chunk, even while draining a backlog. Neither arm peeks at a
future arrival. An overdue request stays on the original timeline. All
16 background predictions are scored and the clock runs through release.
The two arms must return identical foreground histories, committed background
inputs, predictions on both branches and final occupied cell counts.

```sh
just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib branch_priority_pair -- --include-ignored --nocapture --test-threads=1 >ab.log 2>&1
SKIPPY_PRIORITY_FIRST=1 just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib branch_priority_pair -- --include-ignored --nocapture --test-threads=1 >ba.log 2>&1
python3 evals/resident-branches/audit_priority.py paired ab.log ba.log
scripts/inferencekit.sh correctness --reference paired/eager.jsonl --candidate paired/priority.jsonl --json
```

The original ROCm trace showed 174 ms foreground service at 150 ms intervals.
The incremental cost per background quantum was about 359 ms. Giving the
foreground priority was predicted to move p95 from 7.03 s toward the 1.64 s
foreground-only result with about 17 s total. This estimates a change in who
waits. The total amount of model work stays the same.

**On two Radeon 8060S devices, foreground priority reduced median run p95 from 7.05 s to 1.67 s.** All 320 foreground replies arrived within two seconds, up from 99 under eager scheduling. All 5,120 background tokens still committed. The deadline applies to the foreground only. Across the five priority runs, the first background chunk finished 11.45–11.54 s after the stream began.

Each arm keeps the same 64 arrivals at 150 ms intervals and 16 background chunks of 64 tokens. A is eager, B checks the foreground queue before each chunk. The paired runs alternate AB and BA across two Radeon devices. Columns report medians of per-run statistics, ranges for p95, the worst single reply and counts summed across runs. All work includes the last background chunk and release. Each pair matched all foreground and background predictions and finished with 5,055 occupied cells per arm. The repeated synthetic prompts are not independent quality samples.

| Device | Policy | Replies | p50 ms | p95 ms (range) | Δ p95 | Worst ms | Under 2 s | All work s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ROCm 8060S | Eager | 5 × 64 | 3,529 | 7,054 (6,972–7,085) | — | 7,201 | 99/320 | 16.92 |
| ROCm 8060S | Priority | 5 × 64 | 893 | 1,670 (1,635–1,713) | -76.3% | 1,790 | 320/320 | 16.10 |
| Metal M5 Pro | Eager | 1 × 64 | 208 | 341 | — | 408 | 64/64 | 9.80 |
| Metal M5 Pro | Priority | 1 × 64 | 172 | 292 | -14.3% | 296 | 64/64 | 9.85 |
| CUDA GB10 | Eager | 1 × 64 | 208 | 907 | — | 940 | 64/64 | 10.27 |
| CUDA GB10 | Priority | 1 × 64 | 115 | 212 | -76.7% | 232 | 64/64 | 9.71 |

The 8060S took 175 ms per foreground request on average in the median priority run. The queue stayed busy, so background work waited until all 64 replies finished. An unbounded stream at this rate exceeds the capacity of one lane. The owner must provide backpressure or reserve time for the background if it needs guaranteed progress.

The CUDA and Metal pairs are single-run checks. On CUDA both arms dispatched on the same turns, so their timing difference does not establish a benefit. A reverse-order CUDA repeat after syncing the branch and adding the lease guard measured p95 of 219 ms eager and 210 ms priority. Some local build and test work overlapped the CUDA measurements.

The paired builds applied the scheduling changes to `2c0eb8c5`. The later guard rejects exchanges with insufficient slots for retained aliases before switching. The measured path holds no aliases. The reverse-order CUDA repeat included this guard.

### Individual Radeon pairs

| Device | Policy | Replies | p50 ms | p95 ms (range) | Δ p95 | Worst ms | Under 2 s | All work s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8060S 1 · 1 AB | Eager | 1 × 64 | 3,476 | 6,972 | — | 7,085 | 20/64 | 16.85 |
| 8060S 1 · 1 AB | Priority | 1 × 64 | 874 | 1,635 | -76.5% | 1,709 | 64/64 | 16.05 |
| 8060S 1 · 2 BA | Eager | 1 × 64 | 3,527 | 7,054 | — | 7,163 | 20/64 | 16.92 |
| 8060S 1 · 2 BA | Priority | 1 × 64 | 884 | 1,653 | -76.6% | 1,729 | 64/64 | 16.10 |
| 8060S 1 · 3 AB | Eager | 1 × 64 | 3,530 | 7,051 | — | 7,162 | 20/64 | 16.92 |
| 8060S 1 · 3 AB | Priority | 1 × 64 | 895 | 1,681 | -76.2% | 1,757 | 64/64 | 16.09 |
| 8060S 2 · 1 BA | Eager | 1 × 64 | 3,529 | 7,061 | — | 7,176 | 20/64 | 16.94 |
| 8060S 2 · 1 BA | Priority | 1 × 64 | 893 | 1,670 | -76.3% | 1,747 | 64/64 | 16.12 |
| 8060S 2 · 2 AB | Eager | 1 × 64 | 3,548 | 7,085 | — | 7,201 | 19/64 | 16.96 |
| 8060S 2 · 2 AB | Priority | 1 × 64 | 903 | 1,713 | -75.8% | 1,790 | 64/64 | 16.16 |
