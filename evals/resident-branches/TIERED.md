> 👨🏻‍🚀 Written using an agent and person. Not ready for a human to review.

# Tiered logical branches

The development check compares resident, mirrored and evicted versions of the same private checkpoint. Use the pinned Inkling 2 Mini UD-Q4_K_M file in the [README](README.md), unified Q8_0 KV, full SWA allocation, one 65,536-token lane, 2,048-token batches and microbatches, flash attention, and no speculation. The synthetic prefix is 4,096 token IDs computed as 1 + (17i mod 131), starting at i = 0. There is no text template, sampling or EOS stop. Feed the 32 fixed IDs 3, 6, …, 96 individually and compare each greedy prediction with the uninterrupted run on that device.

Run five exchanges per tier, in L1, L2, L3 order, then load the same disk image on a fresh runtime. The gate requires exact prediction agreement with uninterrupted execution, segment sharing after a 32-token extension, successful pruning after final release and no eviction of a live image. Time the complete switch, including retaining the outgoing branch. Evict L2 before every L3 exchange. The operating system file cache stays warm. Report median and maximum, with no outlier exclusions. Separately measure 20 batches of 1,000 clone/drop pairs per tier and one explicit write-through offload. A clone should require no native call, storage access or payload allocation. Count host segment bytes and disk store usage separately. These paired repetitions measure one synthetic path and cannot estimate production tail latency.

## Running the experiment

Follow the native preparation instructions in the [resident benchmark](README.md).
Use the model SHA-256 verified against the pinned file before opening the lane.

```sh
export SKIPPY_BRANCH_MODEL="$MODEL"
export SKIPPY_BRANCH_SHA256=78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae
just with-lld cargo test --locked -p skippy-serving --lib tiered_branches -- --include-ignored --nocapture --test-threads=1 >lane.log 2>&1
python3 evals/resident-branches/audit_tiered.py lane.log paired
scripts/inferencekit.sh correctness --reference paired/direct.jsonl --candidate paired/candidate.jsonl --json
scripts/inferencekit.sh correctness --reference paired/reference.jsonl --candidate paired/candidate.jsonl --json
```

Current runs require two byte comparisons for the incremental child, one
through RAM and one from disk, in addition to the eleven parent comparisons.
Append `--legacy-full-child` to the Python command only for historical logs
from the full-export control. See [incremental measurements](LINEAGE.md).

The last command reports the uninterrupted comparison, including any failure.
The first five candidate sequences use the resident path. The next ten exercise
RAM and disk. The last one uses an image attached to a new runtime in the same
process. All comparisons are within a device. Predictions use fixed inputs, so a
mismatch does not change later inputs. The 512 positions repeat one sequence.

## Relocation correctness

The earlier controls below reproduced a failure even with the cache bypassed.
The imported KV and recurrent bytes matched, but the keys occupied different
cells. Relative attention reduced the same keys in a different order. Sorting
the ordinary row list alone left CUDA at 495/512 because the relative-bias
path built its own dense mask.

The new path maps a key at position `p` to column `p`, keeps missing positions
masked, and builds the relative bias over the same columns. This preserves
the padded reduction width after relocation. It requires unified, single-sequence
causal flash attention with row support and unambiguous positions. Other
layouts retain the physical mask. This can add a row scan and a gather during
decode. The experiment does not measure the change in sustained throughput.

The optimized `ci-perf` test now fails on any difference against either
uninterrupted execution or the direct-import control. Each backend ran the
4,096-token test once. The historical column is the earlier per-run result
for this workload, not a simultaneous timing control. Hardware and load vary.

| Device | Earlier uninterrupted matches | Current matches | Complete sequences | Direct control | Exact re-exports |
|---|---:|---:|---:|---:|---:|
| GB10 CUDA | 495/512 | 512/512 | 16/16 | 512/512 | 11/11 |
| M5 Pro Metal | 501/512 | 512/512 | 16/16 | 512/512 | 11/11 |

The 512 positions repeat 32 fixed inputs. References are local to each
backend. They can disagree across devices. The switches below include
rollback retention and exclude subsequent decode. Each entry reports the
median and maximum of five observations in milliseconds.

| Device | Resident | Host | Disk |
|---|---:|---:|---:|
| GB10 CUDA | 2.25 / 2.62 | 62.96 / 265.43 | 239.59 / 240.07 |
| M5 Pro Metal, 64 GiB | 0.63 / 0.84 | 10.53 / 11.73 | 163.83 / 165.38 |

### Long exchange

At 49,152 tokens, the parent and its 32-token extension cannot both fit
as independent imports in the lane. The test first requires refusal with a
resident child. It explicitly offloads the child, prepares both pinned
images serially on another thread with L2 disabled, then activates the parent.
Both devices reproduced the descriptor and all 948,602,004 bytes of KV and
recurrent state and matched all 32 uninterrupted predictions.

| Device | Parent save | Prepare both images | Switch with prepared rollback | Greedy matches |
|---|---:|---:|---:|---:|
| GB10 CUDA | 3,601 ms | 3,229 ms | 192 ms | 32/32 |
| M5 Pro Metal, 64 GiB | 1,770 ms | 1,650 ms | 63 ms | 32/32 |

Each phase has one observation. The parent save excludes the separate child
save. The worker reads immediately after writing, so filesystem caches may be
warm. The test joins the worker before switching and makes no claim of overlap.
The Metal test processes reached maximum resident sizes of 17.53 GiB for
the short case and 26.35 GiB for the long case, measured with `/usr/bin/time -l`.
This includes the loaded model and test reference copies. CUDA ran on a shared
host alongside other builds. Neither test measures application peak memory.

### Full-vocabulary control

The native test pins the advanced descendant, resets the live sequence,
imports the 4,096-token prefix, checks physical occupancy and re-exports the
saved bytes. It feeds 32 fixed tokens from a separate sequence and requires
finite scores with maximum absolute error at most 1e-6 across the vocabulary.
The two resident sibling controls use different continuations and the same
limit. In a separate native test on both CUDA and Metal, the maximum absolute logit difference was zero over 32 steps for the relocated 4,096-token prefix and for each of two divergent resident branches. The acceptance limit was 1e-6.

Run these commands with the model variables above and the native test build
from the [resident benchmark](README.md).

```sh
just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib tiered_branches -- --include-ignored --nocapture --test-threads=1
just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib long_branch_exchange -- --include-ignored --nocapture --test-threads=1
bin="$(scripts/build-llama.sh --print-build-dir)/bin"
SKIPPY_TEST_RESIDENT_BRANCHES=1 SKIPPY_TEST_BRANCH_RELOCATION=1 \
  "$bin/skippy-recurrent-retention" "$SKIPPY_BRANCH_MODEL" gpu
SKIPPY_TEST_RESIDENT_BRANCHES=1 "$bin/skippy-recurrent-retention" "$SKIPPY_BRANCH_MODEL" gpu
```

The following sections retain the earlier controls and failures for comparison.

## Controls and limitations

An early export used 24 weight blocks and lost the repeated layer visits.
The model test now checks all 48 KV layers. Without component-aware cuts the
first experiment found zero shared host bytes. With full coverage and relative
64-row cuts, the CUDA probe needed 2,305 segments for the parent and shared
71,303,168 bytes after extension. That first offload took 39.22 seconds in
the test profile. The final layout aligns 512-row cuts to absolute positions,
using 289 parent segments. The two changes were tested together. This is a
single observation per layout with different background load. It cannot
establish a production speedup.

The two earlier 48 GiB Metal runs used different M5 Pro hosts. The 64-row
layout took 30.97 seconds for the first offload and the aligned 512-row
layout took 603 ms. Both stopped at the second L2 prediction sequence
because of the strict uninterrupted gate. The final evaluation uses another
M5 Pro. The CUDA runs shared the host with other local checks at times.

The original uninterrupted gate failed. The additional paired control reads
the initial state directly from the live runtime, repeats the resident switches
and keeps an outgoing lease at the same point on each subsequent import.
It skips L2 and L3. The test asserts exact bytes on every cold restore and
checks every result against its paired control. The audit also emits the
original reference for an independent comparison. No error tolerance or
cross-device equivalence is assumed. This experiment does not establish
end-to-end latency, memory peaks, concurrent serving capacity or behavior
after a process restart.

## Tiered evaluation

A single 4,096-token synthetic prefix and its 32-token extension ran in a 65,536-token lane. Both devices used Inkling 2 Mini UD-Q4_K_M with Q8_0 KV, batch and microbatch 2,048, flash attention and no speculation. The Rust test profile uses unoptimized code. Each tier has five timed switches, plus 20 batches of 1,000 handle clone/drop pairs. L3 tests clear Skippy's L2 before each switch. OS caches can stay warm. One explicit offload per device includes disk commit and the L2 fill. This measures the cost to retain an **already frozen** boundary separately from first capture and activation.

| Device | Backing | Clone + drop, median ns | Switch, median ms | Change vs L1, ms | Switch, max ms |
|---|---|---:|---:|---:|---:|
| GB10 CUDA | L1 resident | 17.8 | 1.56 | +0.00 | 1.64 |
| GB10 CUDA | L2 RAM | 17.8 | 94.69 | +93.13 | 273.47 |
| GB10 CUDA | L3 disk | 17.8 | 828.15 | +826.59 | 951.60 |
| M5 Pro 64 GiB Metal | L1 resident | 8.2 | 0.67 | +0.00 | 1.01 |
| M5 Pro 64 GiB Metal | L2 RAM | 8.2 | 11.26 | +10.59 | 12.73 |
| M5 Pro 64 GiB Metal | L3 disk | 8.2 | 348.13 | +347.46 | 349.65 |

| Device | First offload, ms | Matched control | Uninterrupted | Exact state |
|---|---:|---:|---:|---:|
| GB10 CUDA | 1681 | 512/512 | 495/512 | 11/11 |
| M5 Pro 64 GiB Metal | 601 | 512/512 | 501/512 | 11/11 |

The matched column counts positions against the resident reference or direct-import control. Each cold restore re-exported the original KV, descriptor and recurrent bytes exactly. The matched control repeats the same exchanges using a raw snapshot without either cache. The uninterrupted control keeps the original live placement. **Greedy predictions diverged from uninterrupted execution.** Direct import reproduced the differences. Only 6/16 complete sequences on each device matched uninterrupted execution. All five resident exchanges matched. On a fresh runtime CUDA matched 32/32 predictions and Metal matched 30/32. This earlier build did not reproduce uninterrupted decoding after relocation.

For the two checkpoints, 329,091,368 logical bytes occupied 213,223,720 bytes of host segments. The aligned cuts reused 115,867,648 bytes (35.2%). Disk usage was 213,467,439 bytes on CUDA including manifest and index overhead. Aggregate byte counts exclude live KV, scratch buffers, process memory and the OS file cache.

```mermaid
flowchart LR
    A["One frozen parent"] --> B["L1 retained sequence"]
    A --> C["Write through to pinned L3"]
    C --> D["L2 mirror"]
    D --> E["Evict L2 and restore from L3"]
    A --> F["Direct uncached import control"]
```

```mermaid
xychart-beta
    title "Parent and 32-token extension, GB10 · lower is better"
    x-axis ["Logical sum", "L2 shared", "L3 incl metadata"]
    y-axis "Decimal MB" 0 --> 350
    bar [329.09, 213.22, 213.47]
```

## Verified L2 admission for private branches

The baseline at `7919ba32` built a second wire buffer and repeated the same whole-image and per-segment BLAKE3 passes when filling L2 from L3. The candidate admits the verified immutable slices through the ordinary L2 pool transaction. Each disk read still verifies every range and the whole image. Saving takes the durable pin while the commit pin is live, using the computed identity. The packed file layout, disk keys, cache budgets, native code and L1 and L2 hit paths are unchanged.

### Matched timing results

Use the workload and audit commands above, adding `--profile ci-perf` to the Cargo test command for each build. Run baseline, candidate, candidate, baseline on each device. These direct calls bypass server scheduling. The 65,536-token lane holds a 4,096-token prefix with a 164,267,156-byte parent image. Each row includes ten timed switches per build, five in each run. L3 clears the RAM mirror before every sample and leaves the OS file cache warm. The first save has only two observations per build. Times are milliseconds. Negative changes mean lower latency.

| Device | Operation | Baseline medians by run | Candidate medians by run | Baseline pooled | Candidate pooled | Change | Baseline range | Candidate range |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GB10 CUDA | L1 switch | 1.42, 2.29 | 2.01, 2.33 | 2.02 | 2.18 | +7.8% | 1.37–2.56 | 1.53–3.01 |
| GB10 CUDA | L2 switch | 51.77, 87.70 | 65.28, 102.87 | 56.71 | 93.77 | +65.3% | 49.83–311.98 | 52.94–275.82 |
| GB10 CUDA | L3 switch | 440.99, 609.59 | 243.07, 240.60 | 444.39 | 242.46 | -45.4% | 431.66–944.68 | 239.92–301.06 |
| GB10 CUDA | First save | 1819.62, 2352.53 | 1536.48, 1628.93 | 2086.08 | 1582.71 | -24.1% | 1819.62–2352.53 | 1536.48–1628.93 |
| M5 Pro 48 GiB Metal | L1 switch | 0.65, 0.66 | 0.65, 0.66 | 0.65 | 0.65 | 0.0% | 0.63–0.90 | 0.62–0.90 |
| M5 Pro 48 GiB Metal | L2 switch | 10.36, 10.42 | 10.61, 10.36 | 10.40 | 10.52 | +1.2% | 10.20–11.93 | 10.22–12.26 |
| M5 Pro 48 GiB Metal | L3 switch | 298.63, 298.61 | 175.38, 171.02 | 298.62 | 172.41 | -42.3% | 297.05–301.19 | 169.64–179.77 |
| M5 Pro 48 GiB Metal | First save | 544.74, 552.51 | 356.99, 352.77 | 548.62 | 354.88 | -35.3% | 544.74–552.51 | 352.77–356.99 |

```mermaid
flowchart LR
    A["Same stored branch"] --> B["Baseline · verify L3, rebuild buffer, verify L2"]
    A --> C["Candidate · verify L3 and admit its slices"]
    B --> D["Same native import and prediction checks"]
    C --> D
```

```mermaid
xychart-beta
    title "Median L3 switch · lower is better"
    x-axis ["CUDA base", "CUDA candidate", "Metal base", "Metal candidate"]
    y-axis "ms" 0 --> 500
    bar [444.39, 242.46, 298.62, 172.41]
```

### Where the time went

A separate optimized GB10 trace of the baseline measured five L3 switches. The median L3 read including integrity checks took 200.32 ms. Preparing a second contiguous buffer and layout took 37.86 ms. Verifying its whole digest took 80.38 ms and verifying its segment digests took 80.81 ms. The median combined avoidable time was 198.95 ms, compared with a pre-change estimate of 180 ms. Reset and native import took 5.52 ms at the median. The five RAM hits took 37.57 ms at the median to reconstruct and validate the components.

One separately instrumented candidate first save on CUDA measured sizing and reservation 0.82 ms, attention export 1287.91 ms, recurrent copy 10.77 ms, persistence and L2 fill 729.71 ms, sequence release 0.22 ms. The original GB10 estimates were 180 ms saved per L3 switch and 260 ms per first save. The measured pooled differences were 202 ms and 503 ms respectively. Baseline first saves alone varied by 533 ms. The small sample and host load limit attribution.

Both devices had disjoint baseline and candidate L3 timing ranges. RAM switches on CUDA had a higher median in both candidate runs and overlapping ranges. The RAM-hit path did not change, but placement, allocation history and other activity on this shared host could affect it. The measurements do not isolate those factors. Metal showed little change for either resident or RAM switches.

### Integrity and limits

GB10 CUDA matched 1,024/1,024 predictions between builds and 1,024/1,024 against the paired direct control. Against uninterrupted execution the candidate matched 990/1,024 positions and 12/32 full sequences. The baseline matched 990/1,024 positions.

M5 Pro 48 GiB Metal matched 1,024/1,024 predictions between builds and 1,024/1,024 against the paired direct control. Against uninterrupted execution the candidate matched 1,002/1,024 positions and 12/32 full sequences. The baseline matched 1,002/1,024 positions.

Every cold restore and fresh attach re-exported the original descriptor, KV and recurrent bytes exactly. Host storage for the pair remained 213,223,720 bytes, with 115,867,648 bytes shared. The uninterrupted comparison failed on both builds in this experiment. The GB10 shared the host with other GPU work and builds. The CUDA measurement order also had separate diagnostics between the first baseline and first candidate. No samples were excluded. The two runs per build reuse the same synthetic sequence and cannot establish tail latency, independence of samples, speculative decoding behavior or 64K-prefix performance.

## CUDA branch export destinations

A GB10 Linux trace spent 1,223.16 ms inside 96 pageable device-to-host copy calls during a 1,223.38 ms attention export. The device intervals overlap the host calls. A separate transfer replay suggested that allocating zero-filled pages lazily accounted for much of the delay. The test below includes allocation and preparation inside the timer for fresh destinations.

Use the same model and settings as above. Run on a Linux CUDA host with the model path set as above.

```sh
just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib cuda_branch_destinations -- --include-ignored --nocapture --test-threads=1
```

Export one immutable 4,096-token branch repeatedly. Rotate the three destinations after each measured round. Round zero warms each path once. Read the six remaining `DESTINATION_NS` rows per path in nanoseconds. Time allocation where needed, page preparation and native KV export. Check the descriptor and all 160,432,128 bytes outside the timer. Overwrite the reused buffer with a sentinel between trials to catch stale output. The reused path starts with a prepared buffer and excludes the one-time allocation. The experiment excludes recurrent state, publication and L2 admission.

| GB10 CUDA destination | Samples | Median ms | Range ms | Change vs fresh |
|---|---:|---:|---:|---:|
| Fresh zeroed vector | 6 | 1124.20 | 1077.44–1189.60 | — |
| Fresh, touch every 4 KiB | 6 | 39.68 | 39.00–41.82 | −96.5% |
| Reuse prepared vector | 6 | 3.95 | 3.89–5.48 | −99.6% |

```mermaid
flowchart LR
    F["Frozen KV page"] --> A["Fresh"]
    F --> B["Fresh with page touches"]
    F --> C["Reuse after first export"]
    A --> V["Check descriptor and every KV byte"]
    B --> V
    C --> V
```

```mermaid
xychart-beta
    title "GB10 median attention export · lower is better"
    x-axis ["Fresh", "Prepared", "Reused"]
    y-axis "ms" 0 --> 1200
    bar [1124.20, 39.68, 3.95]
```

All 21 exports including warmups matched. The estimate was about one second saved by page preparation and up to another 16 ms from reuse. The observed differences were 1,084.52 ms and 35.73 ms.

### Full saves and memory

Only Linux CUDA tiered lanes prepare these pages. The runtime takes an owned vector, and the lane can recover it only after synchronous publication and only with exclusive ownership. The buffer can round up to the next 2 MiB boundary with at most 1/64 extra space. Admission charges the rounded size. The lane retains at most one allocation within the spare L2 budget and drops it on a trim or a stored restore. Other placements keep their ordinary allocation path. This uses pageable memory throughout.

The end-to-end check uses `tiered_branches` with the same optimized profile. Read `OFFLOAD_NS` for the parent and `CHILD_SAVE_NS` for its 32-token extension. These timers include host admission, native export, recurrent state, disk publication, RAM mirroring and sequence release. The prepared-only control allocated exactly the requested bytes and touched each 4 KiB stride for both exports. To reproduce that control, use `export::destination(bytes, true)` for each offload without recycling the destination or asserting reuse. The historical full-export path checked that the extension kept the original pointer and stayed within the 512 MiB budget. The incremental path can shrink the allocation and checks its capacity against the same budget.

The four full runs used prepared, reuse, reuse, prepared order. Each cell lists both observations in chronological order within that arm. Saves are individual times. Switches are per-run medians of five samples. Changes compare the medians of the two displayed observations per arm.

| GB10 CUDA | Prepared only, ms | Reuse enabled, ms | Median change |
|---|---:|---:|---:|
| First full save | 566.16, 687.96 | 495.04, 1068.34 | +24.7% |
| Extension save | 447.57, 545.79 | 401.03, 535.69 | -5.7% |
| L1 switch | 1.42, 2.17 | 1.39, 2.04 | -4.2% |
| L2 switch | 55.74, 342.55 | 62.94, 271.25 | -16.1% |
| L3 switch | 418.07, 295.65 | 454.88, 419.79 | +22.5% |

```mermaid
xychart-beta
    title "GB10 full saves · prepared and reuse enabled"
    x-axis ["First prepared", "First reuse", "Child prepared", "Child reuse"]
    y-axis "ms" 0 --> 1100
    bar [627.06, 781.69, 496.68, 468.36]
```

The first save in both arms needs a fresh allocation. Only the child can reuse it. The first-save variation, concurrent GPU workloads and builds make the small sample unsuitable for attributing a full-save difference to reuse. No runs were removed. The retained allocation occupied 161,480,704 bytes alongside 213,223,720 bytes of L2 segments, for a combined 374,704,424 bytes of the 536,870,912-byte budget. That combined figure exceeds the two images’ logical size of 329,091,368 bytes by 45,613,056 bytes until the spare is dropped. It excludes live KV, other working memory and the OS file cache.

Across the four runs all 44 exact re-exports and 2,048 paired predictions matched. Each run agreed with uninterrupted execution at 495/512 positions and 6/16 full sequences. These are repeated fixed inputs. No result here establishes equivalence to uninterrupted execution or a user-visible response time.

## ROCm cross-check

At `95633601`, a Radeon 8060S (gfx1151) ran the same optimized target-only
tests. Build with `LLAMA_STAGE_BACKEND=rocm`, `LLAMA_STAGE_AMDGPU_TARGETS=gfx1151`
and `SKIPPY_LLAMA_BACKEND=rocm`. Both native runs reported ROCm0. Maximum
absolute vocabulary logit error was zero across 32 steps each for a relocated
page and both sibling orders. All 512 predictions agreed with both controls
and all 11 re-exports matched byte for byte.

| 4,096 tokens, five switches per tier | Median ms | Maximum ms |
|---|---:|---:|
| Resident | 3.38 | 3.47 |
| RAM | 34.30 | 36.96 |
| Disk, mirror trimmed | 130.21 | 141.08 |

At 49,152 tokens, admission refused the pinned exchange. After offload, all
948,602,004 restored bytes and all 32 predictions matched. Saving took
1,024.71 ms, preparing the pair took 555.26 ms and committing took 44.59 ms.
Each phase has one sample with the RAM mirror disabled. The filesystem cache
may be warm. The [DFlash2 experiment](SCHEDULED.md) tests a different path.
