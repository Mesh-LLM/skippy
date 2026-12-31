> 👨🏻‍🚀 Written using an agent and person. Not ready for a human to review.

# Tiered logical branches

The development check compares resident, mirrored and evicted versions of the same private checkpoint. Use the pinned Inkling 2 Mini UD-Q4_K_M file in the [README](README.md), unified Q8_0 KV, full SWA allocation, one 65,536-token lane, 2,048-token batches and microbatches, flash attention, and no speculation. The synthetic prefix is 4,096 token IDs computed as 1 + (17i mod 131), starting at i = 0. There is no text template, sampling or EOS stop. Feed the 32 fixed IDs 3, 6, …, 96 individually and compare each greedy prediction with the uninterrupted run on that device.

Run five exchanges per tier, in L1, L2, L3 order, then load the same disk image on a fresh runtime. The initial gate requires exact prediction agreement with uninterrupted execution, segment sharing after a 32-token extension, successful pruning after final release and no eviction of a live image. Time the complete switch, including retaining the outgoing branch. Evict L2 before every L3 exchange. The operating system file cache stays warm. Report median and maximum, with no outlier exclusions. Separately measure 20 batches of 1,000 clone/drop pairs per tier and one explicit write-through offload. A clone should require no native call, storage access or payload allocation. Count host segment bytes and disk store usage separately. These paired repetitions measure one synthetic path and cannot estimate production tail latency.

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

The last command reports the uninterrupted comparison, including any failure.
The first five candidate sequences use the resident path. The next ten exercise
RAM and disk. The last one uses an image attached to a new runtime in the same
process. All comparisons are within a device. Predictions use fixed inputs, so a
mismatch does not change later inputs. The 512 positions repeat one sequence.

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

The matched column counts positions against the resident reference or direct-import control. Each cold restore re-exported the original KV, descriptor and recurrent bytes exactly. The matched control repeats the same exchanges using a raw snapshot without either cache. The uninterrupted control keeps the original live placement. **Greedy predictions diverged from uninterrupted execution.** Direct import reproduced the differences. Only 6/16 complete sequences on each device matched uninterrupted execution. All five resident exchanges matched. On a fresh runtime CUDA matched 32/32 predictions and Metal matched 30/32. Identical decoding after relocation remains unproven.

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
