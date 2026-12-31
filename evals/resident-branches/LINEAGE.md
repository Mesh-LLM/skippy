> 👨🏻‍🚀 Written using an agent and person. Not ready for a human to review.

# Incremental branch checkpoints

How much attention data must leave the device when a continuation extends a
stored prefix? Each paired run creates the same parent, then alternates two
arms for each child. The control forgets ancestry immediately before the fork.
The candidate retains it. Both paths save a private immutable image and
continue with the same draft settings.

## Reproduction

Use the [scheduled setup](SCHEDULED.md) with the same target and draft files.
The device tests require their fixtures. Run them one at a time.

```sh
for test in branch_lineage_fanout branch_lineage_long branch_lineage_rollover tiered_branches; do
    just with-lld cargo test --profile ci-perf --locked -p skippy-serving --lib "$test" \
        -- --include-ignored --test-threads=1 --nocapture > "$test.log" 2>&1 || exit 1
done
python3 evals/resident-branches/audit_lineage.py short branch_lineage_fanout.log branch_lineage_rollover.log
python3 evals/resident-branches/audit_lineage.py long branch_lineage_long.log
for arm in short long; do
    scripts/inferencekit.sh correctness --reference "$arm/reference.jsonl" --candidate "$arm/candidate.jsonl" --json
done
```

Inkling 2 Mini UD-Q4_K_M and DFlash2 Q8_0 use one 65,536-token lane,
unified Q8_0 KV, full sliding-window allocation, batch and microbatch 2,048,
a 3 GiB RAM cache and an 8 GiB managed disk store. ROCm uses sequential
target verification. CUDA and Metal use batched verification. All comparisons
are within a backend. These synthetic inputs exercise state ownership and
generation correctness. They do not measure chat quality or server throughput.

The parent tokens are `1 + (17 * i) % 131` for zero-based index `i`.
Each child appends 32 copies of the token `17 + child_index`. There are
eight children at 4,109 tokens and two at 49,152. The short case ends 13
rows beyond a complete base window. The long case ends on a window boundary.
The control goes first on even indices and second on odd indices.

A child must match the control's next 16 committed inputs and pending
prediction. After the parent and lane are released and the store is pruned,
a new worker must reproduce them in reverse child order from disk. Each fork
must leave physical occupancy unchanged. Each return to the parent must
restore its cell count. The final prune must leave no manifests. The audit
counts each comparison separately. Repeated sequences are correlated.

The separate rollover test disables L2, appends three tokens ten times,
checks the exact native descriptor, KV and recurrent bytes after every save,
and prunes between saves. The ninth extension starts a new chain. It resumes
the final checkpoint in an ordinary runtime session and checks 32 predictions
against the live branch. A second import into that active session must fail.
The tiered test also compares a 4,128-token child with a full native capture
in both RAM and disk.

## Measurements

Wall time covers synchronous offload from the pinned branch through publication
and native release. It excludes the fork, prefill, generation, restore and
separate rollback captures. RAM figures count distinct cached segment bytes
and omit device state, scratch space, metadata and file cache. The full and
incremental arms share the store. Publication cost can rise as records
accumulate, so these are paired observations in one process per device and
size. Ranges are observed minima and maxima.

Use `ab41d5df` for the new accounting. To reproduce the earlier accounting
with the same fixtures, restore only `crates/skippy-cache/src/l2` from
`c1159742` in a clean checkout. The direct ROCm and CUDA measurements used
a build before the offline test additions and a simplification of the
disabled cache mode. These experiments use an enabled cache.
The temporary-buffer measurements are exploratory results from an earlier
build. The temporary allocation is no longer in the code.

Each arm appends the same 32 tokens to the same parent. The full control drops the ancestry link before the fork. CoW retains it. The first five rows use direct capture and the new L2 accounting. The direct rows retain the previous accounting. The temporary rows also use an intermediate sliding attention buffer. MB are decimal. Each row compares medians within a single run. All continuations matched. The last column counts exact token comparisons including disk replay and, for the short direct and final runs, 32 predictions after chain rollover.

| Backend · version | Parent tokens | Pairs | Export MB, full → CoW | Median ms, full → CoW | CoW faster | Matching predictions |
|---|---:|---:|---:|---:|---:|---:|
| ROCm · Radeon 8060S · final | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 116.6 → 81.6 (-30.0%) | 8/8 | 304 |
| ROCm · Radeon 8060S · final | 49,152 | 2 | 949.16 → 93.52 (-90.1%) | 575.7 → 152.6 (-73.5%) | 2/2 | 68 |
| CUDA · GB10 · final | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 328.1 → 201.5 (-38.6%) | 8/8 | 304 |
| CUDA · GB10 · final | 49,152 | 2 | 949.16 → 93.52 (-90.1%) | 1,647.2 → 245.3 (-85.1%) | 2/2 | 68 |
| Metal · M5 Pro · final | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 222.6 → 137.0 (-38.4%) | 8/8 | 304 |
| ROCm · Radeon 8060S · direct | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 697.8 → 588.6 (-15.7%) | 7/8 | 304 |
| ROCm · Radeon 8060S · direct | 49,152 | 2 | 949.16 → 93.52 (-90.1%) | 14,566.8 → 10,407.3 (-28.6%) | 2/2 | 68 |
| CUDA · GB10 · direct | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 760.7 → 601.9 (-20.9%) | 8/8 | 304 |
| CUDA · GB10 · direct | 49,152 | 2 | 949.16 → 93.52 (-90.1%) | 12,006.6 → 8,854.0 (-26.3%) | 2/2 | 68 |
| Metal · M5 Pro · direct | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 663.0 → 538.7 (-18.7%) | 8/8 | 304 |
| ROCm · Radeon 8060S · temporary | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 737.1 → 591.3 (-19.8%) | 8/8 | 272 |
| ROCm · Radeon 8060S · temporary | 49,152 | 2 | 949.16 → 93.52 (-90.1%) | 13,088.7 → 10,868.6 (-17.0%) | 1/2 | 68 |
| CUDA · GB10 · temporary | 4,109 | 8 | 165.05 → 93.75 (-43.2%) | 764.0 → 1,312.6 (+71.8%) | 0/8 | 272 |

```mermaid
flowchart LR
    A[Stored parent] --> B[Append 32 tokens]
    B --> C[Forget ancestry and export all rows]
    B --> D[Inherit whole base windows and export the rest]
    C --> E[Compare continuations]
    D --> E
    D --> F[Release lane and prune]
    F --> G[Replay from disk on a new worker]
    G --> E
```

```mermaid
xychart-beta
    title "ROCm checkpoint export · full bars and CoW line"
    x-axis ["4109 + 32", "49152 + 32"]
    y-axis "MB per child" 0 --> 1000
    bar [165.05, 949.16]
    line [93.75, 93.52]
```

The separate tier test matched 512/512 predictions per backend against uninterrupted execution and verified 13 exact state comparisons per backend. The short runs with direct writes also verified ten successive checkpoints with L2 disabled, one full rollover and a successful import into an ordinary session. A duplicate import into the active session was rejected.

## Cost of L2 ownership accounting

On a separate GB10 run with a 49,152-token parent, 111 of 125 sampled caller stacks in `offload` included `recompute_all_charges`. Samples were taken about every 650 ms under a debugger and include rollback saves. They locate work, without measuring GPU time. The timings below come from unprofiled runs.

L2 previously rebuilt the list of unique digests in every live layout for each pooled segment. It now visits entries in ascending key order, assigning each segment once. The owner and distinct byte totals stay the same. This comparison holds the direct capture strategy constant across separate runs on the same device class. The full control also uses the new accounting. The long ROCm runs used different Radeon 8060S units. The M5 Pro had 64 GiB for the earlier run and 48 GiB for the final run, so the Metal comparison across runs is confounded.

| Backend | Parent tokens | Pairs per run | CoW median ms with previous L2 accounting | CoW median ms with new accounting | Change |
|---|---:|---:|---:|---:|---:|
| ROCm · Radeon 8060S | 4,109 | 8 | 588.6 | 81.6 | -86.1% |
| ROCm · Radeon 8060S | 49,152 | 2 | 10,407.3 | 152.6 | -98.5% |
| CUDA · GB10 | 4,109 | 8 | 601.9 | 201.5 | -66.5% |
| CUDA · GB10 | 49,152 | 2 | 8,854.0 | 245.3 | -97.2% |
| Metal · M5 Pro | 4,109 | 8 | 538.7 | 137.0 | -74.6% |

An earlier implementation used a temporary buffer for sliding attention. At 4,109 tokens on CUDA it took 1,313 ms versus 764 ms for the full control (eight pairs). The final path writes each component directly into its reserved slice. These are separate runs. Local build activity overlapped some CUDA measurements. The long comparisons have only two pairs per run. Timings include synchronous store work and vary with store history. They cannot establish a throughput gain or a latency bound.

## Individual pairs

### ROCm · Radeon 8060S · final · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 159.09 | 82.63 | -48.1% |
| 1 | 112.21 | 81.77 | -27.1% |
| 2 | 117.56 | 75.27 | -36.0% |
| 3 | 113.64 | 81.59 | -28.2% |
| 4 | 120.57 | 76.69 | -36.4% |
| 5 | 114.96 | 81.60 | -29.0% |
| 6 | 119.83 | 76.60 | -36.1% |
| 7 | 115.58 | 84.23 | -27.1% |

Observed ranges were 112.21–159.09 ms for full capture and 75.27–84.23 ms for CoW.

### ROCm · Radeon 8060S · final · 49,152 tokens

Full capture 949,159,060 B. Incremental capture 93,521,044 B. The host mirror held 1,004,735,932 distinct segment bytes for 2,846,920,124 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 580.59 | 154.02 | -73.5% |
| 1 | 570.73 | 151.16 | -73.5% |

Observed ranges were 570.73–580.59 ms for full capture and 151.16–154.02 ms for CoW.

### CUDA · GB10 · final · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 369.26 | 231.42 | -37.3% |
| 1 | 342.15 | 227.14 | -33.6% |
| 2 | 334.05 | 196.02 | -41.3% |
| 3 | 310.14 | 199.38 | -35.7% |
| 4 | 330.62 | 196.95 | -40.4% |
| 5 | 320.56 | 209.61 | -34.6% |
| 6 | 325.53 | 196.17 | -39.7% |
| 7 | 320.99 | 203.66 | -36.6% |

Observed ranges were 310.14–369.26 ms for full capture and 196.02–231.42 ms for CoW.

### CUDA · GB10 · final · 49,152 tokens

Full capture 949,159,060 B. Incremental capture 93,521,044 B. The host mirror held 1,004,735,932 distinct segment bytes for 2,846,920,124 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 1602.91 | 227.05 | -85.8% |
| 1 | 1691.45 | 263.65 | -84.4% |

Observed ranges were 1602.91–1691.45 ms for full capture and 227.05–263.65 ms for CoW.

### Metal · M5 Pro · final · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 273.34 | 130.76 | -52.2% |
| 1 | 217.46 | 142.61 | -34.4% |
| 2 | 226.06 | 130.91 | -42.1% |
| 3 | 217.68 | 142.66 | -34.5% |
| 4 | 229.34 | 132.24 | -42.3% |
| 5 | 218.39 | 141.85 | -35.0% |
| 6 | 229.21 | 131.63 | -42.6% |
| 7 | 219.11 | 144.99 | -33.8% |

Observed ranges were 217.46–273.34 ms for full capture and 130.76–144.99 ms for CoW.

### ROCm · Radeon 8060S · direct · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 317.94 | 201.93 | -36.5% |
| 1 | 368.41 | 305.05 | -17.2% |
| 2 | 414.71 | 423.16 | +2.0% |
| 3 | 700.25 | 516.50 | -26.2% |
| 4 | 695.32 | 660.65 | -5.0% |
| 5 | 1125.41 | 835.97 | -25.7% |
| 6 | 1225.48 | 1187.29 | -3.1% |
| 7 | 1603.30 | 1296.53 | -19.1% |

Observed ranges were 317.94–1603.30 ms for full capture and 201.93–1296.53 ms for CoW.

### ROCm · Radeon 8060S · direct · 49,152 tokens

Full capture 949,159,060 B. Incremental capture 93,521,044 B. The host mirror held 1,004,735,932 distinct segment bytes for 2,846,920,124 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 9306.69 | 8022.11 | -13.8% |
| 1 | 19826.99 | 12792.50 | -35.5% |

Observed ranges were 9306.69–19826.99 ms for full capture and 8022.11–12792.50 ms for CoW.

### CUDA · GB10 · direct · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 464.46 | 289.28 | -37.7% |
| 1 | 553.67 | 393.08 | -29.0% |
| 2 | 579.01 | 437.89 | -24.4% |
| 3 | 729.22 | 551.81 | -24.3% |
| 4 | 792.17 | 652.07 | -17.7% |
| 5 | 997.62 | 789.74 | -20.8% |
| 6 | 1060.62 | 931.69 | -12.2% |
| 7 | 1310.63 | 1106.17 | -15.6% |

Observed ranges were 464.46–1310.63 ms for full capture and 289.28–1106.17 ms for CoW.

### CUDA · GB10 · direct · 49,152 tokens

Full capture 949,159,060 B. Incremental capture 93,521,044 B. The host mirror held 1,004,735,932 distinct segment bytes for 2,846,920,124 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 8132.03 | 6930.68 | -14.8% |
| 1 | 15881.19 | 10777.37 | -32.1% |

Observed ranges were 8132.03–15881.19 ms for full capture and 6930.68–10777.37 ms for CoW.

### Metal · M5 Pro · direct · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 349.17 | 222.54 | -36.3% |
| 1 | 436.33 | 301.99 | -30.8% |
| 2 | 474.42 | 379.93 | -19.9% |
| 3 | 637.52 | 488.87 | -23.3% |
| 4 | 688.41 | 588.49 | -14.5% |
| 5 | 897.37 | 731.21 | -18.5% |
| 6 | 963.00 | 870.28 | -9.6% |
| 7 | 1229.98 | 1036.28 | -15.7% |

Observed ranges were 349.17–1229.98 ms for full capture and 222.54–1036.28 ms for CoW.

### ROCm · Radeon 8060S · temporary · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 313.67 | 192.63 | -38.6% |
| 1 | 404.54 | 282.84 | -30.1% |
| 2 | 411.12 | 385.36 | -6.3% |
| 3 | 700.14 | 521.20 | -25.6% |
| 4 | 773.99 | 661.49 | -14.5% |
| 5 | 1113.23 | 846.17 | -24.0% |
| 6 | 1224.00 | 1160.95 | -5.2% |
| 7 | 1500.29 | 1274.04 | -15.1% |

Observed ranges were 313.67–1500.29 ms for full capture and 192.63–1274.04 ms for CoW.

### ROCm · Radeon 8060S · temporary · 49,152 tokens

Full capture 949,159,060 B. Incremental capture 93,521,044 B. The host mirror held 1,004,735,932 distinct segment bytes for 2,846,920,124 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 8397.23 | 9100.27 | +8.4% |
| 1 | 17780.24 | 12636.92 | -28.9% |

Observed ranges were 8397.23–17780.24 ms for full capture and 9100.27–12636.92 ms for CoW.

### CUDA · GB10 · temporary · 4,109 tokens

Full capture 165,050,516 B. Incremental capture 93,747,348 B. The host mirror held 273,422,644 distinct segment bytes for 1,484,897,588 logical bytes.

| Child | Full ms | CoW ms | Change |
|---|---:|---:|---:|
| 0 | 473.09 | 1128.19 | +138.5% |
| 1 | 554.11 | 1085.33 | +95.9% |
| 2 | 573.24 | 1136.11 | +98.2% |
| 3 | 730.22 | 1239.66 | +69.8% |
| 4 | 797.85 | 1385.62 | +73.7% |
| 5 | 994.43 | 1556.77 | +56.5% |
| 6 | 1068.03 | 1561.13 | +46.2% |
| 7 | 1326.68 | 1792.73 | +35.1% |

Observed ranges were 473.09–1326.68 ms for full capture and 1085.33–1792.73 ms for CoW.
