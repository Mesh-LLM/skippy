---
name: inference-hillclimb
description: Run or resume an inference optimisation campaign. Use profiling to choose changes, compare each against a reproducible baseline, and verify that gains hold within the workload's quality and resource limits.
---

# Inference optimisation hillclimb

Start with the outcome the user wants to improve. Latency at a given load, throughput at a given latency, and peak memory can favour different changes. For a campaign, carry each experiment through a measured decision. For a plan or handoff, identify the first comparison and what result would make you abandon the idea.

## Establish the baseline

When resuming, read the existing experiment record and reproduce the current best on the target device. Keep the original baseline for reporting cumulative gains. Compare each new candidate with the current best to learn what that candidate adds.

Record enough to reproduce the workload, including model and runtime revisions, hardware, input and output sizes, precision, batch size, concurrency, and warm-up or cache state where they matter. Pick a primary metric and the quality or resource limits the workload must meet. Repeat the baseline to estimate variability. When measuring throughput, record the load at which it was achieved. For a memory cap, state what the meter counts.

## Choose the next experiment

Trace a representative request through the runtime. Identify where it waits, computes, or moves data. Use the time spent in that operation, or the bytes it moves at measured bandwidth, to bound how much the proposed change could save. When borrowing an idea, check whether the same cost exists in the receiving system.

| Candidate | What to measure |
| --- | --- |
| Fusion or layout | Identify which allocation, copy, or synchronisation could disappear. Trace the producer and its consumers and distinguish a view from a materialised tensor. |
| Caching or residency | Estimate the fetch time saved per byte retained. Measure actual transfers and stalls as well as logical reads, which can hit another cache. |
| Reducing repeated work | Count expensive calls per useful output. Include the cost of preparing, checking, or discarding extra work when estimating the net saving. |
| Scheduling or batching | Measure queue time and idle execution capacity at the intended load. Check how changing concurrency affects both latency and throughput. |

Pick the smallest change that tests the idea. Name the work it should save, the observation that would confirm it, and the end-to-end metric that should move. If the opportunity size is unknown, measure it first.

## Test, decide and iterate

1. Isolate one change. Interleave control and candidate runs on the same hardware with matched inputs and settings. Use the same build with a switch when practical. Verify from a trace or counter that each run exercised its intended path. For interacting changes, compare each separately and together.
2. Record the primary metric, number of repeats and spread alongside the predicted change in work. Check outputs against the workload's correctness or quality criterion. For stateful execution, check the state handed to the next operation. For a specialised path, exercise an input that takes the fallback.
3. Keep a reproducible gain that clears observed variability and meets the workload constraints. Reject a regression or a failed correctness check. Mark an ambiguous result inconclusive and repeat if resolving it would change the decision. Record the configuration, evidence and decision so the campaign can resume.
4. Use each accepted candidate as the new control and reprofile. Tune parameters around a demonstrated benefit. Finish when the target is met, the agreed budget is spent, or the remaining opportunities are within measurement noise.

Qualify the best combination against the original baseline on representative workloads and devices in scope. Report absolute before-and-after numbers, the spread, the controls, and the measured scope of the result. Include rejected candidates and the evidence that would justify revisiting them.

