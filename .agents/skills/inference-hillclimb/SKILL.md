---
name: inference-hillclimb
description: Run or resume an inference optimisation campaign against one or more goals set by the operator. Use profiling and controlled comparisons to measure progress within the workload's quality and resource limits.
---

# Inference optimisation hillclimb

## Get the operator's goals

The operator must set at least one goal before the campaign starts. Use goals they stated in the request or previously set for the same campaign. If the goal is missing or too vague to identify what should improve, ask the operator what outcome they want and wait for their answer before planning experiments, profiling, or benchmarking.

Record each goal in the campaign notes or handoff with its metric, desired direction or target, and any constraints the operator specified. If a candidate improves one goal at the expense of another, follow the operator's stated priorities. If those priorities leave the decision open, ask which trade-off they accept.

## Establish the baseline

When resuming, read the existing experiment record and reproduce the current best on the target device. Keep the original baseline for reporting cumulative gains. Compare each new candidate with the current best to learn what that candidate adds.

Record enough to reproduce the workload, including model and runtime revisions, hardware, input and output sizes, precision, batch size, concurrency, and warm-up or cache state where they matter. Establish a baseline for each goal and repeat measurements to estimate variability. When measuring throughput, record the load at which it was achieved. For a memory cap, state what the meter counts.

## Choose the next experiment

Trace a representative request through the runtime. Identify where it waits, computes, or moves data. Use the time spent in that operation, or the bytes it moves at measured bandwidth, to bound how much the proposed change could save. When borrowing an idea, check whether the same cost exists in the receiving system.

| Candidate | What to measure |
| --- | --- |
| Fusion or layout | Identify which allocation, copy, or synchronisation could disappear. Trace the producer and its consumers and distinguish a view from a materialised tensor. |
| Caching or residency | Estimate the fetch time saved per byte retained. Measure actual transfers and stalls as well as logical reads, which can hit another cache. |
| Reducing repeated work | Count expensive calls per useful output. Include the cost of preparing, checking, or discarding extra work when estimating the net saving. |
| Scheduling or batching | Measure queue time and idle execution capacity at the intended load. Check how changing concurrency affects both latency and throughput. |

Pick the smallest change that tests the idea. Name the work it should save, the observation that would confirm it, and the end-to-end metric that should move. If the opportunity size is unknown, measure it first.

For a plan or handoff, identify the first comparison and the result that would rule out the idea.

## Test, decide and iterate

1. Isolate one change. Interleave control and candidate runs on the same hardware with matched inputs and settings. Use the same build with a switch when practical. Verify from a trace or counter that each run exercised its intended path. For interacting changes, compare each separately and together.
2. Record the result for each goal, the number of repeats and the spread alongside the predicted change in work. Check outputs against the workload's correctness or quality criterion. For stateful execution, check the state handed to the next operation. For a specialised path, exercise an input that takes the fallback.
3. Keep a reproducible gain that clears observed variability and meets the operator's priorities and constraints. Reject a failed correctness check or an unacceptable regression. Mark an ambiguous result inconclusive and repeat if resolving it would change the decision. Record the configuration, evidence and decision so the campaign can resume.
4. Use each accepted candidate as the new control and reprofile. Tune parameters around a demonstrated benefit. Finish when the operator's targets are met, the agreed budget is spent, or the remaining opportunities are within measurement noise.

Qualify the best combination against the original baseline on representative workloads and devices in scope. For each goal, report the before-and-after numbers, variability, and whether any stated target was reached. Include the controls, the measured scope, and the evidence that would justify revisiting a rejected candidate.
