# Scheduler fix and performance status

PR [#233](https://github.com/Mesh-LLM/skippy/pull/233) contains measured fixes
for scheduler admission, cache-off logprob prefill chunks, and Q4_K Metal
scale arithmetic. Serial Rust checks and the earlier native Metal replay passed.
The [PR description](https://github.com/Mesh-LLM/skippy/pull/233) carries the
four historical model tables with their original failures and limits.

Review follow-through split the separate resident-prefix eviction policy out
of this PR at `478f44ed`. Its four files match `main`; focused Just format,
check and warning-denying Clippy passed, as did 1,353 serial cache and serving
tests (32 ignored). The removed policy patch remains in a local backup. The
related Q4_0/Q4_1 Metal arithmetic observation is tracked in
[issue #257](https://github.com/Mesh-LLM/skippy/issues/257) for a separate
measured test. The Q4_K test's half-subnormal input was replaced with a
small normal half input for portability. The `79523f8b` full Metal replay
passed: 340 executed tests, one registered skip, zero failures. All inline
review threads are resolved.

The [first relative-performance protocol](SCHEDULER_PERFORMANCE_PROTOCOL.json)
is performance-only. Its Qwen3.6 c1 run completed eight balanced rounds:
seven of eight metric/layout gates passed, while the p95 TPOT upper bound
against vanilla separate slots was 1.0420, above the registered 1.02 bound.
That comparison and the four-model no-regression claim remain **UNPROVEN**.
The Qwen3.5 c128 first half failed because the local runner read a capacity
summary as if it contained raw request rows; the measured child evidence had
128 complete requests and was retained. Its corrected sealed replacement
passed a 16-cell, 2,048-request independent audit on the previous product
source. The cache-policy split changed Rust
inputs, so those Qwen3.6 and Qwen3.5 runs are diagnostic for the present PR
head. At that point, Coder c256 and Flash c1 merged-source tables were pending. The version 2
protocol registered `79523f8b`, but its build was cancelled before timing:
current `main` added a required split-peer CI receipt and a new native patch.
The [version 3 protocol](SCHEDULER_PERFORMANCE_PROTOCOL_V3.json) pins the
merged `9707dba3` source with the same margins. Before any version 3 timing,
its decision rule was clarified to use the arithmetic mean of eight
resampled paired-round ratios. The historical version 1 file remains
immutable; its reducer used that same statistic. The version 3 product build
`job_gcj37aeavgwxh6q` passed. Eight independently audited balanced rounds
passed all registered relative-performance gates for Qwen3.5 c128 and Flash
c1. Qwen3.6 c1 passed seven of eight; its p95 TPOT ratio versus vanilla
separate slots has paired 95% interval `[1.008287, 1.036571]`, which crosses
the 1.02 bound. The original Coder c256 first cell and two unchanged-limit
diagnostics each completed 247/256 requests with the same nine connection
failures. A live listener sample peaked at 13 queued connections against a
reported 128 limit. A controlled diagnostic measured the JY shell soft
open-file limit at 256 (hard limit unlimited); raising only the soft limit
to 1024 made the same first Coder cell complete 256/256 requests with pinned
model, product, and native settings. This is a diagnostic result, not a
relative timing pass. The [file-descriptor addendum](SCHEDULER_PERFORMANCE_FD_ADDENDUM.md)
was registered before a new balanced Coder comparison, with limit 1024
applied to every arm and all original performance margins retained. Its
first half `job_wh5e6eqr9f9a759` completed the current-Skippy cell 256/256,
then failed the vanilla separate-slot thermal guard (pressure level 1).
That half is excluded. The same immutable spec was rerun as
`job_z02pkxdf82j82sa` after more than 25 minutes of idle cooling; Skippy
and vanilla separate slots each completed 256/256, then vanilla unified
hit thermal pressure level 1. This half is excluded too. The addendum now
registers a 600-second cooldown before every arm and the original eight
rounds split into smaller jobs, with all timing margins unchanged. Round 0
in `job_092xm6yk5fkqrwx` and round 1 in `job_bm54r9m9vsyqrfy` each passed
an independent audit: four arms and 1,024/1,024 complete fixed requests per
round, pinned native settings, caches off, nominal thermals, and matched
request IDs. The grouped rounds 2–3 job `job_v89ft7tbn0fcta1` failed its
thermal guard during round 3's final Skippy cell. Its four complete round-2
cells passed a diagnostic audit, but the registered addendum excludes all
timing from a partially completed job, so **both rounds are excluded**.
Six standalone four-arm replacement rounds were sealed before any result,
with the same requests, order, pins, cooldown, and decision margins. Six
paired rounds remain.
The four-model claim remains **UNPROVEN**.

The 30-second TTFT SLO failed in every arm of the historical Qwen3.5 c128 and
Coder c256 runs. Output differences and earlier task-quality failures remain
recorded in the [history archive](pr-evidence/scheduler-pr233-history-index.json).
This PR makes no task-quality equivalence claim. Historical Thoughtworks
indices 16/227 and the older hybrid-MoE discrepancy remain unresolved.

The live JY campaign ledger is an ignored local file, not part of the PR.
Its job IDs and hashes are authoritative for continuing the campaign; this
tracked page is a dated status snapshot, not an admission or completion receipt.
