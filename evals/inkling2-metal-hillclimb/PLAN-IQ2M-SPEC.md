# IQ2_M + DSpark campaign — queue borrowed from Atomic

Goal: single-stream decode tok/s on the Atomic archive fixture, IQ2_M target + Q8_0
DSpark draft, 64 greedy IDs preserved, TTFT reported separately, engine-managed
memory inside the budget. Reference: Atomic `cf192cbf` published 105.71 tok/s /
7.15 s TTFT on a 48 GB M4 Max at 14 GiB + 100 MiB KV.

This campaign is separate from the IQ4_NL target-only one (`PLAN.md`,
`best-config.json`). Do not mix their numbers; the quant, the KV cache and the
presence of a draft all differ.

## Environment rule

The host must be quiet. Two `rustc` builds and `maxd` from another session put the
load average above 20 and produced a 12.5–26 tok/s spread on the *same* binary in
the same run. Any measurement taken while `uptime` shows a load average above
`ncpu/4` is void: record it as void, do not average it in.

## Baseline (must be re-measured on a quiet host)

Command:

```
LLAMA_SERVER=/tmp/inkling-rel/bin/llama-server \
EXTRA_FLAGS="-fa on -ctk q4_0 -ctv q4_0" \
python3 /tmp/inkling-smoke/bench_archive.py docs/atomic-engine-qwen38-context.txt 19401 <tag> 4096 64 5 <depth>
```

`depth=0` is target-only. The harness checks the 4000 prompt IDs against
`a7515e85`, so a wrong prompt is caught before a number is recorded.

Contaminated first look (record as void, use only for the ID check):

| Build | Decode tok/s (median of 5) | TTFT | 64-ID sha |
| --- | ---: | ---: | --- |
| stock llama.cpp `5bacb7c`, same flags | 22.1 (12.5–22.5) | 17.8 s | `280359ac9279c7e0` |
| Skippy target-only | 26.0 (24.0–26.3) | 17.8 s | `280359ac9279c7e0` |
| Skippy + DSpark depth 3 | not measured | — | draft path runs |

Two facts survive the noise: Skippy and stock emit identical 64 IDs on this
fixture, and the DSpark draft path now executes without falling back.

## Candidates, in submit order

### C1 — draft depth 0 / 3 / 7

Hypothesis: committed tokens per target call is the dominant term. Atomic's own
ablation on the same fixture moved 33.71 → 81.91 (depth 3) → 102.97 (depth 7) →
105.49 (depth 7 + fused prefill) with 55/55 proposals accepted.

Measure: accepted/proposed, committed tokens per verifier call, draft ms vs target
ms, decode tok/s, TTFT, 64-ID sha.
Proof: the draft log must show the block batch reaching `llama_process` with a
non-zero proposal count; a fallback to target-only is a void run.
Decision: keep the deepest depth that is `>= +3%` over the next shallower one at the
same acceptance; report the depth-7 number as the campaign baseline.

### C2 — grouped-route verify matmul for IQ2_XXS / Q2_0

This is Atomic's `inkling_group_iq2_xxs` / `inkling_group_q2_0`. The verification
block is 2–5 rows, and stock `mul_mat_id` handles that shape poorly.

Sizing first: profile one depth-7 decode step and record the share of GPU time in
the two expert families at `n_tokens = 4`. Atomic's kernel exists because the
whole verify block for one expert fits in registers: routes are deduped in-kernel
and up to 5 slots are packed at 6 bits each (`mul_mm.metal:1022-1100`).
Only build this if that share `> 20%` of the step; the same measurement on IQ4_NL
was 60.6% at `n_tokens=1`, so the block variant needs its own profile.
Proof: the candidate run must name the new pipeline in the log, and the control
run must not.
Decision: accept at `>= +1.5%` decode with a spread `<= +-0.3%`, IDs unchanged.

### C3 — bias-in-tile prefill attention

TTFT is 17.8 s locally against Atomic's 7.15 s. Skippy gathers a relative-position
bias per query head and KV position; at 24 heads / 1024 queries / 4096 KV that is
a 384 MiB FP32 expansion per chunk, and our prefill rate falls from 322 to 219
tok/s as the context grows, which is consistent with that allocation.
Atomic instead passes a compact bias table plus sinks, distance indices and the
causal mask, and looks the bias up inside a 16q x 64k tile
(`kernels/fa_aux.metal:613-695`, builder `inkling2-loop.cpp:226-248`).

Measure: the allocation must disappear from the memory trace, prefill tok/s at
1024/2048/2976/4000, TTFT, and logits equality on the 64-ID fixture.
Proof: a trace line showing the new op and no expanded bias tensor; an ineligible
shape must still take the old path.
Decision: keep only if TTFT drops `>= 10%`; a dispatch-count win with flat TTFT is
rejected, as the earlier batch-one fusion was (32.06 → 30.88).

### C4 — expert residency at 8 / 12 GiB

Everything is resident at 14 GiB (8.67 GB of weights), so residency cannot explain
Atomic's gain there. Only worth testing once a budget cap is imposed, and only to
match their curve. Compare placement order (repeated core first) against a plain
cap at the same budget, and count logical reads separately from physical SSD
traffic.
Decision: report as a curve, not a single number; no acceptance gate.

### C5 — draft output folding

Atomic's 105.49 run folds the target's output projection into a draft-specific FP16
tensor. Different artifact, different hash: label it explicitly if used, and keep
the unfolded number as the headline.

## Standing checks

- 64-ID sha must equal the fresh-stock sha for the same prompt; a mismatch voids.
- Peak engine-managed bytes recorded per run.
- One change at a time; control and candidate interleaved in the same session.
- Re-profile after every accepted change before picking the next candidate.

## Submissions

| Job | Spec | Purpose | State |
| --- | --- | --- | --- |
| `job_9tmtbyf14kyj9d5` | `job/make_dspark_spec.py` -> rev `7cb7b17c`, bundle `6919795fcec5` | C1: depth 0/3/7 on `macstudio-2l0352`, 5 reps | queued 2026-12-02T20:26Z |

The job carries the uncommitted llama.cpp series as an xz-compressed patch inside
the spec (three `BUNDLE_n` env chunks, reassembled in `command`), because the
control plane caps one string at 16384 characters. Nothing is pushed. Stage logs
and results land under `$JIANYANG_ARTIFACT_DIR`, and each depth prints one
`INKLING2_RESULT` line with its median, spread, TTFT, 64-ID sha and the server
evidence lines that prove whether the device buffer or the host path ran.

### C1 result (job `job_e0kxey8mv5c7bqa`, macstudio-4f19n3)

| Depth | Median tok/s | Spread | TTFT | 64-ID sha |
| --- | ---: | --- | ---: | --- |
| 0 (target only) | 33.31 | 33.14–33.77 | 6.43 s | `280359ac9279c7e0` |
| 3 | 60.23 | 45.97–62.71 | 6.52 s | `280359ac9279c7e0` |
| 7 | **63.87** | 58.32–64.63 | 6.53 s | `280359ac9279c7e0` |

Accepted: depth 7 (+6.0% over depth 3, +91.8% over target-only), lossless at both
depths. Our target-only 33.31 matches Atomic's published stock 33.11, so this node
is comparable to their reference; the remaining gap to 105.71 is in the block, not
in the target.

### C1 acceptance and the rejection defect (job `job_y4a8b67v9nqbeem`)

| Prompt | Depth | tok/s | accepted/proposed | IDs |
| --- | ---: | ---: | --- | --- |
| archive | 3 | 59.94 | 46 / 50 | `280359ac` |
| archive | 7 | **63.83** | 50 / 84 | `280359ac` |
| prose doc | 0 | 33.45 | — | `d269dd0f` |
| prose doc | 7 | 25.45 | 28 / 229 | `6972719c` **diverges at token 36** |

Speculation pays only where acceptance is high: 92% at depth 3 and 60% at depth 7 on
the archive prompt, 12% on prose where it becomes 24% slower than target-only.
Atomic reported 55/55 on the archive prompt, so our proposals are weaker and our
block is more expensive.

Blocking defect: with many rejections the output stops being lossless. The target
samples the correction, so the suspect is the partial-acceptance rollback
(`spec_ckpt` target and draft restore when `seq_rm` is not RS), not the proposals.
Depth 7 is accepted for the archive workload only until that path is proven.

### Next in queue

1. Rejection-path proof: a prompt with known rejections must reproduce target-only
   IDs exactly; instrument `n_rollback` and the checkpoint restore.
2. C2 sizing: profile one depth-7 archive step and record the share of time in the
   IQ2_XXS gate_up and Q2_0/IQ4_NL down matmuls at `n_tokens = 8` (the block).
3. C3: bias-in-tile prefill (TTFT is 6.5 s here against Atomic's 7.15 s published,
   so this node is not obviously short on prefill; re-check after C2).
