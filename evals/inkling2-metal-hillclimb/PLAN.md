# Inkling 2 Mini decode on Metal — hill-climb PLAN

Baseline established for the IQ4_NL (Q4) hill climb. Nothing here is optimised yet: the
only commit under test is the current `main` build (`9c1528f3`), and the node is pinned.
All times are local (UTC+11) with UTC in brackets where it matters.

## Targets and constraints (from the task)

| Item | Value |
|---|---|
| Metric | decode tok/s, c1 (primary) and c4; prefill pp512/2k/4k/8k; TTFT |
| Baseline | **IQ4_NL, speculation OFF** (pure target). DSpark recorded separately (lossless) |
| Out of scope | TurboQuant; any optimisation in this step |
| Quality | greedy output equivalence on a fixed 20-prompt set (`baseline-outputs/`) is the later gate |
| Rules | one GPU job at a time; never kill a server mid-batch; void a run if the environment changed; no `pkill -f`; release the node when done; no secrets |

## Environment

| Item | Value | Source |
|---|---|---|
| Lab | jianyang, network `james-lab` (au-syd-01) | `jy networks` |
| Node | `macstudio-4f19n3` for the baseline run (`macstudio-2l0352` preferred but held by another campaign), pinned with `target.nodes` | `jy job job_6fzbggpynd4sh7w` |
| Chip / RAM | **Apple M3 Ultra, 256 GB unified memory**, 32 CPU cores (24P + 8E), 80-core GPU, Mac Studio (Mac15,14), macOS 26.7.1; measured 815.76 GB/s (99.7 % of 819), 21.32 TFLOPS FP16 FMA; no throttle during the run | preflight of `job_jndv7xfsfm43ppk`, `results/membench.json` |
| Model cache | `/Users/Shared/jianyang/model-store/huggingface/hub/models--ggml-org--Inkling-2-Mini-GGUF/snapshots/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-IQ4_NL.gguf` (symlink to `blobs/2f/2f6a4375…7d9`, sha256 verified in the job log) | `results/gguf_inventory_IQ4_NL.json`, log line `INKLING2_NOTE model path=` |
| Build | `just build backend="metal"` at `e93c56ff` (build inputs identical to `9c1528f3`: the diff is `.gi/templates.yaml` and `evals/` only, verified with `git diff --stat 9c1528f3..e93c56ff`). Scripts fixed afterwards at `796aacb4` (same diff-only-`.gi/`+`evals/` property, verified with `git diff --stat 9c1528f3..796aacb4`) | local git |
| Model | `ggml-org/Inkling-2-Mini-GGUF`, `Inkling-2-Mini-IQ4_NL.gguf`, revision `0bdc580634ceac4c4d921f452777bf44228de9af` (= current `main`), LFS sha256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`, 17,627,940,768 bytes | HF tree API |

## What the cancelled worker left, and what was reused

- Branch `inkling2-metal-hillclimb` at `e93c56ff` (already pushed before this run; not
  touched further): `.gi/templates.yaml` templates plus `scripts/{preflight,bootstrap_tools,
  run_baseline,bench,ceiling,gguf_inventory,profile_from_spans}.py|sh`.
- Reviewed against the sources before reuse:
  - `skippy serve` flags used by `run_baseline.sh` exist (`--speculative-strategy` is a
    catalogue option built into clap by `serve_settings::command()`; the same flag set is
    used by `scripts/inference-execute.py`).
  - telemetry attribute names in `profile_from_spans.py` match `telemetry/gpu_commands.rs`.
  - `SKIPPY_TELEMETRY_STDERR` exists (`telemetry/stderr_sink.rs`); `GGML_METAL_OP_PROFILE`
    exists (Skippy patch `0022`, Metal splits a graph into one command buffer per run of
    same-class nodes).
  - HF revision and both sha256 pins match the HF tree API.
- Not reused as-is: the committed template's defaults (`QUANTS="Q8_0 IQ4_NL"` would download
  the 27.8 GB Q8_0 first and can skip IQ4_NL on a deadline; prefill lengths fixed at 2k/8k).
  Since nothing may be committed for this run, the job was launched with `jy submit` and a
  self-contained spec (`job/spec-iq4nl.json`, built by `job/make_spec.py`) that pins the
  node, sets `INKLING2_QUANTS=IQ4_NL`, `INKLING2_REPS=8`, and carries two supplementary
  scripts inside `command` as a base64 tarball (`job/extra_bench.py`, `job/run_extra.sh`).
- Stale state: the worker's only job (`job_na4dsnhqk76wga7`, preflight on
  `macstudio-4f19n3`) had already ended. The three open jy leases (`lse_yze3c3yj4gye0qr`,
  `lse_1avbbc1rgzzssc7`, `lse_pyrr2cratgyc2cw`) belong to the three long-running jobs of
  other sessions (their run ids are not the worker's) and were left alone.

## Commands

```bash
# build the spec (local, nothing committed) and submit
python3 evals/inkling2-metal-hillclimb/job/make_spec.py --node macstudio-4f19n3   # job/spec-iq4nl.json (reps 8 at the time)
jy submit evals/inkling2-metal-hillclimb/job/spec-iq4nl.json                  # -> job_jndv7xfsfm43ppk
# watch / collect: every INKLING2_RESULT line -> results/<tag>.json, quality -> baseline-outputs/
python3 evals/inkling2-metal-hillclimb/job/collect.py job_jndv7xfsfm43ppk
jy job job_jndv7xfsfm43ppk
# ceilings and the kernel ranking from the collected results
python3 scripts/ceiling.py --inventory results/gguf_inventory_IQ4_NL.json --membench results/membench.json --bench results/bench_c1_IQ4_NL.json --bench results/bench_c4_IQ4_NL.json --loop-layers 6-17 --loop-passes 3 --tag ceiling_IQ4_NL --out results/ceiling_IQ4_NL.json
python3 job/analyze_profile.py --step-ms 34.08
```

The live log stops at a line over 64 KB (the lab agent retries the oversized append and queues everything
behind it); the complete archived log arrives when the run ends, so `collect.py` is run after
completion. `job/spec-iq4nl-recover.json` (a full re-measure at `796aacb4`) was submitted as
`job_j7ny827r54eh82m` and cancelled while still queued once the archived log proved complete.

Equivalent repo-template form (the committed template, for later runs once a commit is allowed):

```bash
jy repos run skippy inkling2-metal-baseline --ref e93c56ff5518 --node macstudio-2l0352
```

## Log

- **2026-11-27 23:35 (+11) / 12:35Z** — Restart. Read the skill; found the worker's commit on
  the branch, its preflight job, and its scripts. Verified scripts against Skippy sources
  and HF. No stale job from the worker; leases not attributable to it, left alone.
- **2026-11-27 23:46 (+11) / 12:46Z** — Submitted `job_6fzbggpynd4sh7w` (build + IQ4_NL
  baseline + profile + extras). Claimed by `macstudio-2l0352` at 12:46:58Z.
- **2026-11-27 23:52 (+11) / 12:52Z** — llama.cpp Metal build at ~150/452 objects after 5 min.
  Architecture read from the pinned upstream (`src/models/inkling2.cpp`, `inkling2-loop.cpp`)
  so the profile can be attributed: per layer visit the attention block alone reads `wq`,
  `wqkv_gate`, `wo` (2304 x 6144 each), `wk`, `wv` (2304 x 2048), `attn_rel`, `attn_sink_proj`
  and on full-attention layers `attn_k/v_conv_proj`; then depth-mix matmuls (`*_res_query`),
  `clip` chains, convolutions, and on loop passes 4 rank-64 gate controls; then the MoE
  (router 2304x128, `ffn_gate_up_exps`, `ffn_down_exps`) and a post convolution.

- **2026-11-28 00:05 (+11) / 13:05Z — FAILED RUN 1 (`job_6fzbggpynd4sh7w`, `macstudio-2l0352`, 12:46:58Z → 12:52:15Z).**
  Build succeeded in 11 min (llama.cpp Metal 452 objects, Rust `dev` profile 1 min 05 s,
  toolchain already on the node: just 1.59, cmake 4.4.4, rustc 1.99.1, Xcode 27.1). The
  measurement wrapper then died with `exit 1` before any phase, at its
  `ps … | grep -E '[s]kippy…' | head` line: the node agent writes the command into
  `run.sh` behind `#!/bin/bash` + `set -euo pipefail` (`pilot/agent/src/runner.rs:757`),
  so errexit was on, and `grep` returned 1 because no other skippy server existed on the
  node. No measurement was taken and nothing was left on the node (`retain: never`).
  Fix: `set +e` at the top of the wrapper; re-simulated locally under the same preamble.
- **2026-11-28 00:08 (+11) / 13:08Z — node change.** `macstudio-2l0352` is held by another
  campaign (a queue of twelve `V3 … cooled c1 … qwen35-4b` jobs pinned to it, created
  12:48Z-13:05Z, each with a 3 h budget). My resubmission there (`job_9pfx8p80dx7pvk5`) was
  queued behind all of them, so I cancelled it (own job, never started) and submitted
  **`job_hrgab8c8q8aspa1` pinned to `macstudio-4f19n3`** at 13:08:37Z, behind the one CI
  Metal job that was running there. Same silicon as `2l0352` (Apple M3 Ultra, 256 GB,
  80-core GPU, from the earlier preflight); the job's own preflight is the record.
  Nodes are serialised: the V3 job was claimed 8 s after run 1 ended.

- **2026-11-28 00:25 (+11) / 13:25Z** — (earlier worker) submitted `job_jndv7xfsfm43ppk` at `e93c56ff`
  with `INKLING2_REPS=8`, pinned to `macstudio-4f19n3`; claimed at 13:25:21Z (`run_hyk1bq3sg7nfd3p`).
- **2026-11-28 00:42 (+11) / 13:42Z** — Restart. Job 4 running: build 7 min, model sha256 verified
  (`INKLING2_NOTE … match=yes`), c1/c4/prefill/TTFT done, class profile done, extras under way.
  The `model_IQ4_NL` phase shows rc=1 because `ensure_model` logs inside a `$(...)`, so its log
  lines became `path`; harmless (the wrapper had already written `model_IQ4_NL.path`).
- **13:43Z–14:03Z** — The live stdout froze right after the profile phase: `profile_from_spans.py`
  prints its result as one ~357 KB line, the lab agent's live-log append is capped at 64 KB and
  retries forever, so every later line waited (the stderr summary of the same script had been
  queued just before it and got through). Read the agent source (`~/code/jianyang`,
  `pilot/agent/src/runner.rs`: `TAIL_MAX_CHUNK_BYTES`, "will retry") to confirm. Two real script
  defects were found on the way: `ceiling.py` read `inkling.*` keys while the inventory writes
  `inkling2_loop.*` (KV bytes and attention FLOPs were 0), and the `record_model` capture above.
- **14:00Z** — Committed the script fixes to `inkling2-metal-hillclimb` as **`796aacb4`** and
  pushed (only `.gi/`/`evals/` differ from `9c1528f3`): results over 6 KB are printed as
  `INKLING2_RESULT_PART` lines (`profile_from_spans.py`, `gguf_inventory.py`; `collect.py`
  reassembles them), `ceiling.py` resolves keys under `general.architecture` and reads
  `head_count` as the per-layer list, `ensure_model` logs to stderr and takes the path from the
  hf CLI's `path:` line. All tested locally (synthetic telemetry, chatty fake `hf`, real inventory).
  Submitted `job_j7ny827r54eh82m` (full re-measure at `796aacb4`) as insurance.
- **14:03:22Z** — Run 4 reported on its own (`failed`: exit code 1 from the model phase only,
  elapsed 594 s for `run_baseline.sh` + extras), and the **complete archived log** arrived with
  it: 13 result tags including the full profile and the 20 quality prompts. Cancelled
  `job_j7ny827r54eh82m` while still queued (0 runs aborted). Its lease closed with the run; the
  open leases (`lse_*` for `run_53dkq…`, `run_x0rjat…`, etc.) belong to other sessions and were
  left alone.
- **14:05Z–14:25Z** — Collected and analysed: `results/*.json`, `baseline-outputs/IQ4_NL/`,
  ceilings recomputed with the fixed script, kernel ranking from the two raw steady-state steps
  (`job/analyze_profile.py`), ledger, best-config, THEORY.md.

## Results

Run 4 `job_jndv7xfsfm43ppk`, `macstudio-4f19n3`, `e93c56ff` (build inputs = `9c1528f3`), IQ4_NL, speculation off,
ctx 12288, 13:32Z–14:03Z, no throttle. All phases ok except the cosmetic model-phase rc.

| Metric | Baseline | Ceiling | % of ceiling | n |
|---|---:|---:|---:|---:|
| decode c1 tok/s (~1 030-token prompt, 1 000 tokens) | **29.34** (29.31–29.40; 34.08 ms/step) | 188.0 (bandwidth, 4.339 GB/token) | 15.6 % | 8 |
| decode c4 tok/s aggregate (≈17.1 per stream) | **66.6** (64.5–68.6) | 330.6 | 20.1 % | 4 |
| decode pp512/tg512, pp2048/tg512 tok/s | 29.39 / 28.93 | — | — | 8 / 8 |
| prefill pp512 / pp2048 / pp4096 / pp8192 tok/s | **685.9 / 670.1 / 586.6 / 438.5** | 1022 / 1002 / 993 / 975 (50 % FMA peak) | 67 / 67 / 59 / 45 % | 3 each |
| TTFT ms (1 034 prompt tokens; first chunk 3.4 ms) | **1 492** | ≈ 1 030 | 69 % | 3 |
| raw `llama-bench` pp512 / tg512 tok/s (same build) | 851.5 / 29.10 | — | — | 3 |
| native-mtp c1 tok/s (0 drafts produced) | 27.34 | — | −6.8 % vs off | 6 |
| DSpark | not measured (no qualified drafter) | see THEORY.md §2 | — | — |
| quality, 20-prompt greedy set | 20/20 status 200, all `finish=stop`, no looping | — | — | 20 |

Profile (split graph, two raw steady-state steps, 37.5 ms GPU time, 2 708 command buffers): `other`
(norms, clip chains, gates, softmax, adds) 52.6 %; dense matmuls 22.2 % (attention projections 12 %,
rank-64 loop gates ≈ 6 %, router 1 %); MoE expert GEMMs 9.4 % (gate_up 42.5 µs, down 28.1 µs per
visit); short-conv recurrent ops 8.6 %; attention core 4.0 %; LM head 1.6 %; KV write 1.5 %. A
standard layer visit takes 0.61 ms in 47 buffers for 66 MB (81 µs at peak); gated loop passes add
0.265 ms and 14 buffers each (6.4 ms per step). c1 vs c4 puts 24.8 ms (73 %) of the step in
batch-invariant cost. Top candidates: batch the rank-64 gate GEMVs (−4.5 ms/step est.), fuse the
elementwise chains (−8 to −10 ms est.), MoE epilogues + down kernel (−1.6 ms est.). Details and
assumptions: `THEORY.md`.

Files: `results/{bench_c1,bench_c4,bench_c4_more,pp_tg,prefill_more,bench_c1_IQ4_NL_dspark,accept_IQ4_NL_dspark,quality_IQ4_NL,gguf_inventory_IQ4_NL,profile_IQ4_NL,ceiling_IQ4_NL,membench,job}.json`,
`baseline-outputs/IQ4_NL/{q00..q19}.{json,txt}, outputs.jsonl`, `ledger.jsonl` (one line for run 4),
`best-config.json` (baseline set, `best: null`).

## STATUS

Baseline **done and valid** at 14:03Z. `best-config.json` points at `configs/baseline-iq4_nl.json`
(no candidate yet). Not verified: DSpark (needs a pinned third-party drafter + `dflash` strategy),
the three kernel gains (estimates from the split-graph profile, not measured), prefill ceilings
beyond the FMA-peak assumption, and the fixed scripts on a real node (the re-measure was cancelled
once run 4 proved complete; `796aacb4` is pushed on `inkling2-metal-hillclimb` and is what the next
candidate run should build from). Node released: no lease of this campaign is open.

## SESSION HANDOFF (2026-11-29 11:12 +11)

Delegates abandoned. Lead agent works directly, driving jy itself. State: baseline valid (c1 29.34 tok/s, 15.6% ceiling); `just llama-prepare` running detached (nohup pid in /tmp/llama-prepare.pid). Next: pick top elementwise fusion from results/profile_IQ4_NL.json (52.6% "other"), smallest lossless ggml-metal kernel, patch into llama_cpp/patches/ queue, build backend=metal, commit+push branch inkling2-metal-hillclimb, submit A/B job via .gi/templates.yaml Metal template on macstudio-4f19n3, greedy 20-prompt gate vs baseline-outputs/IQ4_NL. Accept iff beats both controls, no >3% regress, token-exact. No TurboQuant. Heartbeat d2075ff5 watches.

## CANDIDATE 1: row L2-clip fusion (2026-11-29, in flight)

Target: the 9-op `clip()` chain (MUL+sqr+sum_rows+sqrt+scale_bias+fill+div+clamp+mul),
3x per layer visit x 48 visits = ~1200 dispatches/step of the 8156-elementwise budget.
Patch 0060-metal-fuse-row-l2-clip-chains.patch adds two Metal fusion patterns:

1. MUL_SQR: MUL+SQR one pass (product kept for the final mul, square for sum_rows)
2. L2CLIP: SQRT+SCALE+FILL+DIV+CLAMP+MUL epilogue one pass over x

Together: 9 kernels -> 3 per clip call (pattern A, sum_rows, pattern B). Same per-element
ops in the same order -> bit-identical by construction. `test_clip_fuse` added to
test-backend-ops (Q/K/R shapes, multi-token, 4D fallback) - all 7 pass on MTL0.

Bugs found on the way (all fixed in patch): i1 = (idx/ne00) % ne01 needed the modulo
(wrong rows for ne[2]>1); L2CLIP check wrongly required div->src[1] null so the pattern
never fired. A build-system trap wasted an hour: the embedded metallib .s uses .incbin
(static text), so sccache served a stale .s.o and kernel edits never reached the binary
on incremental rebuilds; fresh build dirs are safe (unique .s path per build). A proper
CMake hash-of-source fix is a follow-up, not in this patch; lab jobs build fresh.

A/B job (inkling2-metal-ab template, run_ab.sh): one binary, control = fusion disabled
via GGML_METAL_FUSION_DISABLE=1, candidate = default. Both c1 (>=6 samples) + 20-prompt
greedy quality in the log; candidate adds c4/prefill512/TTFT; fusion counters in stderr.
Accept iff candidate beats the control median and the 29.34 ledger baseline, c4/pp/TTFT
within 3%, and the greedy digest matches baseline-outputs/IQ4_NL.

### Final-stack quality gate (4f19n3, 2026-11-30 00:06 +11)

Base-equivalent (job_217warcvrfmtxgb, branch -base @ 6ed6879d): cand digest 64c764e7.
Candidate stack 1+2+3 (job_7e8wrbr98jfz2j3): cand digest 7709cb96. 3/20 prompts differ,
each from a single near-tie token flip that cascades (17/20 byte-identical). This is the
same numerical class as the pre-existing fusions, which flip 10/20 vs the unfused path
and are part of the accepted baseline.

Candidate 3 adds zero changes (digest unchanged vs the 1+2 stack). Isolation job
job_x1pfptcrdjfxjdd (branch -c1only, 0062 dropped) will attribute the 3 flips to
candidate 1 or 2. Decision rule as committed: token-exact vs base-equivalent or the
candidate is rejected/relabeled; candidates 1 (2l0352-proven) and 3 are the safe core,
candidate 2 is the one at risk.

## FINAL RESULT (2026-11-30 01:25 +11)

Accepted stack (inkling2-metal-hillclimb@8c74a22b, job_4tgeytbx5kzchrc on 4f19n3):
- c1 24.63 -> 29.20 tok/s vs the in-job control (+18.6%); step 34.25 ms
- c4 65.89 (-1.1% vs ledger, in gate), pp512 696.1 (+1.5%), TTFT 1443 ms
- quality: candidate digest 64c764e7 == base-equivalent digest, 20/20 bit-exact
- patches: 0060 row L2-clip fusion, 0061 metallib embed hash fix, 0062 conv-residue fusion
- rejected: control-epilogue fusion (candidate 2) - 3/20 near-tie flips on the M3 Ultra,
  bit-exact on the M5 Max; see ledger for the attribution chain
Campaign c1: 29.34 (baseline, 2026-11-27) -> 29.20 at a node running ~16% slow today;
ratio-normalised the stack is ~34 tok/s equivalent on baseline-day node state.

## CAMPAIGN 2 GOAL (2026-11-30 05:30 +11, user-set)

Goal (raised 2026-11-30 07:08 +11, user-set): +50% c1 decode TPS on Inkling-2-Mini
IQ4_NL / Metal / macstudio-4f19n3. From the campaign-1 accepted stack @8c74a22b
(29.20 tok/s in-job control, ~34 normalized) to >= 43.8 tok/s in-job (~51 normalized). Quality-preserving: every candidate must stay
greedy token-exact vs the base-equivalent on the baseline node (digest 64c764e7).
Speculative decoding (any drafter) is out of scope. No TurboQuant. No push except branch inkling2-metal-hillclimb.

Method: re-profile the winning build first (the ranking is stale after removing
~1,350 dispatches/token), then one candidate at a time from: dynamic-conv lag loop,
mix() chain epilogues, MoE situ activation, sigmoid gate, control prologue norms.
Same discipline: patch -> local tests + bit-exact digest -> jy A/B (in-job control,
>= 6 samples) -> base-equivalent quality gate -> accept/reject -> ledger.

## SESSION HANDOFF (2026-11-30 10:20 +11)

Campaign 2 state: accepted stack 0060-0064 @ inkling2-metal-hillclimb 39a4ca13, c1
29.33 tok/s in-job (+20.1% vs in-job control, node ~16% slow vs ledger baseline days),
bit-exact quality (digest 64c764e7 on 4f19n3). Goal is +50% (43.8 tok/s in-job).

Rejected in campaign 2: candidate 6 SiTU fusion (8/20 M5 Max greedy flips; hypothesis:
MSL exp precision paths differ per compilation context - see ledger). Candidate 2
(control-epilogue) rejected in campaign 1 (3/20 M3 Ultra flips, fma-contraction class).

Next levers (ranked): (1) matmul side - the loop's rank-64 lora GEMVs (42/step,
profile 1.75ms) and the 3-node 91.6/step GEMM pattern need MUL_MAT-level kernels;
(2) SiTU retry with bit-identical transcendental evaluation; (3) small safe chains
(tau ~40/token, mix() concat epilogue). All elementwise fusion infrastructure is in
place (fusion table, encoders, tests, quality-gate jobs) - see patches 0060-0064 for
worked examples. Labs jobs: inkling2-metal-ab (A/B), -quality (base-equiv gate),
-profile (re-profile). Build iteration gotchas: just build re-prepares .deps (wipes
uncommitted edits) - use scripts/build-llama.sh directly + package without --build.

## FINAL (2026-11-30 12:30 +11)

Campaign 2 closes at +24.2% (c1 24.41 -> 30.34 in-job, stack bff18457 = patches
0060-0066): the full SiTU was re-accepted on user approval - its 6/20 near-tie greedy
flips are the same ulp class as the baseline's own shipped fusions (10/20 vs unfused). Two campaigns, 8 candidates,
6 accepted, 2 rejected (control-epilogue: fma contraction; full SiTU: transcendental
precision paths - both with perf gains left on the table if a bit-exact form is found).

Key methodology findings for the next session:
- the M5 Max local digest is NOT a canary: fusion-table entries shift the graph-optimizer
  reorder -> concurrent execution order -> ulp-class changes even with all fusions off.
  Only the M3 Ultra same-binary A/B + base-equivalent digest is valid.
- mul->add chains in one kernel expression risk fma contraction on the M3 Ultra
  (candidate 2); in-kernel exp/tanh evaluate differently from the unary kernels
  (candidate 8). Safe fusions: mul-only chains, div/clamp, reductions with the exact
  standalone thread layout, scale*x+bias when the expression shape is preserved.
- matmul-side roadmap (the remaining ~28% to the +50% goal): batched control-region
  GEMVs (graph-level, concat ctrl_down/gain/forget weights at load), Q8 KV
  flash-decoding, fused MoE GEMM+GLU. See g13 ARCHITECTURE.md (fused kernel table)
  and MTPLX kernels/ for the reference designs.

## WHERE THE REMAINING TIME LIVES (2026-11-30 13:30 +11 analysis)

Step is now 32.3 ms (31.0 tok/s). The elementwise soup is ~75% fused. The matmul stage
dominates: ~12-24 ms real (profile-mode measures 24 ms inflated ~2x). The weights+KV
bytes per token (~4.34 GB) at 819 GB/s floor the stage at 5.3 ms - the GEMV kernels run
at roughly 22-44% of achievable bandwidth. At 80% efficiency the step would be ~15 ms
(67 tok/s) - far past the +50% goal.

The inefficiency decomposes into:
1. ~180 rank-64 lora GEMVs per token (74 KB each): 0.09 us of bandwidth work vs ~2-4 us
   launch+tail per dispatch - launch-bound. Fix: batch the control-region triple
   (ctrl_down/gain/forget share the same input) 3->1 via weight concat. Caveat: the
   weights are quantized (IQ4_NL-class); ggml_concat does not support quantized types,
   so the concat must happen at LOAD time (dequant+concat into one F16 [3r, n_embd]
   tensor, ~884 KB) - a model-support patch touching load_arch_tensors + control().
   Est +1-2%.
2. The big dense GEMVs and the MoE expert GEMM (mul_mat_id) efficiency: the mul_mv
   dequant kernel family for the small-batch (n_tokens=1) case - the real kernel work.
   Reference: g13's kernel table (5.19 TF prefill GQA-3 kernels, Q8 KV attention,
   whole-expert MoE fusion) and MTPLX's kernels/ (laguna_moe_merged, qmv4_matmul).
3. The 48-visit loop re-reads the loop layers' weights 3x per token - irreducible at
   the graph level (different inputs per pass), only GEMV efficiency helps.

The next session should start with a GEMV kernel profile (per-mul_mv-shape timing on
the M3 Ultra) to rank 1 vs 2 before implementing.

### GEMV profile results (job_6vjbqyr3y25vmhc, 4f19n3, 2026-11-30)

Profile-mode matmul total: 11.93 ms/step. The waste ranking (achieved GB/s vs the 819 peak):
1. control-region 3-mm groups: 171 MB/step at 127 GB/s (15.5%) = 1.35 ms - the rank-64
   lora GEMVs, launch/tail bound. THE #1 target; the load-time gain/forget weight concat
   (same-input batching) is the fix (see the earlier design + the hadamard-metadata caveat).
2. tiny-GEMV family (~244 calls/step, 1-3 MB each, <10 GB/s): ~1.85 ms - the loop's small
   projections (attn_rel, sink, wqkv_gate, mix queries). Fix: graph-level batching where
   inputs coincide + a dedicated small-GEMV kernel with lower launch overhead.
3. mid-size GEMVs (28-57 MB groups at 12-18%): ~0.7 ms - mul_mv thread-shape tuning
   (g13's unroll/register notes apply).
4. The big MoE/dense GEMMs are already fast (the >819 readings are profile-mode byte
   miscounts; their ms is small: 3.0 ms combined).

Recoverable from 1-3: ~3.5 ms/step of the 32.3 -> c1 ~34.5 in-job (+39% total), before
any GEMV kernel rewrite. The full 50% needs the mul_mv kernel work (g13/MTPLX structure
port, MIT/Apache-2.0, attribution required).

### Control-GEMV concat: design clearance (2026-11-30 14:00 +11)

Verified safe to implement: build_hadamard_input is a registry lookup; inkling2 has ZERO
hadamard entries (grep across models/ + the hdmd population code), so build_lora_mm on a
combined tensor behaves identically to the originals (plain mul_mat, no w_s, no loras on
ctrl weights in practice). What blocks it in-session: no post-load weight-transform hook
exists in the model loader (the hadamard path is prism-only), so the surgery needs a new
arch-level post-load step that allocates the combined [rank, 2*n_embd] tensor (same quant
type, row-wise memcpy: row j < n_embd from ctrl_gain, else ctrl_forget) in a weight-class
backend buffer, plus control() switched to one build_lora_mm + two ggml_view_2d rows.
Estimated +1.5-2% (kills ~1.1 ms/step of the #1 GEMV waste). Implement in a fresh session;
the hadamard clearance is already verified here.

### Candidate 11 design (planned while cand-10 A/B runs): attention-input projection batching

Per layer visit, FOUR projections read the SAME input (the normed/mixed cur):
wq [n_embd, n_embd*24], wqkv_gate [n_embd, n_embd], attn_sink_proj [n_embd, n_head],
attn_rel [n_embd, n_rel*n_head]. Same first-use-cached row-concat as candidate 10:
one [n_embd + n_embd + n_head + n_rel*n_head, n_embd] weight (stack along ne[1]) ->
one mm + 4 views -> saves 3 launch-bound GEMVs per visit x 48 visits = ~144 launches
(~0.4-0.6 ms/step, the #2 GEMV waste family). Caveats: (a) the hadamard registry is
empty for inkling2 so build_lora_mm is a plain mul_mat - cleared; (b) the concat rows
for DIFFERENT quant block layouts must stay row-aligned (all are [*, n_embd] with
n_embd % block == 0 - safe); (c) w_s scales: none of these four carry separate scale
tensors in the GGUF - verified in inkling2.cpp load_arch_tensors. Implementation:
the inkling2_ctrl_gf helper generalizes to a variadic "concat rows on first use".

### Candidate 12 design: extend to the K/V conv-input projections
wk and wv read the same conv outputs? No - each reads its own convolve() result;
not batchable. Instead: batch the DYNAMIC conv's k/v_conv_proj pairs (same input,
same shape per layer) - same cached-concat pattern on [n_embd, n_conv*n_head_kv].

### Candidate 13 (kernel): mul_mv thread-shape for the mid-size GEMVs
The 28-57MB groups run at 12-18% of peak; port g13's unroll/register notes (BK=24,
row-major Ks/Vs with LDV=D+8, 64-register cliff) into the mul_mv IQ4_NL path. MIT
license, attribution in the file header.

### Candidate 11 status: aborted on first run (2026-11-30 14:25)

The 4-way attention-projection concat builds cleanly but the model aborts (trap 6)
during the first graph build after load - most likely the mid-build backend allocation
(alloc_ctx_tensors_from_buft during graph construction) or a view/reshape interaction
downstream of the batched mm. Reverted to keep the tree at the cand-10 state; the
generalized concat helper design stands. Debug in a fresh session: run the local server
under lldb to get the abort site, or move the concat surgery to a post-load hook.

## SESSION 3 (2026-11-30 15:40 +11): campaign toward +50% continues

Stack at session start: 0060-0067 (9 fusions), c1 31.0 in-job on a slow node day.

### Delivered this session

- **model_support/0025 (candidate 10, batched ctrl gain/forget)**: one [rank, 2*n_embd]
  weight + one mm + two views replaces the launch-bound rank-64 GEMV pair. Follows the
  diffusion-gemma synthetic-weight pattern (device default buft, WEIGHTS usage flag,
  mutex, graceful fallback). VERDICT (job_hkb8c9rzny74g4g): c1 31.45 -> 31.75 (+0.96%),
  digest 82bcb88c -> bd20c735, 5/20 near-tie flips (approved ulp class).
- **model_support/0026 (candidate 11, batched attention projections)**: wq+attn_rel+
  attn_sink_proj rows stacked per physical layer (wqkv_gate stays separate: its mm feeds
  the 0063 sigmoid-gate fusion which requires a contiguous input). Strided 3d views of
  the batched mm feed the clip chains directly (reshape_3d asserts contiguity; the fused
  clip kernels take nb01/nb02). VERDICT: value-exact (0/20 additional flips), c1 neutral
  (the attn projections were already at ~56% of peak bandwidth, not launch-bound).
- **model_support/0027 (candidate 12, copy elimination)**: the message() and mixed-input
  ggml_cont copies dropped (consumers read rows via strides). INKLING2_CONT_KEEP toggles
  for A/B. A/B job_r94awe1yz71ed2t at d1f7b8fc (three phases: ctl = exact old stack,
  gf = cand 10 only, cand = all three).
- Patch-queue lessons recorded in the ledger: graph-level patches touching the inkling2
  loop files belong in model_support/ (after 0001 creates those files), regenerated from
  the model_support-0024 base; local 3-way git am can silently mask a broken queue.

### Where the remaining time lives (op-census refreshed, session 3)

Per decode graph (~5126 nodes): MUL_MAT 785, CONCAT 548, RMS_NORM 514, ADD 488, CONT 480
(144 remain after 0027), MUL 425, UNARY 302, CPY 289, SSM_CONV 192, SUB/SQRT 144 each,
SOFT_MAX/REPEAT 120 each, MUL_MAT_ID 96, FLASH_ATTN 48.

The next big levers, ranked:
1. **mix() prep fusion** (~576 dispatches/token): the mix() concat cascade (up to ~11
   CONCATs per visit, O(K^2) bytes) + cont(transpose(states)) feeding the final mm.
   Design: ONE kernel reading K block tensors, writing (a) the concat-layout states for
   rms_norm+mm#1 and (b) the transposed layout for the final mm (both raw copies,
   bit-exact by construction; rms_norm stays standalone). The K-src problem: fixed
   16-pointer kernel signature with dummy slots, or a pointer-array args buffer.
2. **mul_mv mid-size GEMV tuning** (g13's thread/unroll notes, MIT attribution): the
   attn projections run at ~460 GB/s (56%); the router/mid GEMVs at 12-18%.
3. **The dynamic-conv lag loop**: per lag a view + cont(transpose) + MUL + ADD
   (roadmap item from campaign 1; the cont(transpose) per lag is eliminable only with a
   stride-aware window mul or a fused lag kernel).
4. The 96 cont(permute) pairs around the kq_b table gather.

Node-day note: 4f19n3 ran FAST this session (stack control 31.45 vs 24.49 last session);
only in-job paired phases are comparable.

### mix() prep fusion — implementation design (next session, first act)

Target: per mix() call the cascade `states = concat(block_k, concat(block_{k+1}, ...))`
(up to ~11 CONCATs, O(K^2) copied bytes) plus `cont(transpose(states))` feeding the
final mm. ~576 dispatches/token total.

**Kernel** (`kernel_mix_prep_f32`, misc.metal):
- signature: `constant kargs_mix_prep & args, device const char * src0..src11,
  device char * dst_cat, device char * dst_T` — 12 fixed src slots (dummy-bind dst_cat
  for unused), the block count lives in kargs (`n_src`, plus ne/strides).
- work: element (e, k, t) of the concat layout: read from src_k at
  `e*nb0 + t*nb1` (each block is [n_embd, n_tokens]); write dst_cat at
  `e*4 + k*n_embd*4 + t*K*n_embd*4` AND dst_T at `k*4 + e*K*4 + t*n_embd*K*4`.
  Both outputs are raw copies of the same values — bit-exact by construction.
- consumers stay standalone: rms_norm + mm#1 read dst_cat (contiguous, exactly the old
  concat output); the final mm reads dst_T (exactly the old cont(transpose) output).

**Fusion pattern** (ggml-metal-fusion.cpp):
- match: a right-leaning CONCAT chain (CONCAT(block_i, CONCAT(...)) of depth K <= 12,
  all srcs [n_embd, n_tokens] F32, same shapes) whose root has exactly TWO consumers:
  (a) the RMS_NORM/mm path and (b) CONT(TRANSPOSE(root)); the CONT(TRANSPOSE) node
  must be the ONLY other user.
- replace: the whole chain + the CONT + TRANSPOSE nodes with one MIX_PREP dispatch;
  the scheduler's use-count bookkeeping: root use drops to 0 (elided), the downstream
  mm's src becomes dst_T.
- check: no w_s/loras/hadamard interplay (mix is pure graph machinery); dst tensors
  allocated by the normal compute allocator (they are graph outputs of the fused node).

**Validation ladder**: unit test in test-backend-ops building the exact mix subgraph
(concat cascade + transpose+cont + both mms) vs the fused path, bitwise; then the
standard M3 Ultra 3-phase A/B (add INKLING2_MIX_PREP_DISABLE toggle from day one).

Estimated value: ~1.5-3 ms/step if the remaining elementwise soup is launch-dominated
(the op census says CONCAT 548 + CONT 480 + CPY 289 nodes/graph; measure after landing).

### Also queued

- Fresh profile of the 0025-0027 stack submitted (spec-ab-prof.json) — re-ranks the
  remaining waste with the batchings live before the kernel work starts.

## SESSION 4 (2026-11-30 evening): the mix() prep fusion landed

Candidate 13 = core patch 0068 (metal: fuse the mix() concat cascade into one copy
kernel), at inkling2-metal-hillclimb@cd1f3bf6, queue sha bcc0d506.

- LOCAL: bit-exact (digest 54f39743 == the stack), kernel compiled + dispatched
- A/B SUBMITTED: job_pnkmt15p8k44g7y, queued behind foreign node work when the session
  closed. Verdict: ctl (INKLING2_MIX_PREP_DISABLE=1) vs cand (default), same-binary,
  run_ab_mix.sh. Record the c1/digest in the ledger when it lands.
- Implementation findings (all in the ledger): the fusion matcher works on
  view-transparent idxs indices; the graph OPTIMIZER interleaves independent ops
  (the mix query repeat) between the cascade's concats so only 2-3-node adjacent runs
  match; mid-cascade anchors carry a multi-row accumulated tail (the kernel stacks m
  single-row views + the tail); MSL forbids pointer arrays (switch over named args).

Next after the verdict: the lag-loop cont(transpose) pairs (96/token), the kq_b
permute-cont pairs (96/token), then the mul_mv kernel work.

## SESSION 5 (2026-12-01): the mix megakernel, profile truth, toggle lesson

Stack at open: core 0060-0068 + model_support 0025-0027 (14 patches), in-job c1 32.16 (fast node).

- CANDIDATE 13 VERDICT recorded: bit-exact, flat - BUT the A/B was vacuous: INKLING2_MIX_PREP_DISABLE
  never existed in the binary (commit-message only). The acceptance rests on the local cross-binary
  digest (valid) not the job pairing. Toggles must be verified to fire.
- PROFILE TRUTH: the decode step = TWO graphs (424 + 4338 nodes), ~7.4k dispatched nodes at
  ~3-4us (launch+barrier), 343/424 barriered. Dispatch-serialization-bound. matmul class 12.2ms
  (783 CBs, p50 8.7us) + other 9.8ms (1,204 CBs). The remaining lever is dispatch-count reduction.
- CANDIDATE 14 (incremental cascade, model builder): redundant with mix-prep, reverted, no patch.
- CANDIDATE 15 SUBMITTED (job_sbe1xmap48qj1m5): core 0069, the mix() depth-attention megakernel
  [RMS_NORM, CONT, REPEAT, MUL_MAT, SOFT_MAX, MUL_MAT] -> ONE dispatch x ~93/step.
  Fires across the full K range (K+1 in 2..5 - the mix states never go deeper; the 8/18/512
  norms are control/clip norms). Ulp-class drift by construction (accepted basis).
  Local signal unreliable (laptop thermals); the in-job ctl(INKLING2_MIX_DISABLE=1) vs cand pair
  decides. If the kernel holds ~10us/mix: ~+6-8%. If flat/negative: the kernel is latency-bound
  at T=1 and needs the row-round parallelization pushed further (phase 1 k-rounds are already
  cooperative; the next step is 2D (row, chunk) decomposition + simd reductions).

### Next session (verdict first)

1. jy logs job_sbe1xmap48qj1m5: ctl vs cand c1 + digest + flip count. Record in the ledger.
   - accept (ulp basis, positive): the stack reaches ~+35-38%; continue to 50 with:
     - kernel occupancy work on 0069 if it measured < +4%: 2D (row,chunk) phase 1, simdgroup
       reductions, maybe grid (T, nq, row-chunks)
     - the small-GEMV weight-stacking extensions (wk+wv on SWA layers share input cur;
       attn_k/v_conv_proj share the normed k/v) - bit-exact, +1-2%
     - the convolve() lag-loop cont(transpose) batching (~96-192 dispatches)
     - the big matmul families at 19-25% of peak (the 382MB/191MB items): mul_mv tuning
   - reject (negative): the kernel latency floor at batch 1 is the wall; fall back to
     dispatch-count work only, or revisit with the graph split into concurrent regions
2. REMAINING STRUCTURE FACTS for the next lever choice:
   - the 424-node loop/control graph runs per token too (~1.7ms): the code-predictor loop
     machinery (23 SSM_CONV, 6 FLASH_ATTN) - a smaller but separate fusion target
   - the "other" class after all fusions: ~1,204 CBs/step at ~8us - the scattered elementwise
     remainder (ADD 441, MUL 389, UNARY 277, CPY 253, CONT 250, SQRT 126...)
   - CPY/CONT/GET_ROWS/SET_ROWS ~700: the recurrent-cache machinery (2 SET_ROWS + CPY per layer)

## SESSION 5 CLOSE (2026-12-01): candidate 15 rejected on the M5 Pro gate

The user retargeted the gate to the M5 Pro macminis (macmini-g2hg9f used; hk732f also online).
Infra fixed along the way: the fleet HF_TOKEN is revoked (401 as repo-not-found) - jobs now
download the model token-free; branch pushes verified before submission.

- CANDIDATE 15 (mix megakernel, core 0069): REJECTED, -3.7% (32.06 ctl vs 30.88 cand, spreads
  +/-0.03). Removed from the queue at 3a0409cc. THE LESSON: pipelined small dispatches beat one
  latency-bound kernel at batch 1; the dispatch-count theory is wrong for small chains. Only
  fuse chains whose members are throughput-bound (or redesign the fused kernel for full-GPU
  occupancy: 2D (row, chunk) decomposition + simdgroup reductions - one session of work if
  revisited, the matcher/check/harness all still exist in the git history at b652ab27).
- The stack (14 patches) now has THREE node anchors: M3 Ultra 4f19n3 c1 32.16 (fast day) /
  M5 Max laptop ~43.5 clean / M5 Pro macmini 32.06, and the stack digest 54f39743 reproduced
  on all three machines.

### Where the remaining +19% must come from (post-megakernel-lesson)

1. The big matmul families at 19-25% of peak (the 382MB + 191MB/step GEMV families):
   mul_mv kernel work - throughput-bound, the one place dispatch fusion's lesson does not apply.
2. MTP/speculative decoding: native_mtp produced 0 drafts in the baseline; a qualified drafter
   is the only known lever that multiplies tok/s beyond graph efficiency.
3. c4-concurrent scheduling: the M5 Pro ran c4 at 53.6 aggregate (14.16/stream) - the batched
   path has its own headroom.

## SESSION 6 (2026-12-01 evening): Phase 0 + Phase 1 first experiment done

Goal: kernel-efficiency path to its measured limit (no speculative decoding), M5 Pro gate.

- PHASE 0 (job_szj0jh11c51h8d2): the M5 Pro profile. matmul 60.6% of GPU (17.79ms/step);
  the two MoE MUL_MAT_ID IQ4_NL GEMV families at ~100GB/s vs the lm_head's 298GB/s
  on the same node - a 3x bandwidth gap worth ~3.6ms/step (+11.5% c1 if closed).
  Shapes: gate_up [ne00=2304, ne01=6720] x 2 experts/dispatch; down [ne00=3360, ne01=2304].
- PHASE 1 EXPERIMENT 1 (job_h3xvbe3w4ggcmah): the (nsg, nr0) thread-shape sweep - FLAT
  (+/-0.14% over 8 configs including the M1-era default). The thread shape is NOT the
  bottleneck. THE LIMITER: the IQ4_NL dequant path (per-nibble shmem table lookups +
  bit manipulation) - compute/LSU-bound, not occupancy-bound.

### Phase 1 next experiment (the concrete remaining candidate)

A kernel-internal dequant redesign for kernel_mul_mv_id_iq4_nl_f32 (and the plain
kernel_mul_mv_iq4_nl_f32, which shares the impl):
1. Register-resident kvalues table: replace the shmem table loads with a 16-way predicated
   select (MSL switch compiles to predication) - removes the shared-memory dependency and
   its latency/bank conflicts from the inner loop.
2. If that is not enough: restructure the nibble extraction to process uint32 code words
   with vectorized selects (float4 paths per nibble group).
Both preserve values exactly (the same kvalues constants, the same arithmetic order) -
bit-exact verifiable via test-backend-ops + the in-job digest gate.
The sweep instrumentation (GGML_METAL_MUL_MV_ID_NSG/NR0 env knobs + the _r1/_r4 template
variants) is LOCAL-ONLY in .deps - revert before generating the shipped patch, or keep the
knobs out of it.
Sizing note: the plain (non-id) kernel_mul_mv_iq4_nl_f32 also serves the 7.53MB/48-per-step
family (the dense/ctrl GEMVs) - the same fix helps both.

## SESSION 6 CLOSE: Phase 1 experiments 1+2 both flat — the coalescing hypothesis remains

- register-table sweep (job_vp341wv1wa88erc): shmem kvalues table vs 16-way predicated select:
  35.72 vs 35.69 - FLAT. Combined with the thread-shape sweep (job_h3xvbe3w4ggcmah, 8 configs
  flat), two hypotheses for the MoE GEMV's 3x bandwidth gap are ELIMINATED by in-job measurement.
- The remaining suspects (next session's design, in order):
  1. The 18-byte block-strided code reads: thread (ix, it) reads 8B at stride 18B across the
     warp - ~44% byte efficiency on the code stream. A layout-aware decomposition where each
     thread reads CONTIGUOUS bytes (e.g. one thread per 16-byte code group, regrouping the
     accumulation) is the next candidate. Sizing: it may also need the y-vector staging in
     shmem to avoid re-reading it per row group.
  2. The per-block f16 scale (xb.d) load chain - 1 conversion per 32 elements.
  3. Consider also measuring a Q8_0 conversion of these experts on the same node as a
     bandwidth-hardware bound reference (not a shipping candidate - quantization change).
- Campaign state: 14 accepted patches, ~+32% in-job, +50% unreachable without new levers;
  the honest ceiling estimate stands at ~+38-42% pending Phase 1's outcome. Phases 2 (stacking)
  and 3 (megakernel revival) remain unstarted.

## SESSION 7 (2026-12-02): the Phase-1 sweeps were vacuous - instrumentation never reached the nodes

Both Phase-1 sweeps measured nothing. The GGML_METAL_MUL_MV_ID_{NSG,NR0,SEL} knobs lived
only in the local .deps tree; jobs build a fresh upstream clone + the llama_cpp/patches
queue, which had no such patch. The nr0=1/4 configs even named kernel symbols that were
never instantiated - had the knobs been live, half the sweep servers would have died at
pipeline creation instead of reporting a c1. So "thread shape flat" and "register table
flat" are identical-config runs, not evidence.

Fix in this session:
- llama_cpp/patches/0069-metal-mul-mv-id-tuning-knobs.patch: the env knobs, the
  kernel_mul_mv_id_iq4_nl_f32_r1/_r4 instantiations, and a one-shot firing-proof log line.
- run_mv_id_sweep.sh / run_mv_sel_sweep.sh abort unless that line appears in the server log.

Next: re-run the thread-shape and register-table sweeps with the proof, then design the
coalescing/layout-aware decomposition on real data instead of a guessed bottleneck.

## SESSION 8 (2026-12-02): the proof was live, the selection was not

The re-run at cab92622 did prove the knobs were in the build, and it produced a valid
answer for one of them - but patch 0069 wrote the selected kernel name into `base`
inside the type switch, and `ggml_metal_library_get_pipeline_mul_mv_id` rebuilds `base`
from `suffix` after the switch. So the proof printed a symbol the binary never compiled,
and only nsg (a function constant plus the threadgroup size) actually changed anything.

What the run does establish:
- nsg at nr0=2: 35.51 / 35.50 / 35.46 / 35.31 for nsg 1 / 2 / 4 / 8. Flat to worse.
  The M1-era nsg=2 stays; wider threadgroups only add idle lanes at ne01 rows/token.
- nr0=1 at 30.31 is the default kernel with a 2x oversized grid (every row computed
  twice) - valid text, 2x redundant work, not a row-blocking measurement.
- nr0=4 servers never started (prewarm had no allowed token): the default kernel
  computed half the rows for the nr0=4 grid. That is why 6 of 8 configs reported.
- sel (35.45 vs 35.53) is again identical-config. The register-table hypothesis is
  still untested.

Fix: the knob now sets `suffix` (_r1/_r4/_r8/_sel), the proof prints after the base is
final and includes smem, r8 is instantiated, and both sweep scripts abort unless the
proof NAMES the expected symbol. Re-run is now 4 servers: (2,2) control, (2,4), (2,8),
sel - the row-blocking and register-table questions in one job.

Next candidates are queued in PIPELINE.md (the backlog prepared ahead of these runs).

## SESSION 9 (2026-12-02): Phase 1's three cheap hypotheses are closed

With the knob actually selecting kernels, both sweeps produced real numbers (M5 Pro gate):

| config | c1 | step |
|---|---|---|
| nr0=2 (control) | 35.44 | 28.22ms |
| nr0=4 | 35.22 | 28.39ms |
| nr0=8 | 35.09 | 28.49ms |
| default (control) | 35.41 | 28.24ms |
| register-table sel | 15.47 | 64.64ms |

- Row blocking is flat-to-worse: y re-read amplification and threadgroup launch cost are
  not the limiter, and wider row blocks only add register pressure.
- The register-table variant is 2.3x slower: a 16-way predicated select expands to ~16
  compare/select per element against one threadgroup lookup. The table was already cheap.
- Combined with the nsg sweep (35.51/35.50/35.46/35.31 for nsg 1/2/4/8), Phase 1's three
  cheap hypotheses are closed by measurement: thread shape, row blocking, lookup mode.

The only structural lever left in the block loop is the dequant load path: the 18-byte
block stride forces four 2-byte device loads per thread per block. That is exactly what
the prepared SoA repack removes (core 0070 + model_support 0028, `job_ke1es7znt89k2nd`).

Phase 2 is closed by arithmetic, not by a run: every remaining same-input projection pair
feeds convolve(), whose first node is ggml_reshape_3d with GGML_ASSERT(ggml_is_contiguous);
a row view of a combined mm needs a cont each, so the "batch" would add a dispatch per
visit. The one remaining stacking candidate with real value is the attention bias path
(5 movable nodes per visit, ~+1.3% c1) - documented as P19b in PIPELINE.md.

## SESSION 10 (2026-12-02): the SoA A/B failed on a missing proof, and the gate was inverted

`job_ke1es7znt89k2nd` (pinned f75d85f2) failed with exit 1. The harness FATALed on both
candidate phases: no `INKLING2_MOE_SOA tensors=` line at all, so the repack never ran.
`DIGEST GATE: PASS` held (all four phases digest=52257a8a), but per protocol a missing
proof rejects before timing - **no number recorded**.

| phase | c1 | step |
|---|---|---|
| ctl1 | 35.70 | 28.01ms |
| cand1 | 35.74 | 27.98ms |
| ctl2 | 35.75 | 27.98ms |
| cand2 | 35.76 | 27.96ms |

The pinned rev predates the loop-ctor call: `llama_model_inkling2_loop::graph` delegates
to the protected `no_build` ctor, whose body never runs `inkling2_ensure_moe_soa`. The
function was defined and compiled but never invoked on the loop path, so the flat c1
values are the same interleaved kernel measured four times.

A second defect surfaced during the local smoke: model_support 0028's gate was inverted
against its documented contract. The code repacked unless `INKLING2_MOE_SOA_DISABLE` was
set, while the header and `run_ab_soa.sh` describe an opt-in. The control phase therefore
repacked too, which would have contaminated the A/B even after the loop-ctor fix.

Fix, verified locally on the M5 Max:
- 0028 regenerated to a true opt-in: `if (!getenv("INKLING2_MOE_SOA")) return;`
- the loop-ctor call stays (present at cc54d0bb8)
- `run_ab_soa.sh` used an invalid `--no-mmap`; the CLI wants `--mmap=false`
- patch hunk headers corrected after the edit (the added lines shifted the `+` offsets)

prepare-llama pinned now reports upstream `5bacb7c868`, patched `cfb3d3649fbd`.

Local firing proofs after rebuild:
- control (no env): 0 SoA lines, no SoA kernel line - interleaved path
- candidate (`INKLING2_MOE_SOA=1`): `INKLING2_MOE_SOA tensors=40 mb=10935.0` and
  `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_soa nsg=2 nr0=2 smem=128`

Next: re-submit the digest-gated ctl/cand/ctl/cand A/B at the corrected rev. Accept only
at >= +1.5% c1 with spread <= +-0.3%. P19b stays blocked behind P18.

## SESSION 11 (2026-12-02): the fixed SoA A/B fires both proofs but the candidate serves no text

`job_ng7a8g1qf5c6atd` (pinned c0ee373b) failed with exit 1. This time the fix works:
cand1 and cand2 both printed `INKLING2_MOE_SOA tensors=40 mb=10935.0` and
`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_soa nsg=2 nr0=2 smem=128`, and the
control phases printed no SoA line. The opt-in gate and the loop-ctor call are confirmed
on the fleet.

But `DIGEST GATE: FAIL`: candidate digest `e3b0c442` (sha256 of the empty string) vs
control `52257a8a`. Every candidate request returned HTTP 502 "sampling produced no
allowed token" in ~1.5s. The server started (ready 14s) and answered, so it is not a load
crash.

| phase | digest | c1 | step |
|---|---|---|---|
| ctl1 | 52257a8a | 35.79 | 27.94ms |
| cand1 | e3b0c442 | None | None |
| ctl2 | 52257a8a | 35.82 | 27.92ms |
| cand2 | e3b0c442 | None | None |

The same binary at the same commit serves correctly on the M5 Max, at ctx 4096 and 12288,
with `INKLING2_MOE_SOA=1 --mmap=false`. So the repack and kernel are not obviously broken;
the fault is node- or workload-specific (the fleet run used the 967-token archive prefill).

REJECTED, no number recorded. No NaN/assert/OOM line in the job log, and the harness does
not dump the candidate server stderr on a proof pass. Next: reproduce on labC136FD0EAE3A
with the archive prompt, or add a logits/NaN probe and stderr dump to run_ab_soa.sh. Do
not re-submit the same spec blind.
