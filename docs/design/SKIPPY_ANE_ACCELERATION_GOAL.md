# ANE acceleration goal for cached agent inference

Status: goal set 2026-11-29; Gate 1 kicked off the same day. Gate 1's
Metal-only baseline — including the cached agent-step phase — runs as the
`inkling2-metal-baseline` jianyang job at the harness commit; no ANE
execution has been attempted, so no ANE benchmark or qualification claim
exists yet. The supporting research is
captured in the Notion document
[Apple Neural Engine for Skippy — performance research and experiment plan](https://app.notion.com/p/42656176e572812fa770f66f58ffac01).
This file fixes the parameters that document left open — target model,
hardware, serving workload and quality tolerance — and is the authoritative
record of the goal. A no-go decision recorded with measurements is a
successful conclusion of the goal, not a failure.
## Goal

> Determine whether ANE offload can reduce cached agent-step latency for
> Inkling 2 Mini IQ4_NL in Skippy on M5 Max, without speculation, model
> changes, or reduced task quality. Deliver reproducible measurements and
> either a qualified opt-in implementation or an evidence-backed no-go
> decision.

## Fixed target

### Model artifact

Baseline and candidate use the same pinned artifact:

| Field | Value |
| --- | --- |
| Upstream model | `thinkingmachines/Inkling-2-Mini` |
| GGUF repository | `ggml-org/Inkling-2-Mini-GGUF` |
| Revision | `0bdc580634ceac4c4d921f452777bf44228de9af` |
| File | `Inkling-2-Mini-IQ4_NL.gguf` |
| Size | 17,627,940,768 bytes (≈17.63 GB) |
| SHA-256 | `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4` |

The same revision is already pinned by the Metal hill-climb baseline
(`evals/inkling2-metal-hillclimb/scripts/run_baseline.sh`), which also
measures a Q8_0 arm. IQ4_NL is the qualification artifact; other quants
remain diagnostics. The pinned GGUF is the numerical source of truth: any
ANE-side weight representation must be derived from it and checked against
it. Serving a differently quantized upstream release does not satisfy the
goal.

### Model shape

From the published configuration (`model_type: inkling2_loop`):

- Hidden size 2304, 24 physical decoder layers, vocabulary 201,024,
  1,048,576-token context.
- Layers are grouped in blocks of six: five local short-convolution layers
  (sconv kernel 4) plus one attention layer, with a 1024-token sliding
  window and 24 query / 8 KV heads of dimension 128.
- The looped core executes layers 6–17 three times per token
  (`loop_config`: core_start 6, core_end 18, num_passes 3, gate_rank 64).
- Feed-forward blocks are MoE: 128 routed experts, eight selected per
  token, no shared experts, expert intermediate size 1152.
- The configuration also carries a 23-layer vision tower and a native MTP
  head. The MTP head is disabled for this goal; the vision tower is not an
  offload candidate.

These properties drive candidate selection. The routed experts and dense
projections are the offload surfaces; the repeated core passes multiply
per-pass handoff cost. QVAC's dense-Qwen sidecar is an architectural
reference only and does not support this shape.

### Hardware and platform

| Field | Value |
| --- | --- |
| Chip | Apple M5 Max |
| Memory | 128 GiB |
| Operating system | macOS 27.2.1 (build 26B131) |

macOS 27 makes both public ANE execution routes available on this machine:
Core ML and Core AI. Anything that could qualify must use public APIs.
Private `AppleNeuralEngine`-framework interfaces (ggml-ane, llama.cpp PR
31969, oMLX, mometal's compiled-layout mapping) are research references
only and are excluded from qualification results.

## Workload and primary metric

Skippy serves agentic workloads, so the qualification scenario is a cached
multi-step agent session: instructions and conversation history stay in the
prefix cache, each step appends a tool result, and the model generates the
next action. Cache is retained across steps.

The primary metric is **model time from tool-result arrival to the next
complete model action** (reasoning plus tool-call generation), per agent
step, with cache retained. Suffix prefill and decode are reported as
separate phase breakdowns, never substituted for the primary metric.
Cold-prompt benchmarks alone do not satisfy the goal: prefill rateups
translate to whole-request gains only in proportion to prefill's share of
total time (Notion document, section 9).

The existing hill-climb bench measures decode, prefill, TTFT, concurrency
and memory with a ~1k-token prompt and ~1k generated tokens, greedy. That
shape does not exercise cached agent steps, so Gate 1 must add an
agent-step phase on top of it.

| Dimension | Coverage |
| --- | --- |
| Retained context | 8K, 32K and 64K tokens |
| New suffix per step | Small tool replies, search results, large file reads |
| Generation | Real next actions, fixed sampling and reasoning settings |
| Concurrency | One agent session first, then several independent sessions |
| Controls | Same pinned GGUF, KV precision, prompts, runtime revision and cache policy for baseline and candidate |

## Scope constraints

- **No speculation.** Native MTP, DFlash/DSpark draft pairing and any
  speculative decoding are disabled for this goal.
- **Model looping stays enabled.** The three-pass core is intrinsic
  execution of this architecture, not an optional feature.
- **No model changes.** Architecture, tokenizer, artifact and quantization
  are fixed; candidate changes are confined to execution placement.
- **Public APIs only** for anything that could qualify.
- **Quality is a gate.** Numerical divergence must be investigated and task
  quality preserved before any pass is claimed.

Follow-up research tracks from the Notion document — batched ANE target
verification, weight-memory sharing, auxiliary ANE models — are outside
this goal and remain recorded there for later decisions.

## Acceptance criteria

These are proposed thresholds to test, not predicted gains:

- At least 15% lower median model time per agent step across the
  predefined representative workload.
- p95 step latency no more than 5% worse.
- Steady-state decode throughput no more than 3% worse.
- No additional failed tasks or invalid tool calls on the fixed
  qualification suite.
- Prefix-cache reuse and looped-state correctness preserved.
- Reported for every qualifying run: total memory including allocations
  outside the process (driver/ANE), first-run compilation time, cached
  startup time, and whole-system energy where measurable.
- Actual ANE dispatch confirmed with Apple's placement tooling; a compute
  preference or successful conversion is not placement evidence.

Per repository policy, offline tests and missing-fixture or missing-device
skips do not constitute model or hardware qualification. Qualification
evidence follows the recorded format in
`docs/design/inference-qualification-examples`, with commit IDs and saved
baselines.

## Gates

### Gate 1 interim findings (2026-11-29)

Prefix reuse for the pinned model is currently unavailable in Skippy, at
two independent layers:

1. The default `--prefix-cache auto` mode resolves to `Disabled`, so a
   server started without an explicit flag re-prefills every conversation
   on every request.
2. With an explicit `--prefix-cache on` (mode `lookup-record`), the
   integration still does not construct: no `stage.kv_payload_selected`
   telemetry event is emitted with debug telemetry, `cached_tokens` stays
   0 across growing conversations, and prefill time keeps scaling with the
   full prompt. `KvStageIntegration` returns `None` because the native
   memory behind `inkling2_loop` (hybrid ISWA KV plus recurrent
   short-convolution/loop state) admits no cache representation yet.

Consequence: the goal's cached agent-loop scenario cannot be measured
today. The no-cache measurements stand as the current-behavior record:
locally, median 44.4 s model time per step with 89% redundant re-prefill
(8k: 12.3 s, 74%; 32k: 81.2 s, 92%; 64k: 179 s, 95%, timing out at the
server's 600 s request limit). The fleet job (`job_8ybqhf4sknzd10n`)
reproduces the same cache-hit 0.0 behavior on the M3 Ultra.
Derived projection, clearly not a measurement: with reuse working, a warm
step is suffix prefill plus decode — roughly 1–12 s of prefill against
5–18 s of decode across the session shapes, i.e. a suffix-prefill share
near 15–45%. At the published 1.38x hybrid reference speedup that bounds
the step-time gain at ~4–10%, below this goal's 15% acceptance target.
Enabling hybrid prefix reuse itself removes the 89–95% redundant share —
an order of magnitude larger than any ANE prefill offload could deliver
on the remaining suffix — and is therefore the prerequisite this gate
now blocks on.

**Blocking work item — prefix reuse for hybrid models.** The diagnostic
trail, for whoever picks it up:

- CLI: `--prefix-cache on` maps to `lookup-record`
  (`crates/skippy-cli/src/serve_settings/resolution.rs`).
- Construction: `KvStageIntegration::from_runtime_with_l3_manager` in
  `crates/skippy-serving/src/frontend/generation/server.rs`; it emits
  `stage.kv_payload_selected` telemetry only when construction succeeds —
  absent here, which is the observed evidence.
- Capability source: `crates/skippy-runtime/src/native.rs`
  (`loaded_model_capability` → `skippy_model_memory_cache_capabilities`
  native bits).
- Admission gates: `crates/skippy-serving/src/kv_integration/config.rs`
  (`effective_cache_config`; note `auto` → disabled) and
  `cache_payload.rs` (`effective_cache_payload` needs `resident`,
  `kv_recurrent` or `full_state`).
- Native admission: `llama_cpp/patches/0035` —
  `admit_skippy_cache_capabilities` over the loaded memory; inkling2's
  hybrid memory (ISWA attention plus recurrent short-convolution/loop
  state) currently admits nothing.
- Serving reuse path for hybrid state:
  `crates/skippy-serving/src/frontend/prefix_cache.rs`
  (`retains_recurrent_checkpoints`, the exact-state catalog with 16
  entries) — the record/restore machinery a fix must engage.

A fix must make inkling2_loop's memory admit at least one representation
(the recurrent exact-state snapshot is the natural candidate) so that
`lookup-record` constructs and the exact-state record/restore path
engages for growing conversations. Until then, no cached-scenario
measurement exists for this model on any hardware.

1. **Metal baseline and phase breakdown.** Run the existing hill-climb
   baseline on the pinned IQ4_NL artifact and add the cached agent-step
   phase, measuring complete steps, suffix prefill, decode, expert
   execution and cache reuse. Exit decision: if suffix prefill occupies a
   small share of model time in the cached loop, record an early no-go
   before building a sidecar.2. **Candidate location.** Use the existing command-buffer profile
   (`profile_from_spans.py`) to rank op classes and layer visits, extended
   from decode steps to suffix-prefill windows, and measure handoff and
   synchronization overhead. Protect state-carrying recurrent branches;
   restrict first candidates to token-local branches — the oMLX
   approximation failures are the cautionary example.
3. **ANE offload where the profile supports it.** Sufficiently large
   suffix-prefill projections or grouped expert batches, with routing and
   attention on Metal. Qualify one local stage first to isolate ANE's
   contribution, then the staged path. Calibrate the split and fall back
   when ANE loses, following Splash's scheduling lesson.

## Deliverables

- Reproducible measurements: exact commands, configuration, runtime and
  artifact revisions, host inventory, and observed results for baseline and
  candidate. Warm and interleaved A/B, with cold compilation and cached
  startup reported separately. Measurement tooling follows the repository's
  script conventions and the existing
  `evals/inkling2-metal-hillclimb` harness.
- Quality evidence satisfying the acceptance criteria.
- Either a qualified opt-in implementation, or a no-go decision recorded
  against this document with the measurements that justify it.

## Decision record

| Date | Decision |
| --- | --- |
| 2026-11-29 | ANE research completed and captured in the Notion document. |
| 2026-11-29 | Agentic workload adopted as the qualification scenario; cold-prompt results demoted to secondary evidence. |
| 2026-11-29 | Speculation excluded from this goal's scope. |
| 2026-11-29 | Target model fixed to Inkling 2 Mini IQ4_NL, replacing the provisional Qwen3.8-27B Q4_0 proposal. |
| 2026-11-29 | Goal set. No implementation started. |
| 2026-11-29 | Gate 1 kicked off: cached agent-step phase added to the `inkling2-metal-baseline` harness (commit `afc74e63`) and launched through the jianyang fleet on a james-lab Metal host (`job_8ybqhf4sknzd10n`). Qualification evidence comes from fleet jobs; local dev-machine runs are contrast material only. |
| 2026-11-29 | A local contrast run (M5 Max, cache off) exposed that Skippy's default `--prefix-cache auto` resolves to disabled: the agent loop re-prefilled the whole conversation every step — median 44.4 s model time per step, 89% redundant prefill, cache hit 0.0, and 64k-session requests timing out. The harness now starts the agent phase with an explicit `--prefix-cache on`; prompt-reuse defaults are a serving decision this goal records rather than assumes. |
| 2026-11-29 | Diagnosis completed: prefix reuse is unavailable for `inkling2_loop` at a second, deeper layer — with `--prefix-cache on`, no KV integration is constructed because the hybrid memory admits no cache representation. The cached-scenario measurement blocks on that Skippy capability; the goal record now separates current-behavior (no-cache) measurements from the cached scenario, and the derived projection puts hybrid ANE prefill offload below the 15% acceptance target even before measurement. |
| 2026-11-29 | Fleet hardware after the upgrade wave: both james-lab ≥64 GiB Metal hosts (M1 Ultra 128 GB, M3 Ultra 256 GB) now run macOS 27.2.1, so public Core AI is available on fleet Metal hosts for the eventual ANE gates; the M6 minis remain 24 GB and still cannot host the pinned 17.63 GB artifact. The fleet job was interrupted once by an upgrade reboot and requeued; its Q8_0 arm (48 warm no-cache steps: median 39.7 s model time/step, 84% re-prefill, cache hit 0.0, c4 aggregate 60.2 tok/s) is preserved in the job log for extraction. |

## References

- [Notion research document](https://app.notion.com/p/42656176e572812fa770f66f58ffac01) — benchmark survey, counterexamples, API status, measurement requirements (section 8) and latency arithmetic (section 9).
- [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [published config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/config.json), [pinned GGUF repository](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF).
- Closest implementation references: [QVAC Core ML FFN sidecar](https://github.com/tetherto/qvac-fabric-llm.cpp/blob/9bc53fb4203230f13fa240012c955cde5f33ff15/docs/coreml-ffn.md), [Splash 1.3.0](https://github.com/incoai/splash/releases/tag/1.3.0), [oMLX experimental prefill](https://github.com/jundot/omlx/blob/158bfe2949ceb271966c9acaa041e5493aef2cdf/docs/experimental/qwen35_ane_prefill.md).
- Existing baseline harness: `evals/inkling2-metal-hillclimb` (bench, ceilings, GGUF inventories, per-op Metal profiling).

Any implementation that follows carries the repository's standing
constraints: model-specific lowering belongs in model builders, not shared
stage machinery; stage parity, state handoff and graph contracts are
preserved; the core, model-support and generated patch queues stay
authoritative.
