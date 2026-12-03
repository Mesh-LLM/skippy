# Step planning in Skippy's scheduler

## Goal

Choose what each GPU step of the direct scheduler runs from one view of
what the scheduler knows, through one interface, so that:

- scheduling policies are pure, testable functions that the serving path,
  the simulator and the benches call in the same way;
- a policy can size prompt chunks and hold rows back, not only pick queued
  requests, and the result is always valid for the step;
- the cost model a policy plans with can be swapped, learns in process, and
  can take costs from outside (mesh-llm) and the host's own state.

Two policies ship on the interface: `planned_shortest_first` (SSP-S) and
`planned_co_finish` (SSP-CF). Today's `prompt_order` and `arrival_order`
keep their queue-order implementation and are unchanged.

## The seam

`crates/skippy-scheduler/src/step_plan/` holds everything that does not
depend on the runtime.

| item | what it is |
|---|---|
| `StepView` | the step's inputs: generating requests (tokens produced, time since the last token, output bound, context), waiting prompts (order, tokens left after any cache hit, tokens done, time waited, the lane's chunk offer, capture mode, output bound, prefix reuse, next checkpoint), limits (lanes, step tokens, the 64-token grid, minimum chunk, pool room), and engine facts (rolling prefix hit ratio). Built by `StepView::new`, which refuses an empty or inconsistent view. |
| `StepPlan` | the output: decode rows all or none, a chunk of tokens from each chosen prompt, and every left-out prompt with a `HoldReason`. `StepPlan::new` checks offers, floors, the grid, the minimum chunk, step tokens, lanes and pool room, so an invalid plan cannot exist. |
| `StepPolicy` | `plan(&mut self, view, cost) -> Result<StepDecision, PlanError>`, `observe(shape, took)` after the step ran, `telemetry()` for its parameters and learned values. A policy may keep state that follows from its own past plans and the steps that ran. |
| `StepCostModel` | `predict(shape)`, `observe(shape, took)`, `terms()` and `set_terms(terms)` as plain data, `note_host(sample)`. Object safe. |
| `FixedStepCost` | the GB10 fit (sched-sim) with the measured mixing table and a per-microbatch term; never refits. |
| `OnlineStepCost` | the same linear terms refitted on every step by recursive least squares with forgetting 0.995: features scaled to order one, covariance symmetrised, and each direction's variance bounded on its own, so terms the steps do not excite cannot wind up and the rest keep following change (a +0.6 ms per decode row change is followed in about 380-410 steps after 3k-190k steady ones). A fixed amount of arithmetic per step. |
| `SharedCostTerms` | terms published from another thread (mesh-llm), read without a lock (sequence-numbered atomics). |
| `HostMetrics` | the host's state (`HostSample`: memory pressure, device temperature, clock share); `NoHostMetrics` reports nothing. |
| `SetupAwarePartition` | SSP-S and SSP-CF. |

On the serving side the existing `BatchPolicy` trait is the seam for the
direct queue (`crates/skippy-serving/src/frontend/iteration_scheduler/batch_policy.rs`).
`select` returns a `Selection`: queue positions, `Cut`s (prompt chunks the
step runs only the first tokens of) and, from a planned policy, the
`PlannedStep` that explains every row left out. `check_selection` accepts
a skipped queue head only when the plan names why. `record` hands the step
that ran back to the policy. `Planned` (`batch_policy/planned.rs`) runs
any `StepPolicy` behind `--batch-policy`: it builds the `StepView` from
the queue and the facts lanes attach to their rows, maps the plan back,
owns the cost model, and emits `stage.scheduler_step_plan` once per step.

Lanes under a planned policy offer a whole step (`PrefillChunking::Offer`);
the worker may cut a chunk (`DirectIteration::cut`) and replies with
`ChunkTaken`, and the lane offers the rest again. A lane that asks for a
snapshot inside its offer does so only when the checkpoint lies less than
the minimum chunk into it, and sets the offer's floor past it; otherwise
its offer ends at the checkpoint.

The step simulator (`crates/skippy-scheduler/tests/support/steps.rs`)
drives any `StepPolicy` closed-loop against a truth cost model, and
`tests/step_policies.rs` pins the plans of the two policies on four
workloads in `evals/skippy-step-policy-fixtures.json`.
`benches/step_planner.rs` measures a decision's CPU time.

## One scheduling tick

Names follow the scheduling design's "Policies for the simulator".

### Admission

Not in the step policy. Requests are admitted to lanes before their rows
reach the direct queue; a waiting prompt is in the view once its lane has
offered a chunk. A prompt between chunks is not in the view.

### Composition

1. `W` = waiting prompts with an offer, sorted by (remaining, order), those
   waited longer than `age` (4 s) first. At most `PLANNED_PROMPTS` (16) of
   them are planned; the rest are held as `LaterGroup`.
2. DP over consecutive groups of `W`: `best[i] = min over k of
   group_cost(W[i..k], g0 + i, Q - i) + best[k+1]`. `group_cost` simulates
   the group's own steps: each takes up to the step's room, the largest
   grid multiple whose stall stays under `S_max` while requests generate;
   mixed when the cost model says mixing is cheaper; prompts that finish
   join the generators; with the output-bound hint, generators leave when
   their bound is reached. Cost per step: `wT·waiting·t + wI/(n-1)·g·stall`
   (+ `wT·waiting·tdec(g)` for a separate step), `wT = 1/500`,
   `wI = lambda/21`, lambda 1 (SSP-S) or 10 (SSP-CF).
3. The first group's first step: fill order as `W` (SSP-S) or longest
   remaining first (SSP-CF); each chunk is all of its offer, or ends on the
   grid, never under the minimum chunk (256) and never under the offer's
   floor. Then the stall cap: while anything generates, the step is cut down
   the grid until its predicted stall is at most `S_max` (250 ms); if
   nothing fits, the step is decode only.
4. SSP-CF barrier: while the oldest offered prompt is not in the step, no
   chunk that would finish a younger prompt runs (`Barrier`); if that
   empties the step, the oldest takes what the cap allows.
5. SSP-CF max hold: a prompt whose offer would finish it and that the plan
   holds is timed; past `max_hold` (1 s) it goes first in the fill order and
   passes the barrier.
6. Mixed or separate: decode rows join the step when mixing is cheaper, or
   when a generating request has already waited longer than a decode step.

### Preemption and eviction

None. A held prompt keeps its lane and its state; nothing is evicted by the
step policy.

### Prefix cache and KV interaction

The view carries each prompt's tokens left after its cache hit, the tokens
restored, the distance to its next checkpoint, and the rolling hit ratio.
Under snapshot capture a step may span checkpoints; the lane keeps them as
snapshots. Policies do not choose what is cached.

### Cost per decision

Measured with `benches/step_planner.rs` (sandbox x86, one run each; median
microseconds per decision; 4 and 16 generating requests give about the same):

| waiting prompts | shortest first | co-finish |
|---|---|---|
| 1 | 3-5 | 3 |
| 4 | 19-31 | 19-20 |
| 16 | 700-1,100 (p90 about 1,200) | 730 |
| 64 | 190-330 | 200 |

The DP prices every grouping of the waiting prompts and grows with about the
cube of their number: unbounded, 64 waiting prompts took 41 ms a decision.
`PLANNED_PROMPTS` (16) bounds it; prompts past it, in key order, wait for a
later group, and aged prompts are always among the 16. The decision runs on
the scheduler thread before the step, so it is on the critical path; each
step reports its own as `skippy.scheduler.plan.planner_us`.

## Where the implementation differs from the design's pseudo-code

- The stall cap is absolute whenever a request generates: an aged prompt or a
  256-token piece is never forced over it. The design allowed both.
- A generating request that has already waited longer than a decode step
  forces the next step to include decode rows.
- At most 16 waiting prompts enter the DP.
- SSP-CF has a max-hold cap.
- The mixing decision comes from the cost model (`FixedStepCost` carries the
  measured mixing table; `OnlineStepCost` learns linear mixing terms).

## Settings

`--batch-policy planned_shortest_first | planned_co_finish`, with
`--batch-plan-stall-cap-ms`, `--batch-plan-min-chunk-tokens`,
`--batch-plan-output-bound none|max_tokens`, `--batch-plan-cost
fixed|online|elastic_wave` and, for co-finish, `--batch-plan-max-hold-ms`. Planned
policies require `--batch-checkpoint-capture snapshot`; `plan_*` settings
are refused under any other policy. See `docs/SERVING_SETTINGS.md`.

## Trace

`stage.scheduler_step_plan`, per planned step, attributes under
`skippy.scheduler.plan.`: `policy`, `class`, `predicted_ms`, `actual_ms`,
`predicted_stall_ms`, `predicted_decode_ms`, `gap_max_ms`, `shrunk`,
`decode_rows`, `prompt_tokens`, `prompts`, `deepest_context`,
`held_stall_cap`, `held_barrier`, `held_later_group`, `held_step_full`,
`decode_left`, `inflight_prefill_tokens`, `inflight_decode_rows`,
`planner_us`, `cost`, `prefix_hit_ratio`, `policy.*` (the policy's
parameters and counters, such as `holds_started`, `holds_capped`,
`hold_ms`) and `cost.*` (the cost model's terms after the step). The shape
and `actual_ms` are the observations the cost model learns from, so a
fitter outside the process sees the same stream.

## Adding the next policy

A policy implements `StepPolicy` over `StepView` and is selected by a new
`BatchPolicyKind` value whose `plans_steps` is true and an arm in
`batch_policy_with_plan` that builds `Planned` with it. It gets for free:
the view, valid-by-construction plans, chunk cutting, head-of-queue checks,
the cost model of the operator's choice, the per-step trace and the
simulator.

How each phase of the FG-DRF plan maps onto the seam:

| FG-DRF phase | uses | status |
|---|---|---|
| per-engine state snapshot | `StepView`, `EngineFacts`, `stage.scheduler_step_plan` (inflight prefill tokens, inflight decode rows, prefix hit ratio) | partial: resident KV tokens and bytes, recurrent residency and SLO slack are not in the view |
| online step-time estimator | `StepCostModel` (`OnlineStepCost`, or a new implementation) | available |
| request cost vector | `WaitingPrompt` (uncached tokens, restored tokens, output bound, prefix reuse) | partial: expected decode length and KV memory-time are not computed |
| rank per request, off the hot path | a rank table published like `SharedCostTerms` and read in `plan` | missing: no rank table type yet |
| decode-first budgeted batch construction | `StepPlan` (decode rows all or none, chunks by budget) | available; per-request decode row choice is missing (`DecodeRows` is all or none) |
| dynamic chunking | `ChunkOffer` and cuts | available, on the 64 grid |
| pause and eviction | none | missing: needs a hook in the scheduler loop before `take_batch` that returns typed pause or evict actions |
| admission gate | none | missing: admission happens before rows reach the queue |
| split stages | none | missing: the view assumes one site; the site-aware work units being planned elsewhere would add a site per row |

## Cost models from outside

- **mesh-llm terms.** mesh-llm publishes `StepCostTerms` measured on hosts of
  the same build and device into a `SharedCostTerms`; `Planned` reads it each
  step without a lock and, on a new version, calls `set_terms` on the cost
  model, which keeps learning from there.
- **Host metrics.** A `HostMetrics` implementation samples memory pressure,
  device temperature and clock share; `Planned` passes each sample to
  `note_host` before the step's observation. Both models ignore it today.
- **Observations.** Every step's shape and wall time are in the trace, so a
  fitter outside the process can learn from the same stream and publish terms
  back.
