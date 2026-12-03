# Drafters

## Purpose

A drafter is a model that proposes the tokens that follow a target's next
input. The target verifies every proposal and stays the only token authority.
This document describes the contract a drafter meets, so that a new family can
be added without the layers above it learning its name.

Serving reaches a plan's proposers and a session's draft through this
contract. DFlash is the one drafter behind it today, and default behaviour is
unchanged. [What stays DFlash's own](#what-stays-dflashs-own) lists the parts
that still carry its name.

## Terms

| Term | Meaning |
|---|---|
| Target | The model being served, and the only token authority. |
| Proposer | Anything that proposes tokens: a drafter, native MTP, an N-gram proposer, a host's `LinearProposalIngress`. |
| Drafter | A proposer that is a model of its own beside the target. |
| Anchor | The token the target consumes next. A proposal follows it. |
| Window | The most tokens a drafter proposes at once (`DraftWindow`, at least one). |

## Shapes

Every layer above a drafter asks what it reads from the target and what it
keeps between proposals. `skippy_runtime::DrafterShape` answers both.

| Shape | Reads | Keeps | After a restore (`after_restore`) | Needs of the state memory (`state_access`) | Today |
|---|---|---|---|---|---|
| `TokenFed` | committed tokens | state rebuilt from tokens | drafts once the tokens are replayed | nothing | the separate draft model |
| `RowMirror` | rows the target publishes after each decode | its own cache of those rows | drafts only from rows decoded after the restore point | published rows, which can be copied | DFlash, DFlash2, DSpark |
| `StateReader` | the target's own state, where it lies | nothing | drafts at once | the state itself, in the memory that holds it | none yet |

A `StateReader` is the shape of an adapter that attends to the target's
attention state and has no cache of its own. Nothing has to reach it when the
target rewinds, is restored from a cache or receives handed-off state, and it
adds no per-lane memory.

## What the contract provides

In `skippy-runtime` (`src/drafter.rs`):

- `DrafterShape`, with `after_restore()` and `state_access()`.
- `DraftWindow`: a count of draft tokens that cannot be zero.
  `verify_rows()` is the window plus its anchor. `within_batch()` and
  `within_remaining()` mirror the two caps the block loop applies
  (`capped_to_batch` and `dflash_block_limit`).
- `DrafterInfo` and `DraftProposal`: one description and one result type for
  every family. `StageModel::drafter_info()` and
  `StageSession::draft_propose()` return them for an attached DFlash draft.
- `InPlaceDrafter`: the trait a `StateReader` implements. All four methods are
  required.
- `TargetView`: one lane of the target as an in-place drafter may read it. It
  borrows the session, so the target cannot move while a drafter holds it.
  `StageSession::draft_view()` makes one.
- `draft_in_place()`: calls an `InPlaceDrafter` and rejects a proposal that is
  longer than asked or holds a non-token. A `DraftFault` is advisory: the
  target decodes that step serially.
- `check_in_place_stage()`: a stage of a split target holds only its own
  layers' state, so an in-place drafter runs only on a stage that holds every
  layer it reads.

In `skippy-serving` (`src/frontend/speculative/proposers.rs`):

- `SpeculativeDecodeConfig::proposers()`: the plan's proposers in the order
  the generation paths prefer them, as `PlanProposer`.
- `proposes()`, `attached_drafter()` and `without_proposers()`.

`proposers()` and `without_proposers()` name every field of the plan. A field
added to `SpeculativeDecodeConfig` does not compile until it is classified in
both, so a new proposer cannot be left out of a stand-down by accident.

## Adding an in-place drafter

1. **Native graph.** Add the adapter's graph and its entry points to the
   llama.cpp patch queue. It reads a lane's state through the read path the
   target's own attention uses, up to the anchor position.
2. **Implement `InPlaceDrafter`.** `propose` receives the lane's context,
   sequence and anchor position in a `TargetView`.
3. **Give the model a slot for it.** A field on `StageModel` beside `media`,
   outside the shared `Arc`, declared so that it drops before the native
   model. `&mut StageModel` then reaches the drafter without a lock. Check
   `check_in_place_stage` when it is attached, and have
   `StageModel::drafter_info()` answer with `DrafterInfo::of_in_place`.
4. **Draft through it.** Where serving drafts for a session
   (`RuntimeState::draft_propose`), borrow the model's drafter and the
   session together, make the view with `draft_view()` and call
   `draft_in_place()`. Sessions without an in-place drafter keep using
   `StageSession::draft_propose()`.
5. **Plan it.** Give `SpeculativeDecodeConfig` a field for it, add a
   `PlanProposer` variant, and classify the field in `proposers()` and
   `without_proposers()`.
6. **Pair and select it.** Pairing rows, a package `ProposerKind`, a strategy
   name and a setting, as DFlash has.

Steps 1 and 2 are the family's own work. Steps 3 to 5 are small, because the
sites listed below already go through the contract.

## Where serving uses it

| Site, under `crates/skippy-serving/src/` | Asks |
|---|---|
| `frontend/speculation_gate.rs`, `speculation_plan_is_active` | `plan.proposes()` |
| `frontend/generation_flow.rs`, `gated_speculative` | `plan.without_proposers()` |
| `frontend/generation_flow/text_generation.rs`, the logprobs stand-down | `plan.without_proposers()` |
| `frontend/generation_flow/text_generation.rs`, `draft_token_cap` and `plan_speculates` | `plan.proposers()` and `plan.proposes()` |
| `frontend/local_generation/dflash_decode.rs`, `DFlashDecodeState::for_request` | `plan.attached_drafter()` |
| `frontend/local_generation/dflash_decode.rs`, the block loop's proposal | `RuntimeState::draft_propose()` with a `DraftWindow` |
| `frontend/local_generation/token_generation.rs`, the linear-proposal switch | `plan.attached_drafter()` |
| `frontend/generation/server.rs`, the check that a drafter is not combined with native MTP or a draft model | `plan.attached_drafter()` |

`crates/skippy-cli/src/conversion.rs` asks `plan.attached_drafter()` to decide
whether the separate draft runner stays off.

## What stays DFlash's own

- The plan field `SpeculativeDecodeConfig::dflash`, its strategy name and the
  settings that fill it.
- Attaching the draft (`attach_dflash_draft`) and the telemetry it emits
  (`stage.openai_dflash_attached`, `llama_stage.dflash.*`). Span and attribute
  names are an interface, so none of them changed.
- The names in the block loop (`DFlashDecodeState`, the `dflash-propose`
  runtime label). The loop itself (back-off, adaptive block length,
  verification through the linear-proposal executor) does not depend on the
  family.
- `recurrent_rollback_tokens`, which needs the trained block size when the
  plan states no cap.
- The `dflash_after_*` hooks on `StageSession` and the split wire
  (`split_dflash.rs`, feature rows between stages).
- Pairing, package proposers and the CLI strategy.

## What the contract leaves out

- **Other row mirrors.** A drafter that keeps a cache of target rows must be
  told about every decode, rewind and restore. Those calls are the
  `dflash_after_*` hooks on `StageSession`, and they stay DFlash's.
- **In-place drafters across stages.** A drafter whose layers are spread over
  the stages of a split target is rejected, not approximated.
- **Recurrent layers.** A hybrid target keeps recurrent state where a plain
  one keeps attention rows. Which of the two an adapter reads is part of how
  it was trained, and `target_layers()` names only the layers.
- **Verification.** Proposals are accepted by token equality against rows the
  native verifier samples in causal order. A drafter does not change that.
