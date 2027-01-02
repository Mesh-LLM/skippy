---
name: pr-handoff
description: Use when opening a PR with structural invariants or stacked seams, and ALWAYS before pushing a follow-up commit, rebase, or CI/review fix onto an existing PR authored by someone else.
---

# PR handoff and anti-workaround rules

An open PR encodes deliberate design choices — types, ownership, lock ordering,
fail-closed boundaries, and seams staged for stacked PRs. Follow-up commits
pushed to fix CI, resolve merge conflicts, or address review comments must
preserve that design rather than routing around it to make a check pass.

## When authoring or updating a PR

Include `## Design invariants & handoff notes` in the PR description whenever
the PR establishes a non-obvious invariant or belongs to a stack:

1. **Invariants that must hold:** name the guarantees the diff establishes
   (for example: pure-Rust crate stays `#![forbid(unsafe_code)]`, invalid
   config fails closed at the CLI edge, lock never held across trait calls).
2. **Do not hack around with:** list shortcuts you explicitly rejected so a
   follow-up agent does not re-introduce them under CI pressure.
3. **Planned follow-up / stacked seams:** call out any staged types, traits, or
   helpers whose consumer lives in the next PR in the stack. Annotate only
   items where `dead_code` actually fires (private items not reachable from
   tests or another public path) with
   `#[expect(dead_code, reason = "consumed by stacked PR ...")]` rather than
   bare `#[allow(dead_code)]`. Do not annotate staged `pub` items or private
   items exercised by unit tests: the lint does not fire for them, so the
   expectation is unfulfilled and fails under `-D warnings`.

## When picking up an existing PR (CI fix, rebase, or review follow-up)

Before editing a single line on an open PR:

1. **Read the PR description first:** read `## Architecture`,
   `## Compatibility`, and `## Design invariants & handoff notes` in full.
2. **Never trade invariants for a green check:**
   - Do not silence Clippy or rustc warnings with bare `#[allow(...)]`; fix
     the root cause, scope `#[cfg(...)]` to the real consumer, or use
     `#[expect(..., reason = "...")]` only when a documented seam requires it.
   - Do not introduce `unsafe`, coupled `bool` state fields (`can_*` /
     `consumed_*`), or ambient `std::env::var` reads into domain/runtime crates
     to sidestep plumbing a typed config or error.
   - Do not weaken a fail-closed validation into a silent fallback or library
     `eprintln!`.
   - Do not delete or collapse a declared stacked-PR seam without confirming
     with the author.
3. **Rebase and merge conflicts carefully:**
   - When merging `main`, inspect newly landed enum/codec variants, barrier
     classifications, and `native-recipe.json` — wire the new variant through
     the PR's path rather than skipping or stubbing it.
   - Keep `crates/skippy-api/src/native-recipe.json` and patch queue numbers
     consistent (`python3 scripts/check-native-recipe.py`).
4. **Escalate conflicts instead of improvising:**
   - If a CI failure or review request genuinely conflicts with a stated
     invariant in `## Design invariants & handoff notes`, stop and leave a PR
     comment describing the conflict and options rather than silently breaking
     the invariant.

## Verification before pushing a follow-up commit

Run serially in the PR worktree before pushing:

- `just lint` (covers formatting, default and `--no-default-features` Clippy,
  graph input reuse, and native recipe digest)
- Focused `cargo test -p <crate>` for every touched crate
- `node --test .github/scripts/pr-acceptance.test.cjs` when touching PR
  templates or PR check scripts
