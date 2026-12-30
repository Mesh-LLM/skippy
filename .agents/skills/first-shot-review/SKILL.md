---
name: first-shot-review
description: Run before opening or updating a non-trivial Skippy PR to catch the recurring defect classes that compilers and unit tests miss — barrier/rollback ordering, locks across foreign calls, FFI/ObjC callback defaults, cross-OS/feature cfg gaps, and async test races.
---

# First-shot pre-PR review checklist

Run mechanical gates first (`just lint`, which checks formatting, default and
`--no-default-features` workspace Clippy including `unsafe_code`,
`missing_safety_doc`, `allow_attributes_without_reason`,
`struct_excessive_bools`, `disallowed_methods`, `too_many_lines`, and
`cognitive_complexity`, plus `scripts/check-graph-input-reuse.py` and
`scripts/check-native-recipe.py`), then
audit your diff against the five non-lintable failure classes below.

## 1. State machines, barriers, and rollback ordering

- **Barrier scope:** Every scheduler command that mutates KV, cache, or lane
  state is `SessionExclusive` or `GlobalMutation`, never `ReadOnly`.
- **Rollback guards before mutation:** In C++ or Rust rollback helpers, never
  decrement counters, advance `n_past`, or mutate shared metadata before all
  early-return and validation guards have passed.
- **Partial-failure cleanup:** If a multi-layer or multi-lane sync fails mid-way
  (e.g. Core ML `MLState` or KV copy), poison or reset the partially updated
  target state instead of assuming callers always discard it.
- **Cancel and settlement order:**
  - Settle foreground Stop/ACK *before* finalising receipts so receipt status
    and lifecycle status cannot disagree on cancel or transport error.
  - Preserve completed prefixes/answers when a cancellation is polled after
    work succeeded.
  - Thread `CancellationToken` through every grant, batch wait, and reply wait;
    never pass `None` for a group wait that has cancellable lanes.
- **Checked arithmetic on positions/indices:** Use checked addition before
  forming signed RoPE/token positions (`i32`) or buffer capacities.

## 2. Concurrency, locks, and atomics

- **Never hold a lock across foreign code:** Drop `Mutex`/`RwLock` guards before
  invoking trait objects (`Policy`, `CostModel`), callbacks, FFI calls, or I/O.
- **Keep Tokio workers non-blocking:** Never run blocking `JoinHandle::join`,
  synchronous disk I/O, or unbounded waits on Tokio runtime threads.
- **Multi-word lock-free scans:** Verify the exact synchronizes-with / `SeqCst`
  ordering between mask writes and epoch increments; `Relaxed` mask loads paired
  with `fence(Acquire)` do not prevent spurious `Exhausted` on a zero mask.
- **Duplicate handles in batched APIs:** Reject duplicate session pointers or
  lane IDs up front before taking rollback snapshots or mutating per-lane state.

## 3. FFI, ObjC / Core ML, and native C++ patches

- **Callback-populated results default to `Err`:** When an FFI or Objective-C
  API reports success through a closure/block (such as
  `getMultiArrayForStateNamed_handler`), initialise the outer result to
  `Err("callback did not run")`, never `Ok(())`.
- **Validate external schemas before ObjC calls that throw:** Verify expected
  tensor/state names against model descriptions on load so mismatched artifacts
  return a Rust `Err` instead of triggering an uncaught `NSException`.
- **GPU sync before host rollback reads:** Ensure pending GPU work is
  synchronised before copying recurrent or KV rows on the host during rollback.
- **Explicit safety contracts:** Document lifetime, aliasing, nullability, and
  concurrency preconditions in `/// # Safety` on every `pub unsafe fn`
  (especially borrowed-model lifetimes across projectors/handles).
- **Native recipe and ABI consistency:** Whenever `llama_cpp/` patches or ABI
  symbols change, refresh `crates/skippy-api/src/native-recipe.json` and update
  the PR's Compatibility section (ABI version bump, `StageConfig` field changes).

## 4. Cross-feature, cross-OS, and test isolation

- **No-default-features builds:** `just lint` runs `--no-default-features`
  Clippy; gate `trace`-only or optional-feature assertions with matching `#[cfg]`
  attributes.
- **Cross-OS `cfg` audit:** For every helper used only under
  `#[cfg(target_os = "macos")]` (ANE/Core ML/Metal) or another target, scope its
  definition and imports to the same `#[cfg]` so Linux and Windows CI do not
  fail on `dead_code`.
- **Async test synchronisation:** Wait on the actual pool/state transition under
  test (e.g. lane returned to pool), never on an earlier mock/socket signal.
- **Env isolation in tests:** Do not depend on ambient CI/host environment
  variables (e.g. `GITHUB_*`, `SKIPPY_*`); pass explicit config or scrub the
  fixture environment.

## 5. Hot-path allocations and file boundaries

- **No per-step allocations on decode/predict paths:** Cache repeated keys
  (`NSString`), reuse scratch buffers, or use fixed stack arrays for small
  strides/headers instead of allocating `Vec` on every token or predict call.
- **Keep functions and modules focused:** workspace Clippy enforces
  `too_many_lines` (200) and `cognitive_complexity` (20); extract cohesive
  submodules instead of expanding oversized files.
