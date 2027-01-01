> 👨🏻‍🚀 Written using an agent and person. Not ready for a human to review.

# RFC — Copy-on-write branches on one Skippy lane

Draft · prototype baseline `5f1088d6`

The [embedded lane](../../crates/skippy-serving/src/kv_integration/resident_branches.rs)
supports explicit token inputs and greedy DFlash2 blocks. See the
[reproduction steps and measurements](../../evals/resident-branches/README.md).
A dedicated iteration worker is opt-in. A prepared branch can start an ordinary
single-lane session. Shared-server scheduling remains a proposal.

**Keep the foreground on its lane. When another task actually needs to diverge,
give it a private continuation backed by Skippy's existing resident prefix.**
The first writer appends into free attention cells and gets private mutable
state. A parked task holds a lease, consumes memory, and occupies no execution
lane. Export a portable image only for a separately admitted offload or handoff.

Start with one local stage, unified KV, full-size sliding-window allocation,
and one executing branch plus at most two resident parked branches. The motivating case
is a conversation, a partial summary and a partially ingested tool result.
The caller decides which work is independent and which transcript wins. Skippy
owns exact inference state and scheduling. Keep wire formats, persisted cache
keys, session storage and attention kernels unchanged.

## What already exists

[Resident prefixes](../PROMPT_CACHE.md) already share attention cells through
native sequence membership. Same-stream `seq_cp` scans cell metadata and adds
an owner. It does not copy the K/V tensors. A recurrent checkpoint can share a
whole native cell until the next write, or copy the recurrent component into a
pooled buffer. See the [native recurrent sharing patch](../../llama_cpp/patches/0072-skippy-keep-resident-recurrent-checkpoints-in-shared.patch),
[session operations](../../crates/skippy-runtime/src/session.rs) and
[lane lifecycle](../../crates/skippy-serving/src/runtime_state/lane_lifecycle.rs).
Retaining cells still costs metadata work, token history, synchronization and
possibly a recurrent copy. A fork is not guaranteed constant time.

## Why admission matters

[Post-decode recording](../../crates/skippy-serving/src/frontend/local_generation/token_generation/exact_state_recording.rs)
queues a detached runtime mutation. [Payload selection](../../crates/skippy-serving/src/kv_integration/cache_payload.rs)
prefers a resident prefix when the graph and memory both support it.
A full-state export can occupy the worker that must process the next request.

With Q8_0 KV on Inkling 2 Mini, the graph classified reads of the allocator's
immutable rotation matrices as derived persistent state. This restricted the
graph to full images. The native change identifies these specific reads while
preserving the restriction for writes and unknown derived state. No model
name selects the capability. Callers that explicitly export a full image
must switch to resident handles to avoid that copy.

## One immutable boundary, many continuations

```text
                              46,779 committed tokens
                      ┌─────────────┴─────────────┐
                summary suffix              conversation suffix
                 parked, S                         │
                                          ┌────────┴────────┐
                                     tool prefix T     short turns F
                                        parked            running
```

S, T and F see only cells owned by their sequence, even where logical positions
overlap. Each common row has one physical copy per attention tier. These are
logical paths. A fresh alias
owns all its required cells directly. Dropping an ancestor cannot break a child.

The embedded API serializes operations through one mutable lane owner.

| Operation | Contract |
|---|---|
| `append(suffix)` | Evaluate a nonempty token suffix and return the greedy prediction. The prediction remains outside KV. |
| `fork()` | Retain the current boundary and continue on the live lane. An unchanged boundary reuses the same handle allocation. |
| `switch(&mut parked)` | Check the owner, save the outgoing path if needed and exchange it with the parked path. Roll back on failed restore. |
| `release(parked)` | Drop one handle and collect expired sequences on the lane owner. |

The owner checks allocation identity through weak references. A recycled
sequence number alone cannot identify a branch. Dropping the owner invalidates
its local handles. The caller owns request state and must supply the next input.

## Implemented tiered checkpoints

A frozen boundary owns an immutable token path. Its slot holds either a native
sequence lease or a reference to an exact stored image. Cloning the handle
shares the slot. All aliases see the same placement. An append detaches the
writer and leaves the saved path unchanged.

| Operation | Result |
|---|---|
| `open_tiered(config, manager)` | Open a dedicated lane with a verified model identity and a managed disk store. The configured L2 budget bounds its private RAM mirror. |
| `checkpoint()` | Publish the current path. Hold the image to let later checkpoints inherit its base rows. |
| `offload(&branch)` | Capture the parked sequence and commit a pinned L3 manifest. Try to mirror it in L2, then free its native sequence. Return a shareable `BranchImage`. Repeated calls reuse that image. |
| `tier(&branch)` | Report the fastest backing available to the parked branch. The executing lane can still hold the same tokens. |
| `trim_host(bytes)` | Release any spare export buffer and shrink the disposable L2 mirror. The last image reference keeps L3 protected against eviction. |
| `attach(&image)` | Bind the image to a compatible lane on the same managed store without importing KV. |
| `image.prepare()` | Read and verify one pinned L3 image on a caller-owned thread. The returned object holds a host memory reservation. |
| `switch_prepared(&mut parked, incoming, rollback)` | Exchange two stored boundaries after checking both image identities and capacity. |
| `start(&branch)` | Load an attached checkpoint onto an empty lane. Use `switch` on a running lane. |

The disk lease can outlive the exporting runtime. It is a process-local
capability, with no serialized handle for crash recovery. An unrelated lane
cannot use a local handle. Attachment checks store root, model and state
identities. A random private namespace separates branch records from ordinary
prompt lookup. This separation provides no encryption or isolation from other
code with filesystem access.

L1 shares native sequence membership. L2 and L3 share immutable segments by
digest, including between independently captured parent and child images.
Composite pages use independent layer runs for base and sliding attention.
Window cuts align to absolute positions so an advancing window can still reuse
complete interior segments. Looped models export all executed layer visits.
The recurrent tail follows KV. Unsupported geometries use ordinary fixed-size
cuts. The caller chooses the offload point and waits for publication.

### Inheriting a checkpoint

A fork records the actual ancestor of the live continuation. Switching paths
also switches this ancestry. Equal token IDs alone cannot establish identity
because different batch shapes can change the computed values. A weak link
can observe a later publication of that parent without keeping a dropped
image alive. Repeating `checkpoint()` at the same boundary returns the
retained image.

The first durable save exports the full state. For an eligible extension the
writer inherits every complete base window. It exports the last partial
window again, the new base rows, the current sliding window and the recurrent
tail. On composite pages, both attention components write directly into their
final slices. A changed base layout, insufficient window coverage or a missing
ancestor requires a whole capture. After eight successive extensions a fresh
root limits the number of obsolete recurrent snapshots pinned by a child.

A child binds its parent digest and ordered segment references using the
existing chained manifest format. The store keeps ancestors while descendants
need them. The child's own segment list is sufficient for assembly. The RAM
tier shares inherited handles when the parent's mirror is available. A cold
parent stays cold during publication. A later disk load can populate the
child mirror. `BranchImage::size()` counts the entire logical state.
`captured_bytes()` counts newly exported KV and recurrent bytes, which can
exceed the number of new bytes stored after deduplication.

```rust
let root = lane.checkpoint()?;
lane.append(&suffix)?;
let child = lane.checkpoint()?;
drop(root);
let ready = child.prepare()?; // Can run on an I/O thread.
cache.start_branch_session(&mut runtime, "continued", ready)?;
```

Use the cache created by `KvStageIntegration::from_runtime_with_l3_manager`
for the receiving runtime. Acquire the ordinary lane before calling
`start_branch_session` at a mutation boundary. The cache checks the runtime
instance, model, state identity, store, available cells and empty lane. A
failed import discards the new session. A busy lane is left untouched. The
owner still carries the pending prediction, sampler and output stream.
See the [replay and byte comparisons](../../evals/resident-branches/LINEAGE.md).

When L3 publishes or reads a branch, L2 can use the verified slices directly.
A disk read checks each segment digest and the whole payload or chain digest.
The RAM mirror owns its immutable segments, so the lane can reclaim an
exclusively owned export vector after publication.

L2 charges each distinct segment to the lowest live cache key that references
it. Visiting entries in key order lets a single set of borrowed digests cover
every layout, including repeated ranges within a branch. A change in ownership
moves the charge without moving the bytes. For E entries and R total segment
references, rebuilding charges takes expected O(E log E + R) time.

On Linux CUDA the lane touches the destination pages before the first transfer.
It can keep one pageable vector between saves if its full capacity fits in the
remaining L2 budget. A stored restore or host trim drops this allocation.
The buffer is scratch space and can outweigh the storage saved by sharing
segments. Call `trim_host` after a burst of saves to release it.

The owner reserves transfer headroom and checks physical KV occupancy before
a cold exchange. A resident rollback lease can pin every live cell. Two large
branches can instead take turns in the same pool when the current boundary is
already stored and the lane has no resident leases. Reset then frees the live
sequence before import. Holding the current handle through admission prevents
another thread dropping the last alias between the check and the switch.

Offload still commits synchronously. The basic `switch` can also block on disk.
To stage disk reads elsewhere, retain the outgoing boundary, offload both
branches and move their images to an I/O worker. Call `prepare` on each image.
This verifies the pinned manifest and payload without filling the lane's L2
mirror. Dropping a prepared result releases its pin and memory reservation.
Call `switch_prepared` on the owner with the destination first and the rollback
image second. An intervening append or a different image invalidates the
exchange. Validation precedes mutation. An import failure restores the outgoing
boundary from the staged bytes. A failed rollback poisons the lane.

## Relative attention after relocation

Re-exporting the same bytes does not guarantee the same reduction order.
A restored key can move to a different cell while retaining its token position.
On supported unified flash-attention graphs with a single causal sequence,
relative attention indexes keys by position, masking missing columns and
padding to the same width as the uninterrupted prefix. Bias indices use those
same columns. Graph reuse checks both the physical KV extent and logical width.
Canonical contiguous caches keep the dense path. Duplicate positions, unsupported
layouts and backends without the row operation fall back to physical order.
The [paired controls](../../evals/resident-branches/TIERED.md) compare greedy
predictions and saved state separately.

## Dedicated iteration worker

`ResidentLane::open_scheduled(config, store, draft)` loads one runtime, attaches
an optional DFlash2 draft before opening the session and gives the iteration
worker exclusive access to native state. Pin, load, export, release and decode
run at its global mutation fence. The synchronous lane owner holds the private
sequence pool, admission policy and rollback handles. It performs disk reads
and publication outside the runtime worker. It never registers branches in
public prefix lookup or multiplexes independent server sessions.

`decode_block(anchor, limit)` consumes one caller-held prediction and verifies
up to seven proposals. Its inputs are the committed tokens. Its next prediction
stays outside KV. The worker accepts the matching prefix and trims rejected
rows or retires a fully accepted verification checkpoint before returning.
Admission accounts for physical occupancy, remaining context, batch limits
and sliding-window rollback space. When only the next token fits, decoding
falls back to one target step. A failed forward or repair poisons the lane.

The branch API uses batched verification on macOS and for recognized Linux
CUDA KV placement. Other placements, including ROCm, issue a target step
for each proposed input up to the first mismatch. This preserves the greedy
boundary without rollback. It gives up speculative acceleration. The change
is local to branch decoding. Callers requiring a stop or grammar check after
every token should use a limit of one.

A new pin resets the live draft at the target position, just as a restore
does. This gives both children a common starting point without serializing
draft features. It costs proposal quality until new inputs warm the draft.
The guarantee concerns the frozen target state. Changing verification shapes
can change floating-point rounding, so a warm run without a fork can diverge
from a cold child. Keep pending predictions and output state with the caller.

### Foreground priority on a resident branch

An embedded owner that shares its lane with independent background input
can enqueue bounded chunks in `BackgroundPrefill`. Call `poll` with a fresh
view of the foreground before each quantum. A ready request defers work
without changing either branch. With a known next arrival, `Due(instant)`
also defers when the time left is at most the last measured cost of two
switches and one append. The first poll with positive slack can probe that
cost. Varying chunk lengths and device load can make it an underestimate.

```rust
use skippy_serving::kv_integration::resident_branches::{
    BackgroundPrefill, Foreground, PrefillProgress,
};
use std::num::NonZeroUsize;

let mut work = BackgroundPrefill::new(lane.fork()?, NonZeroUsize::new(64).unwrap());
for chunk in background_input.chunks(64) {
    work.enqueue(&lane, chunk)?;
}

// One iteration of the owner's event loop. Check the inbox again after each call.
let view = if inbox.is_empty() { Foreground::Idle } else { Foreground::Ready };
match work.poll(&mut lane, view)? {
    PrefillProgress::Deferred => { /* service the foreground */ }
    PrefillProgress::Committed(next) => { /* save next alongside the background */ }
    PrefillProgress::Empty => { /* no queued input */ }
}
```

The queue retains a lease on its branch. The caller controls the chunk limit.
The current path plus all pending tokens must fit the context. Physical space
is checked again on dispatch. Keep both boundaries resident while polling.
Use explicit offload and preparation outside this path for cold branches.
The queue preserves input and prediction boundaries. Call `into_branch` to
cancel pending inputs and recover the last committed handle, or drop the
queue and let the owner collect the lease.

This is cooperative. An arrival during a native call can wait for the rest
of that quantum. A continuously nonempty foreground can starve background
work. Callers that need guaranteed progress must reserve service time or
limit incoming work. Poll until empty when the foreground drains.

## Proposed shared-server integration

Use an opaque, process-local handle with a runtime incarnation, slot and
generation. Bind it to the authorized namespace, admitted model, adapters,
stage, layout, positions, exact input path and committed revision. Increment
the revision on every mutation including rewind, replacement and reset. Check
again when queued work runs. A matching length, session name or hash alone
cannot authorize reuse. Initially reject non-token inputs and mutable adapter
changes. Invalidate all handles on unload or runtime recovery.

Separate the immutable target from request state. Only identical target
lineage at the same committed boundary can reuse a previously frozen image
for exact resumption. An arbitrary radix hit on identical tokens may have
different batch rounding. A cache hit remains valid for ordinary prefix reuse.
A resumed request keeps its own sampling, RNG, grammar, stop matcher, output
cursor and pending input. A new fork starts fresh request state. Never expose
a partial tool or summary branch through ordinary radix lookup.

### What happens on write

| State | Ownership rule |
|---|---|
| Base attention, sliding attention and auxiliary tiers | Alias every required cell through native resident save. Append into free rows. A rewind removes only the writer's membership. Forbid in-place position shifts, destructive compaction and reuse of any row another owner still needs. Reject unsupported operations before mutation. |
| Convolution and recurrent state | Freeze only at the exact native boundary. Use the native shared cell when eligible. Require the first write to gather into a private cell before any in-place kernel. Otherwise reserve a recurrent-only buffer before switching. Never truncate a recurrent snapshot to a shorter prefix. |
| DFlash2 | Complete or roll back verification, reconcile accepted target position and drain pending work before freeze. Invalidate stale draft work by generation. Use the existing [prefix restore reset](../../crates/skippy-runtime/src/dflash.rs) and re-anchor at the target cursor. Allow target-only steps until draft inputs are valid. Measure acceptance and warm-up cost. |
| Next token | A prefix restore does not promise usable logits. Yield prefill with a nonempty suffix remaining. During decode, park after sampling a committed next input that has **not** entered target KV. Save that token and the advanced sampler state. On resume feed it once, without sampling or emitting it twice. If there is no safe next input, finish the step or decline the switch. |

Keep the evaluated target cursor, pending token and delivered output cursor
distinct. No switch inside a speculative window or a partially submitted
native batch. A CPU lease protects lifetime. Device completion orders access.

### Switch transaction

1. Validate both generations, reserve destination growth and a recovery slot,
   pin the destination, then reach a safe boundary. Recheck runnable foreground
   work before a discretionary switch.
2. Reuse the outgoing snapshot if unchanged. Otherwise save into a fresh
   cache sequence, verify all tiers and publish its lease only after success.
   Failure here leaves the live lane untouched.
3. Keep both leases through rebinding. Restore the destination, its token
   history, draft anchor and continuation. Validate native position and
   history before changing the visible owner. A restore can clear the lane
   before failing. Restore the outgoing lease on failure. If that also fails,
   isolate the lane, invalidate affected work and replay from authoritative
   inputs or return an explicit error. Never continue from partial state.
4. Release obsolete references after commit. Reuse the existing
   [sequence pool](../../crates/skippy-serving/src/kv_integration/mod.rs),
   outside active and rollback IDs. Quarantine failed drops. Coordinate
   private leases, radix leases and offload readers under one accounting
   authority. Cancellation retires only the cancelled owner's references.

For the first summary step, freeze F and let the same lane consume the summary
suffix directly from F's current state. No import is needed. If foreground
work arrives before any mutation, drop the proposed child and keep F live.
If S advanced, freeze S and restore F. Resume a tool prefill by its exact
remaining suffix. **Never concatenate KV from divergent paths.** To put a
completed tool exchange before intervening turns, restore the tool branch and
evaluate those turns again in canonical order. A replacement summary likewise
requires a new prefix and replay of the retained tail. The caller commits a
replacement only against the expected transcript revision.

## Scheduling and bounded memory

Use [step planning](../../crates/skippy-scheduler/src/step_plan) for a validated
choice between foreground work, a switch, and optional capture. Feed observed
freeze, restore, first-write and draft warm-up costs into the cost model.
Mandatory parking is a dependency of the switch. Optional persistence uses
existing capture offers and urgency. Coalesce superseded best-effort captures
before export, preserve explicitly required checkpoints and keep disk I/O
outside the runtime lock. Never report a resident lease as durable. Existing
recovery semantics remain in force after a crash.

Drain runnable foreground work before starting or resuming a summary. A
dependent question makes its tool a prerequisite. Bound starvation by raising
the tool's priority as its deadline approaches and limiting bypasses. Under
sustained traffic cancel optional summaries before consuming foreground
headroom. If context runs out, use the existing blocking compaction or explicit
capacity error. Do not promise progress from idle time alone.

At load, budget through [resource planning](../../crates/skippy-scheduler/src/resource_plan).
At each switch use component capacity and eviction policy with physical
occupancy, [reservations and leases](../../crates/skippy-serving/src/kv_integration/resident_prefix.rs).
For **each** tier require

```text
unique occupied rows + outstanding unmaterialized reservations
    + new private growth + verify/rollback headroom <= usable rows
```

Charge only incremental reservations. Also require available sequence IDs,
recurrent slots or bounded host bytes, token metadata, draft workspace and
temporary overlap while both leases are pinned. Check native placement and
fragmentation. An aggregate maximum alone cannot prove fit across unequal
tiers. Recheck after eviction using actual freed cells. Never evict a parked
request as an ordinary cache entry.

For example, 65,536 base rows minus 46,779 shared rows leaves 18,757 before
other users and reserves. If three paths diverge there and add 4,096, 2,560
and 512 rows, 11,589 remain. A completely full 64K prefix has no room to
diverge in a 64K pool. Sharing cannot change that. Decline optional forks,
release disposable work or serialize execution when capacity is tight.
Keep the existing full-state fallback for supported explicit handoffs.

## Follow-up criteria

The [measurements](../../evals/resident-branches/README.md) cover branches and saves on a dedicated lane. Shared scheduling would add
switch offers and cost observations in `skippy-scheduler`. Serving would
supply the view and execute validated plans. Measure turn-end coalescing
separately from branch switching. A faster save alone cannot predict
first-content latency under load.

1. **Prove admission and isolation.** On CPU and Metal compare alternating
   divergent branches against uninterrupted runs with matched batching and
   cell placement. Apply the [existing logit gate](../PROMPT_CACHE.md)
   (maximum absolute error 1e-6 across the vocabulary). Test the real looped
   model, both attention tiers, window wrap, recurrent pool exhaustion,
   speculative rejection, sampled-token resume, stale handles, cancellation,
   parent-first release and failure at each switch stage. Check exact token
   order, zero duplicated output and return to initial occupancy.
2. **Measure the primitive.** Compare full images, native resident save/restore
   and lease reuse at 8K, 32K, 46,779 and near capacity. Include a full-pool
   refusal. Target p95 below 10 ms for a **fresh** resident freeze plus child
   creation on a 64K lane over at least 100 warm trials per depth. Include
   synchronization. Report restore, first divergent step, round trip, bytes
   copied, physical rows, host/device peaks and draft recovery separately.
   A cheap handle clone alone cannot pass.
3. **Replay the workload.** Pin the same runtime and hardware across full
   images, foreground priority alone, resident branches alone and both.
   Counterbalance order over at least five rounds at each batch size. Use
   InferenceKit for quality and record scheduler traces. Report first-content
   p50/p95/max and count under two seconds, read and dependent completion,
   summary progress, throughput, between-token latency, cache hits and thermal
   conditions. Include continuous arrivals and three successive replacements.
   Require correct answers and completed reads. Report regressions and keep
   the feature opt-in until the end-to-end tradeoff is reviewed.

Only consider a paged KV rewrite if profiling shows that metadata scans or
attention over masked cells dominate after resident branching. If recurrent
copies or draft resets dominate, address those components first.
