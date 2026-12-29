# Skippy Coordinator

`skippy-coordinator` owns pure single-node resource planning, split-topology
planning, and coordinator lease/fencing rules. It deliberately does not know
about QUIC, gossip, protobuf, Tokio, iroh endpoint IDs, or process management.
The embedding application owns those parts; this crate only answers:

- What context and lane count fit a local model's memory budget?
- Which split stages fit the participating nodes' memory budgets?
- Is this coordinator claim valid?
- Does this newer claim supersede an older coordinator?
- Is this load fenced by the current accepted claim?
- How many planned stages must accept before a split can start?

## Mental Model

A split runtime has one coordinator. The coordinator chooses a topology, asks
the planned stage runtimes to accept a lease, and only loads the split if a
majority of those planned stages accept.

Every accepted claim is keyed by:

- `model_id`
- `package_ref`
- `manifest_sha256`

That means a stage remembers the current coordinator claim for a specific model
artifact. A newer term for the same model/package/manifest can replace an older
one; stale terms cannot.

```mermaid
flowchart LR
    C["Coordinator node"]
    S1["Stage A"]
    S2["Stage B"]
    S3["Stage C"]
    F1["Claim fence"]
    F2["Claim fence"]
    F3["Claim fence"]

    C -->|"Claim term T, topology hash, participant hash, lease"| S1
    C -->|"Claim term T, topology hash, participant hash, lease"| S2
    C -->|"Claim term T, topology hash, participant hash, lease"| S3

    S1 --> F1
    S2 --> F2
    S3 --> F3

    F1 -->|"accept/reject"| C
    F2 -->|"accept/reject"| C
    F3 -->|"accept/reject"| C
```

## Terms, Leases, And Hashes

Each claim carries:

- `coordinator_id`: the node that owns the split generation.
- `coordinator_term`: a monotonic-ish term chosen by the runtime for the split generation.
- `topology_id` and `run_id`: the concrete split generation being claimed.
- `participant_set_hash`: hash of the planned participants and capacity inputs.
- `topology_hash`: hash of the planned stages, owners, and layer ranges.
- `lease_until_unix_ms`: wall-clock lease expiry.

The current host runtime uses a 4 hour split coordinator lease. The lease is a
fence, not a heartbeat protocol. If a load arrives after the lease expires, the
stage rejects it.

```mermaid
flowchart TD
    Claim["CoordinatorClaim"]
    Shape{"Shape valid?"}
    Existing{"Existing claim?"}
    Stale{"term < current term?"}
    SameTerm{"same term?"}
    SameEpoch{"same topology/run/coordinator/hashes?"}
    Accept["Accept claim"]
    Supersede["Accept and supersede older term"]
    Reject["Reject claim"]

    Claim --> Shape
    Shape -- "missing fields, term 0, expired lease" --> Reject
    Shape -- "ok" --> Existing
    Existing -- "no" --> Accept
    Existing -- "yes" --> Stale
    Stale -- "yes" --> Reject
    Stale -- "no" --> SameTerm
    SameTerm -- "yes" --> SameEpoch
    SameEpoch -- "yes" --> Accept
    SameEpoch -- "no" --> Reject
    SameTerm -- "no, newer term" --> Supersede
```

## Startup Flow

The coordinator must win a quorum before it loads stages. Quorum is a majority
of the planned stage count:

```text
quorum = planned_stage_count / 2 + 1
```

For a 3 stage split, 2 accepts are enough. For a 4 stage split, 3 accepts are
required.

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant A as Stage A
    participant B as Stage B
    participant D as Stage C

    C->>A: ClaimCoordinator(term T)
    C->>B: ClaimCoordinator(term T)
    C->>D: ClaimCoordinator(term T)
    A-->>C: accepted
    B-->>C: accepted
    D-->>C: failed or unavailable
    Note over C: 2/3 accepted, quorum reached
    C->>A: LoadStage(term T, coordinator_id)
    C->>B: LoadStage(term T, coordinator_id)
    C->>D: LoadStage(term T, coordinator_id)
```

If quorum is not reached, the coordinator must not load the split.

## Topology Planning

The host supplies model metadata, memory budgets, and any speed and network
measurements. The coordinator returns a context length, a lane count and a
sequence of contiguous, nonempty layer ranges. A required stage zero stays
first. Duplicate node IDs are rejected so a budget cannot be spent twice.
If supplied, per-layer weights, KV and recurrent costs must each cover every
layer. For a nonuniform KV cache, pass `kv_bytes_per_token_by_layer` with
one entry per split layer, summing to `kv_bytes_per_token`. An empty vector
uses the uniform share of the total.

For a model with a known token table, use
`let request = input.with_embedding(embedding);` and pass that request to
placement, locked placement, rebalancing and throughput estimation.
`TokenEmbedding` distinguishes a tied projection, a table borrowed only
by NextN and a separate output. The layout takes precedence over the
scalar lookup size. A single stage holds a shared table once. Separate
stages each need a copy. With no layout, `&input` retains both endpoint
charges and a one-layer model keeps the full projection cost.

After moving a cut, call
`request.required_stage_bytes(start..end, context, lanes)` to repeat
the memory calculation with the same layer costs and final-stage KV.
The free `required_stage_bytes` function only supports uniform KV with
no additional final cache or endpoint sharing.

### Admission and workload

Each stage must fit after the device cap and runtime headroom. The cost of a
layer includes its weights, KV allocation at the selected context and lane
count, and per-sequence recurrent state. The final layer also carries any
extra final-stage KV. Native sequence limits and reserved IDs constrain lanes.
A fast node cannot borrow memory from another stage.

Hosts with additional placement constraints can supply a per-range check
to `plan_topology_with_stage_admission`. The predicate receives the
owner, first layer, resident costs, context length and parallel lane
count. The planner checks those limits at each workload and cut.
Changing a boundary can move a whole block
between devices, so failure on one range does not reduce the host's
budget for every other range.

Automatic context selection starts at the model's native context and uses
the shared context floor, capped at native. An explicit positive context can
request a smaller window. Without network measurements, size for the highest
feasible context, then the fewest stages, then the most lanes. With network
measurements, prefer lower network time, then higher context and more lanes.
The cost search holds that context and lane count fixed across orders. If
the winning cut still has room, increase context or lanes only when the same
assignment fits without shrinking either dimension. When more lanes fit,
repeat throughput placement at the larger workload, since the best cut can
change before the pipeline saturates.

### Choosing stages and cuts

With `auto_balance` off, the planner uses capacity and network placement.
When enabled, it first tries nodes with positive decode rates. The required
coordinator must still lead the plan. An unrated node remains available if
the rated pool cannot fit the workload, including device and stage-count
constraints. For automatic sizing, keep the full pool's capacity plan if
it offers more context or, at equal context, more lanes. At equal workload
it can also satisfy a network target the rated plan misses. A timing estimate
for the selected stages alone does not imply complete pool coverage.

With comparable rates, assess subsets and orders before committing to a
worker. For each order, dynamic programming finds an admissible cut using
stage weight bytes divided by estimated decode bytes per second. When the
host supplies `input_lookup_bytes`, the input table still occupies memory
but only the output projection streams the full table during decode.
Use zero with unknown layouts. When calibrating with observed busy times,
discount the same lookup bytes from the input stage's measured workload.

- `Latency` minimises the sum of stage times for one serial request. Equal
  sums favour a lower bottleneck.
- `Throughput` (the library default) minimises the larger of the slowest
  stage time and total compute time divided by the available lanes.
  Under saturation the slowest stage sets the pace. With one lane this
  reduces to serial time. Ties favour lower total work.

A complete pairwise RTT matrix prices the closed ring, including the return
to stage zero. An incomplete matrix is discarded. With only coordinator
probes, use the largest selected hop times the stage count, charging a
missing remote probe at the worst observed hop in the pool. Capacity and
speed-aware placement use the same probe policy within each pool. Without
observations, both network time and target status stay unknown. At the
selected workload, minimise stage count first, then compute time. A measured
zero still counts as an observation. With measurements the optional TPOT
target applies to the network term alone. Prefer candidates meeting it, then
minimise compute plus network time. Break ties by fewer stages, the other compute metric,
fewer inferred probes, greater minimum headroom and deterministic ordering.

Search all orders through six nodes. For larger pools, retain permutations
of the largest budgets up to that limit, individual worker alternatives and
prefixes by capacity, speed and proximity, including reversed workers and
network ordering. When workload sizing is open or the shortlist finds no
fit, include the order from capacity placement so the shortlist cannot
hide a larger feasible window at the same network cost.

Capacity placement checks every subset through ten nodes. Larger fleets
use the largest budgets with any pinned head, every single-worker alternative
and the nearest budgets. With a full RTT matrix they also vary each member
of the capacity prefix in turn. This bounds search on infeasible fleets.
Heuristic subsets and ring orders can miss a better or feasible placement
on large heterogeneous fleets.

`rebalance_topology` uses the same cut solver on an **existing** ordered
set. It does not replace workers or renegotiate the workload.

## Load Fencing

Stages validate fenced loads against the accepted claim. A `LoadStage` is
accepted only when:

- it has a non-zero `coordinator_term`
- it has a `coordinator_id`
- the stage has an accepted claim for the same model/package/manifest
- the load term equals the claim term
- the load coordinator equals the claim coordinator
- the load topology/run equals the claim topology/run
- the accepted lease has not expired

Loads with `coordinator_term = 0` and no coordinator ID are treated as
unfenced legacy/local loads and bypass this coordinator policy.

```mermaid
flowchart TD
    Load["LoadStage"]
    Unfenced{"term 0 and no coordinator_id?"}
    ClaimExists{"matching claim exists?"}
    Match{"term, coordinator, topology, run match?"}
    Lease{"lease still valid?"}
    Start["Start stage runtime"]
    Reject["Reject load"]

    Load --> Unfenced
    Unfenced -- "yes" --> Start
    Unfenced -- "no" --> ClaimExists
    ClaimExists -- "no" --> Reject
    ClaimExists -- "yes" --> Match
    Match -- "no" --> Reject
    Match -- "yes" --> Lease
    Lease -- "expired" --> Reject
    Lease -- "valid" --> Start
```

## Superseding And Fencing Old Work

When a stage accepts a newer term for the same model/package/manifest, the host
runtime fences stale work:

- running stages with older coordinator terms are shut down
- preparations with older coordinator terms are cancelled
- stale stop requests cannot stop a newer running stage

```mermaid
sequenceDiagram
    participant C1 as Old coordinator
    participant S as Stage
    participant C2 as New coordinator

    C1->>S: ClaimCoordinator(term 10)
    S-->>C1: accepted
    C1->>S: LoadStage(term 10)
    S-->>C1: ready

    C2->>S: ClaimCoordinator(term 11)
    Note over S: term 11 supersedes term 10
    S->>S: shut down older running stage
    S-->>C2: accepted
    C2->>S: LoadStage(term 11)
    S-->>C2: ready

    C1->>S: StopStage(term 10)
    S-->>C1: rejected as stale
```

## Scenarios

### 1. Fresh Split Startup

The coordinator plans a topology, sends `ClaimCoordinator` to every planned
stage, reaches majority, then loads stages with the same term and coordinator
ID.

Expected result: split starts.

### 2. One Planned Stage Is Down During Startup

For a 3 stage topology, if two stages accept and one is unreachable, quorum is
still reached.

Expected result: the coordinator may continue. The later load can still fail if
the missing stage is required for the concrete topology.

### 3. Too Many Planned Stages Are Down

For a 3 stage topology, if only one stage accepts, quorum is not reached.

Expected result: the split is not loaded. The node remains in standby/retry
behavior and can try again after peer changes or retry ticks.

```mermaid
flowchart LR
    C["Coordinator"]
    A["Stage A accepts"]
    B["Stage B down"]
    D["Stage C down"]
    Q{"1/3 accepts >= 2?"}
    Stop["Do not load split"]

    C --> A
    C -. "unreachable" .-> B
    C -. "unreachable" .-> D
    A --> Q
    Q -- "no" --> Stop
```

### 4. Coordinator Disappears After Split Is Running

The stages do not elect a new coordinator by themselves. Other mesh nodes
observe peer/status changes through the runtime layer, plan a replacement split,
and attempt a newer coordinator claim.

Expected result: a reachable node can become coordinator by claiming a newer
term from a majority of the planned replacement stages.

### 5. Old Coordinator Comes Back

If the old coordinator tries to load or stop using an older term, stages reject
the stale request once they have accepted a newer claim.

Expected result: the old coordinator cannot corrupt the newer split.

```mermaid
flowchart TD
    Old["Old coordinator term 10 rejoins"]
    Stage["Stage has accepted term 11"]
    Load["Old LoadStage or StopStage term 10"]
    Reject["Reject stale request"]

    Old --> Load
    Load --> Stage
    Stage --> Reject
```

### 6. Two Coordinators Race With The Same Term

The first valid claim for a term is accepted. A second claim with the same term
but different topology, coordinator, participant hash, or topology hash is
rejected as a conflicting same-term claim.

Expected result: same-term split brain is fenced at the stage.

### 7. Two Coordinators Race With Different Terms

The higher term wins at each stage. Accepting the higher term supersedes the
older claim and fences stale runtime work.

Expected result: convergence on the newer term for stages that receive it.
The coordinator still needs majority acceptance before it can load a split.

### 8. Network Partition

A partition means the mesh has split into groups that cannot talk to each
other. The coordinator protocol does not use gossip as consensus. Gossip helps
the runtime notice peer changes, but coordinator ownership is decided by direct
stage-control claims.

Expected result:

- the side that can claim a majority of the planned stages may load
- the side that cannot claim majority stays out
- when the partition heals, stale terms are rejected by stages that accepted a
  newer term

```mermaid
flowchart LR
    subgraph P1["Partition A"]
        C1["Coordinator A"]
        S1["Stage 1"]
        S2["Stage 2"]
    end

    subgraph P2["Partition B"]
        C2["Coordinator B"]
        S3["Stage 3"]
    end

    C1 --> S1
    C1 --> S2
    C1 -. "cannot reach" .-> S3
    C2 --> S3
    C2 -. "cannot reach" .-> S1
    C2 -. "cannot reach" .-> S2

    S1 --> Q1{"A has 2/3"}
    S2 --> Q1
    S3 --> Q2{"B has 1/3"}
    Q1 -->|"quorum"| LoadA["A may load"]
    Q2 -->|"no quorum"| NoLoadB["B must not load"]
```

### 9. Lease Expiry

An expired claim cannot authorize new loads. A coordinator must claim again
with a valid lease before loading fenced stages.

Expected result: old or delayed load messages do not start stages after the
lease window.

### 10. Local Or Legacy Unfenced Load

Loads with term `0` and no coordinator ID bypass the split coordinator fence.

Expected result: non-split stage usage and tests that do not participate in
split coordination still work.

## What This Is Not

This is not Raft. There is no replicated log, no committed command sequence,
and no long-lived cluster membership stored in this crate. The runtime only
needs a fencing token for split ownership:

- majority claim before load
- monotonic term replacement
- stale request rejection
- lease expiry

That is enough to prevent old coordinators from continuing to mutate a split
after a newer coordinator has taken ownership, without turning every stage into
a consensus node.
