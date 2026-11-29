# PR #233 Coder c256 performance environment addendum

Registered before the balanced Coder c256 retest on 2026-11-29. The decision
rules, workload, model, source, native bundle, request IDs, arm order, thermal
guards, and cache settings in `SCHEDULER_PERFORMANCE_PROTOCOL_V3.json` (SHA-256
`2c058a3b3f68509ebafac9246d47488671b33b1d1d4bab76fa6dc56ef7d14d6c`)
remain the gates. This addendum changes only the inherited soft open file limit
from 256 to 1024 **for every arm** of the two Coder halves. The hard limit is
unlimited. Each job exports the before, hard, and after limits for audit.

The original Coder half and two diagnostic repeats each stopped at 247/256
completed requests with the same nine connection failures. A diagnostic-only
first-cell run measured a soft limit of 256, raised it to 1024, and completed
256/256 fixed 512-input/32-output requests with full Metal, caches off, and
nominal thermals. Its artifact audit is SHA-256
`a5d8f14d35025ffe46d3211904d9f251fbd15d97d1a02996d2accc66862965d2`.
The preceding listen-queue diagnostic saw a maximum of 13 queued connections
in 1,000 samples against a reported limit of 128; its sample has no timestamps
and cannot exclude a transient between samples. Both diagnostics are excluded
from performance estimates.

The sealed retest specs are
`performance-only-v3-coder-fd1024-h0.spec.json` (SHA-256
`deb6c5aa57b5ae7a42e674fd86143c878a0e97c3bb25d0b3eb430aa4d38f8b4b`)
and `performance-only-v3-coder-fd1024-h1.spec.json` (SHA-256
`f532325306a7508392ffb8a0eaf0db101a975d97b63e4249c10c157fb2650fdb`).
They differ from the original halves only in the uniform limit prelude and job
metadata. No comparative timing result is asserted by this addendum. The three
failed first cells remain failed evidence.

## Thermal controlled replacement registered before its first run

The first balanced half `job_wh5e6eqr9f9a759` completed the Skippy cell,
then hit thermal pressure level 1 during vanilla separate slots. Its
same-spec rerun `job_z02pkxdf82j82sa` completed Skippy and vanilla separate
slots, then hit level 1 during vanilla unified. Both halves are excluded;
their audits have SHA-256
`b0aa9b6c0017a65150d9007d3d615324b3cec2f21f2f4740ff86810144c41d1e`
and `b2d8fda5cf5bda8e8bd0e28f7eed85884666ddd0a043ffd0e4cc1a18b811b2ee`.
Their before-cell readings were nominal, so the original 120-second cooldown
did not prevent heat accumulating across cells.

The replacement uses a **600-second cooldown before every cell**, keeps the
nominal thermal guard throughout each benchmark, and partitions the same eight
registered rounds into jobs `[0]`, `[1]`, `[2,3]`, `[4,5]`, `[6,7]`. Each arm
still starts a fresh server process and receives the same 256 fixed prompts
in the original round order. Every arm inherits soft open-file limit 1024.
Only the host runner's accepted round groups and cooldown are changed; the
model, product, native bundle, workload, request IDs, backend/cache settings,
paired statistics, and 2% margins are unchanged. No timing from a partially
completed or thermally invalid job will be admitted.

The five local sealed specs, in round order, have SHA-256:

| Rounds | Spec SHA-256 |
| --- | --- |
| `[0]` | `59015a9d69af7f7d9b1e0071de36ebc8c7645cbd36190190c47ded82242ccb79` |
| `[1]` | `5e0320745235d08406d7e190a916bf99cd7cd30f5ffb37424f45c2fb19b23771` |
| `[2,3]` | `ace4b87cee68a59cbae181f5753ec1a1954adfe61af9914308f0b5d9e1c99045` |
| `[4,5]` | `c07e6bf2755385de6bd9edf413b06d5b34b6d5c60e80abbd2053faf75baf2439` |
| `[6,7]` | `77225f78f682b76d5b9659ddcd4b4d30755389b29ea6ed993f0b53c120dc4886` |

## Single-round replacement registered after the grouped thermal failure

Rounds 0 and 1 each passed an independent four-arm, 1,024-request audit.
The `[2,3]` job `job_v89ft7tbn0fcta1` reached thermal pressure level 1
during round 3's final Skippy cell and failed. Round 2's four completed
cells passed a diagnostic audit, but the rule above excludes timing from a
partially completed job. **Neither round 2 nor round 3 from that job is
admitted to the performance table.** The failed report and all partial
evidence remain archived; diagnostic audit SHA-256 is
`a3f24f0def1df9e4c77adf6c9903b31b1e93838dfa9fe3fb353576d755e74794`.

Before any replacement result, the remaining registered rounds `[2]` through
`[7]` are sealed as six standalone four-arm jobs. Each keeps the registered
arm order for its round, 256 identical fixed requests per arm, 600-second
cooldown before every cell, soft open-file limit 1024 for every arm, fresh
processes, full Metal, F16 KV, caches off, and the same source, model,
native bundle, host, thermal guard, paired statistic, and 2% margins. The
only change from the five-group plan is job partitioning to avoid heat
accumulating across two rounds. Prior grouped specs remain immutable and
are superseded for rounds 4–7 without submission. No partial timing is
admitted and no failed job is silently retried.

The six local replacement specs were sealed before their first submission:

| Round | Spec SHA-256 |
| --- | --- |
| `[2]` | `d34a824602ab1017c7f254388e2c3ad4a54a203ea9e70c63677bdc919c112924` |
| `[3]` | `c48e856547fec4793a42bf1e2f5c5b9e0ede7cd1680ef72d6a1b7a23e6b19d4b` |
| `[4]` | `28b1964729ad08e0f461e6c5d101890378aa130771ae77b843ad3117daf385c2` |
| `[5]` | `8e4633122b6c990e3164dd5f3e70a9bc0257816f6d6b378fb0cbba6d6e2ce870` |
| `[6]` | `f8f91e3b125392ad0acb64360c82464f8697b6e02345e258a66d251021ec905e` |
| `[7]` | `842b6e4de99dd1fa816eedf30ee5b125e51209ea2cb4c96bb942a3c6f427e6b7` |
