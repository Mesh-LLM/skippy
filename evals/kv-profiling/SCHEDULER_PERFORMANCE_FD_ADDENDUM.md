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
