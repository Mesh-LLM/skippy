#!/usr/bin/python3
"""State file edits of the c2 close-out (Round 34 c2 ENDED and MEASURED; 2026-12-12).

Unique anchors; dry run by default (--write to apply); backup in /tmp/dir1.
Usage: edit_state_c2done.py <read time> [--write]
"""
import sys, os, shutil, textwrap, datetime

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
F = os.path.join(ROOT, 'RECOVERY-STATE.md')
READ = sys.argv[1]
assert READ.startswith('2026-12-12T00:'), READ
WRITE = '--write' in sys.argv

src = open(F).read()
L = src.split('\n')
n0 = len(L)


def one(pred, what):
    hits = [i for i, l in enumerate(L) if pred(l)]
    assert len(hits) == 1, (what, len(hits))
    return hits[0]


# --- A. section 5: the 'In flight' paragraph (c2 part only; the rest of the paragraph stays)
i = one(lambda l: l.startswith('In flight (read 2026-12-12T00:15:34Z; status only, never a wait): ONE job - ROUND 34 climb round c2'), 'para head')
j = one(lambda l: l.startswith('ENDED AND DECIDED: the ROUND 36 round-zero job'), 'para round36')
assert j - i == 7, j - i
NEW5 = (
    'In flight (read {r}; status only, never a wait): NO lab job - ROUND 34 climb round c2, the depth-0 PROFILE job `job_yay05byk7p911yc` '
    '(skippy-inkling2-m3uns-c2-m3ultra-e56817b4c437; queued 2026-12-11T15:08:11Z, started 23:35:15Z on macstudio-4f19n3) ENDED '
    '2026-12-12T00:17:09Z and is MEASURED (V1-V3 clean; a profile, no verdict; the standing number stays 40.432): T = 24.734 ms per token '
    '(40.430 tok/s, six un-instrumented runs, spread 2.126 pct); the serialized GPU execute time per compute E = 29.439 ms under the class '
    'instrumentation = 1.190 x T, so hypothesis c2 HOLDS - the token is GPU-bound. Per compute (MEASURED, instrumented): other 11.971 ms '
    '(40.7 pct; 1112 commands, 5652 nodes, 18 GB/s), matmul 11.881 ms (40.4 pct), recurrent 3.018 ms, attention 1.793 ms, kv_write 0.776 ms; '
    'host outside computes 0.297 ms. Result file record/results/m3uns-c2-m3ultra-e56817b4c437.json (written ONCE 00:31:08Z; MLflow run '
    '629b01780e464eebacb2d4059ff2f38c logged once - never export it again); Part B 2026-12-12T00:33:34Z; trail row c2 measured; ledger line '
    '183; gbrain #1520; item 10). Until the round c3 job is submitted NO lab job is in flight (item 10, the c3 bullet; the heartbeat rule is in '
    'item 8). '
).format(r=READ)
L[i:j] = textwrap.fill(NEW5, width=148).split('\n')

# --- B. section 5: the job-count / heartbeat line
k = one(lambda l: l.startswith('- 81 jobs, 80 succeeded, 1 running (c2, since 2026-12-11T23:35:15Z)'), 'count line')
m = 'prompt file is recovery-src/heartbeat-fleet-watch-34-prompt.txt; this file is authoritative).'
blk = '\n'.join(L[k:k + 5])
assert blk.count(m) == 1, blk.count(m)
rest = blk[blk.index(m) + len(m):]
assert rest.startswith(' ROUND 35 IS CLOSED'), rest[:40]
NEWB = (
    '- 81 jobs, 81 succeeded, 0 running, 0 queued, 0 UNKNOWN (read 2026-12-12T00:30Z). ONE HEARTBEAT EXISTS: `fb7ca0dd` fleet-watch-35 (item 8; '
    'created 2026-12-12T00:03:43Z at the 9th run of its predecessor `6e526006` fleet-watch-34, which is deleted - file confirmed gone '
    '00:10:07Z Dec 12); it is kept ONLY while a lab job is in flight or an ordered item is due, and what this pass decided about it is on item 8; '
    'its prompt text still says c2 RUNNING - stale since 00:17:09Z; this file is authoritative).'
)
L[k:k + 5] = [NEWB + rest]

# --- C. item 10: a new c2 result bullet in front of the history bullet; the history bullet and the order bullet marked
c = one(lambda l: l.startswith('    - c2 - SUBMITTED 2026-12-11T15:08:11Z, STARTED 2026-12-11T23:35:15Z after 507 minutes'), 'c2 bullet')
NEWC = (
    '    - c2 - ENDED 2026-12-12T00:17:09Z and MEASURED (the history and the hypothesis are on the next bullet): job `job_yay05byk7p911yc`, ab rc=0, '
    'failed arms 0, no FATAL; V1 ok, V2 ok (8 items), V3 CLEAN (settle 2032 s after the build, 1-min load 1.49, load at end 1.46, no thermal '
    'warning); the CI job `job_ssvxkyr31a1wwmw` ran on the same node 23:35:12Z-00:25:12Z - never touched. T = 24.734 ms per token = 40.430 tok/s '
    '(six un-instrumented runs 40.226 / 40.163 / 40.399 / 40.372 / 41.022 / 40.401, spread 2.126 pct; c1 read 40.432); E = 29.439 ms serialized '
    'GPU execute per compute over the decode tail (63 computes) = 1.190 x T -> hypothesis c2 HOLDS; K = 11.656 ms encode per compute (host, '
    'overlapped); pipe wake 24.651 ms + since_wake 0.297 ms = wall 24.947 ms. CLASS TABLE per compute (exec ms | share | commands | nodes | '
    'MB | GB/s | encode ms | headroom ms): other 11.971 | 40.664 | 1112 | 5652 | 219.220 | 18.35 | 6.032 | 11.701; matmul 11.881 | 40.358 | 893 | '
    '1073 | 16231.590 | 1366.20 | 3.902 | 0.000; recurrent 3.018 | 10.252 | 286 | 528 | 19.290 | 6.40 | 1.134 | 2.994; attention 1.793 | 6.091 | '
    '48 | 48 | 138.510 | 77.25 | 0.291 | 1.622; kv_write 0.776 | 2.636 | 75 | 96 | 0.410 | 0.50 | 0.297 | 0.775. CAVEATS (INFERRED): the class '
    'instrumentation slows the step (29.2 ms against 24.7 ms), so class times are instrumented times and the un-instrumented split is NOT known; '
    'the matmul byte count is an upper bound, so its floor is not a floor; the class of an op is the backend\'s (patch 0022: attention = FLASH_ATTN_EXT, '
    'masked soft max; recurrent = SSM_CONV / SSM_SCAN / GatedDeltaNet; matmul = MUL_MAT / MUL_MAT_ID; kv_write = copies into and gathers from a '
    'cache; other = EVERYTHING ELSE - norms, rope, element-wise ops, routing, plain copies; views and reshapes are unclassified) - read 2026-12-12T00:38Z. '
    'BOUNDS (INFERRED): a cut of 25 / 50 / 100 pct of a class\'s exec time is worth at most other +13.8 / +31.9 / +93.8 pct, matmul +13.6 / +31.6 / '
    '+92.4, recurrent +3.1 / +6.5 / +13.9, attention +1.8 / +3.8 / +7.8, kv_write +0.8 / +1.6 / +3.2; the target needs +36.1 pct from the standing '
    'number. Record: job-logs/job_yay05byk7p911yc.log (1906 lines, sha256 bf7f020bad49667eb12e4f87a1641f6773b65b96e9d49a7618bd7ad96dc8054b); result '
    'file record/results/m3uns-c2-m3ultra-e56817b4c437.json (written ONCE 00:31:08Z; MLflow run 629b01780e464eebacb2d4059ff2f38c logged ONCE - never '
    'export it again); Part B 2026-12-12T00:33:34Z; trail row c2 measured; ledger line 183; gbrain #1520; the README Round 34 section. The order '
    '(a)-(d) of the c2 bullet below is DONE - never save, read, write or export for c2 again; (e) round c3 follows (its own bullet, written in this '
    'pass); (f) refresh + push is the last step of the pass.'
)
L[c:c] = textwrap.fill(NEWC, width=148, initial_indent='', subsequent_indent='      ').split('\n')
c2 = one(lambda l: l.startswith('    - c2 - SUBMITTED 2026-12-11T15:08:11Z, STARTED 2026-12-11T23:35:15Z after 507 minutes'), 'c2 history')
L[c2] = L[c2].replace('    - c2 - SUBMITTED 2026-12-11T15:08:11Z,', '    - c2 (history: submission, harness, spec; superseded by the bullet above) - SUBMITTED 2026-12-11T15:08:11Z,', 1)
o = one(lambda l: l.startswith('    - THE ORDER WHEN THE c2 JOB ENDS: (a)'), 'order bullet')
L[o] = L[o].replace('    - THE ORDER WHEN THE c2 JOB ENDS: (a)', '    - THE ORDER WHEN THE c2 JOB ENDS (DONE for (a)-(d) at 2026-12-12T00:33Z - never repeat; (e) and (f) are the pass of 00:30Z): (a)', 1)

# --- D. item 8: the first paragraph's 'for ONE in-flight job' wording
d = one(lambda l: l.startswith("8. Heartbeat: ONE - `fb7ca0dd` fleet-watch-35 \""), 'item 8 head')
blk = '\n'.join(L[d:d + 8])
a = ' - for ONE in-flight job: the climb round c2 (item 10), RUNNING since\n   2026-12-11T23:35:15Z. Cron'
assert blk.count(a) == 1, blk.count(a)
b = (' - created for ONE in-flight job: the climb round c2 (item 10), which ENDED 2026-12-12T00:17:09Z and is MEASURED; from then on the schedule\'s '
     'name and prompt text (c2 RUNNING) are STALE - this file is\n   authoritative. Cron')
nb = blk.replace(a, b, 1).split('\n')
L[d:d + 8] = nb

out = '\n'.join(L)
assert out != src
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:40]
print('lines: {} -> {} (A {} lines, C +{} lines, D {} lines)'.format(n0, len(L), j - i, len(textwrap.fill(NEWC, width=148, subsequent_indent='      ').split('\n')), len(nb) - 8))
if WRITE:
    os.makedirs('/tmp/dir1', exist_ok=True)
    bak = '/tmp/dir1/STATE.before-c2done.md'
    if not os.path.exists(bak):
        shutil.copy2(F, bak)
    open(F, 'w').write(out)
    print('WRITTEN at', datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
else:
    print('DRY RUN - nothing written')
