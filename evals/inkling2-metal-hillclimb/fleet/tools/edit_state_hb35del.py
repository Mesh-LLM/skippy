#!/usr/bin/python3
"""edit_state_hb35del.py <delete time> <gone time> [--write]

The state file edits of the heartbeat DELETION (the operator's word "Stop heart beat", 2026-12-12T01:23Z):
`fb7ca0dd` fleet-watch-35 deleted, ~/.paseo/schedules/fb7ca0dd.json confirmed gone; NO schedule exists.
Unique anchors, dry run by default. A backup is kept in /tmp/dir1/STATE.before-hb35del.md before the
first write; the file must keep a pass line last.
"""
import os
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
BAK = '/tmp/dir1/STATE.before-hb35del.md'
args = sys.argv[1:]
write = '--write' in args
pos = [a for a in args if not a.startswith('--')]
assert len(pos) == 2, __doc__
del_t, gone_t = pos
assert del_t.startswith('2026-12-12T') and gone_t.startswith('2026-12-12T'), (del_t, gone_t)

src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:90])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:90])
    out = out.replace(a, b)
    n += 1


# [1] item 8 - the header line becomes NONE, with the deletion paragraph before the history
A1 = '8. Heartbeat: ONE - `fb7ca0dd` fleet-watch-35 "'
B1 = ('8. Heartbeat: NONE - NO schedule exists (the operator\'s word "Stop heart beat" arrived at 2026-12-12T01:23Z; the pass acted on it, no\n'
      '   further work done): `fb7ca0dd` fleet-watch-35 DELETED at ' + del_t + ' (paseo delete_heartbeat returned success; the file\n'
      '   ~/.paseo/schedules/fb7ca0dd.json confirmed GONE at ' + gone_t + '; 3 of its 14 runs used - first 00:15:00.469Z, last 01:15:00.513Z - and\n'
      '   no successor created, nothing was due: no lab job in flight, round c3 not submitted). Its whole history follows; the schedule\n'
      '   itself no longer exists. History: `fb7ca0dd` fleet-watch-35 "')
rep(A1, B1)

# [2] section 5 line: ONE HEARTBEAT EXISTS -> NO HEARTBEAT EXISTS
A2 = ('ONE HEARTBEAT EXISTS: `fb7ca0dd` fleet-watch-35 (item 8; created 2026-12-12T00:03:43Z at the 9th run of its predecessor `6e526006` fleet-watch-34, '
      'which is deleted - file confirmed gone 00:10:07Z Dec 12); it is kept ONLY while a lab job is in flight or an ordered item is due, and what this pass '
      'decided about it is on item 8; its prompt text still says c2 RUNNING - stale since 00:17:09Z; this file is authoritative)')
B2 = ('NO HEARTBEAT EXISTS: `fb7ca0dd` fleet-watch-35 (created 2026-12-12T00:03:43Z, 3 of 14 runs used) was DELETED at ' + del_t + ' on the operator\'s word '
      '"Stop heart beat" (2026-12-12T01:23Z); its file was confirmed gone at ' + gone_t + '; no successor was created - nothing was due (no lab job in flight, '
      'round c3 not submitted) and a new schedule is created only when the next job is submitted (item 8 holds the history)')
rep(A2, B2)

# [3] item 10's c3 bullet: the BUILD STATE at the stop (so the next pass resumes there)
A3 = '4264 GPU dispatches per token (88.8 per layer x 48); local times never count.\n'
B3 = ('4264 GPU dispatches per token (88.8 per layer x 48); local times never count. BUILD STATE at 2026-12-12T01:23Z (the pass of 00:30Z stopped\n'
      '      mid-build; nothing is in flight - no job was submitted): the local diagnostic ran (v1, 00:46-00:47Z); the v2 aggregated patch\n'
      '      (r34-local/nodeprof/dspark-nodeprof.patch) does NOT compile - the FIRST c3 gate run FAILED at the candidate build 01:01:05Z-01:01:37Z\n'
      '      (r34-local/gate-nodeprof/correctness.log; `make[2]: *** [ggml/src/ggml-metal/CMakeFiles/ggml-metal.dir/all] Error 2`; the compiler\n'
      '      error itself has NOT been read - the next step is `grep -n \'error:\' r34-local/gate-nodeprof/out/build-new.log | head`); the c3 harness\n'
      '      (r34-local/gate-nodeprof/run_ab_sync.sh, sha256 1eb3db4b...) and the gate script are written; tools/m3uns_nodeprof.py is written and NOT\n'
      '      yet self-tested; tools/make_m3uns_c3.py and the submit_m3uns.py EXPECT row do NOT exist yet; nothing has been submitted or pushed for c3.\n')
rep(A3, B3)

last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:120]
print('edits:', n, 'lines', len(src.split('\n')), '->', len(out.split('\n')))
if not write:
    print('dry run only (pass --write)')
    sys.exit(0)
os.makedirs('/tmp/dir1', exist_ok=True)
open(BAK, 'w', encoding='utf-8').write(src)
open(P, 'w', encoding='utf-8').write(out)
print('written', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'backup', BAK)
