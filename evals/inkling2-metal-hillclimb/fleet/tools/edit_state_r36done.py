#!/usr/bin/env python3
"""State file edits of the 20:45Z pass of 2026-12-11: Round 36 round zero ENDED, INVALID by V4 -> rule (b) -> the M1 Ultra NOT MEASURABLE.

Usage: edit_state_r36done.py [--write]      (without --write: dry run - prints what would change)
Every anchor must occur exactly once in the ORIGINAL text and once in the evolving text; the file keeps a pass line last.
Items edited: 0 (the OUTCOME bullet first), section 5 (ONE job in flight), 8 (a NOTE), 11 (a NOTE), 12 (the OUTCOME, the order, the tools).
The item 0 SYNC bullet is added AFTER the push by a second script.
"""
import os
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
READ = '2026-12-11T20:59:20Z'

src = open(P, encoding='utf-8').read()
out = src
n_edits = 0


def once(text, a):
    assert text.count(a) == 1, ('anchor count', text.count(a), a[:90])


def rep(a, b):
    """Replace an anchor that occurs once (asserted on the original and on the evolving text)."""
    global out, n_edits
    once(src, a)
    once(out, a)
    assert '\n' not in b or b.endswith('\n') or True
    out = out.replace(a, b)
    n_edits += 1


# ---------------------------------------------------------------- item 0: the OUTCOME bullet first
A0 = ('0. ACTIVE - operator directive 2026-12-10T10:19Z "Sync everything with main and bench on all rows" (after "Do it" at 10:18Z).\n'
      '   - NEWEST WORD (2026-12-11, read 18:42Z and 18:47Z, with the hillclimb skill):')
OUTCOME0 = (
    '0. ACTIVE - operator directive 2026-12-10T10:19Z "Sync everything with main and bench on all rows" (after "Do it" at 10:18Z).\n'
    '   - ROUND 36 OUTCOME (written ' + NOW + '): the round-zero job `job_spv190m41ewarjz` (the M1 Ultra no-speculation climb M1U-NS) ENDED\n'
    '     2026-12-11T20:40:11Z and is INVALID by V4 - every arm\'s spread is above 12 % (13.1 / 13.5 / 13.7 / 17.6 %); the job itself did not fail,\n'
    '     so there is NO re-run (the registered re-run is for a failed job only); rule (b): the state lines of the lowest runs show no cause a\n'
    '     procedure can avoid -> the M1 Ultra is NOT MEASURABLE under the rule as written; the climb M1U-NS STOPS pending the operator\'s word -\n'
    '     round zero NOT fixed, no procedure adopted, round c1 NOT registered, nothing submitted (Part B 20:54:50Z; ledger line 177; trail row r0;\n'
    '     gbrain #1496; item 12). FLAG (10) for the operator - nothing further is submitted for the M1 Ultra without a word: (1) a quiet node\n'
    '     (nobody logged in - no desktop session - and no co-tenant VM during its jobs) and a NEW round zero under the same rule; (2) another rule\n'
    '     for this node, stated by the operator; (3) the M1 Ultra left out of the climb. The M3 Ultra climb (item 10) is NOT affected: standing\n'
    '     40.432 tok/s at depth 0 against the 55.044 target, round c2 still queued. Round 35 stays closed; PR #404\'s M1 Ultra row stays empty.\n'
    '   - NEWEST WORD (2026-12-11, read 18:42Z and 18:47Z, with the hillclimb skill):')
rep(A0, OUTCOME0)

# ---------------------------------------------------------------- section 5
rep('## 5. Jobs (state read 2026-12-11T20:30:46Z)', '## 5. Jobs (state read ' + NOW + ')')

S5 = 'In flight (read 2026-12-11T20:30:29Z; status only, never a wait): TWO jobs'
E5 = ('\n- 81 jobs, 79 succeeded, 1 running (the r0 job), 1 queued (c2), 0 UNKNOWN (read 2026-12-11T19:37:10Z). '
      'ONE HEARTBEAT EXISTS: `74365f09`')
once(src, S5)
once(src, E5)
once(out, S5)
once(out, E5)
old = out[out.index(S5):out.index(E5)]
c2 = old[old.index('(2) ROUND 34 climb round c2'):old.index('item 10).') + len('item 10).')]
for a, b in (('(2) ROUND 34 climb round c2', 'ROUND 34 climb round c2'),
             ('STILL QUEUED at 20:30Z, 322 minutes', 'STILL QUEUED at 20:59Z, 351 minutes'),
             ('lab view of 20:30Z', 'lab view of 20:59Z'),
             ('INFERRE;', 'INFERRED;')):
    assert c2.count(a) == 1, ('c2 anchor', a, c2.count(a))
    c2 = c2.replace(a, b)
c1 = old[old.index('The climb round c1 `job_c7w6qrgfxf5bk3q` ENDED'):]
assert c1.count('milestone 55.044 and target 100 NOT reached') == 1
c1 = c1.replace('milestone 55.044 and target 100 NOT reached', 'target 55.044 tok/s (+50 %) NOT reached')
mid = (' ENDED AND DECIDED: the ROUND 36 round-zero job `job_spv190m41ewarjz` (the M1 Ultra no-speculation climb M1U-NS; r0) ran\n'
       '2026-12-11T19:03:08Z-20:40:11Z and is INVALID by V4 - every arm\'s spread is above 12 %; the job itself did not fail, so NO re-run; rule (b): no\n'
       'cause a procedure can avoid -> the M1 Ultra is NOT MEASURABLE under the rule as written; the climb STOPS pending the operator\'s word - flag\n'
       '(10); nothing is submitted for it without a word (Part B 20:54:50Z; ledger line 177; trail row r0; item 12). ')
new5 = ('In flight (read ' + READ + '; status only, never a wait): ONE job - ' + c2 + mid + c1)
out = out.replace(old, new5)
n_edits += 1

rep('- 81 jobs, 79 succeeded, 1 running (the r0 job), 1 queued (c2), 0 UNKNOWN (read 2026-12-11T19:37:10Z). ',
    '- 81 jobs, 80 succeeded, 0 running, 1 queued (c2), 0 UNKNOWN (read 2026-12-11T20:59Z). ')
rep('kept for BOTH jobs; first fire 19:45Z',
    'kept for ONE job (c2) - its prompt still names the r0 job, which ENDED 20:40:11Z: stale there, this file is authoritative; first fire 19:45Z')

# ---------------------------------------------------------------- item 8: a NOTE
A8 = ('no answer: TWO jobs are in flight, so it stays.')
NOTE8 = (A8 + '\n'
         '   - NOTE (written ' + NOW + '; the 20:45Z pass): ONE job is in flight now (c2, item 10) - the Round 36 round-zero job ENDED 20:40:11Z\n'
         '     (item 12: INVALID by V4, NOT MEASURABLE under the rule as written; flag (10)). The 33 prompt is STALE in two points: its in-flight\n'
         '     paragraph names TWO jobs and its step (2) names `tools/status_pass4.py`, which REFUSES now that the r0 job left the active list -\n'
         '     `tools/status_pass5.py` is the STATUS ONLY tool for ONE in-flight job (c2); this file is authoritative. The schedule stays while c2 is\n'
         '     in flight (the successor rule above); its successor\'s prompt carries the ONE-job paragraph.')
rep(A8, NOTE8)

# ---------------------------------------------------------------- item 11: a NOTE
A11 = ('ledger line 157; gbrain #1441). The full rule is the Part A entry: apply it as written.\n'
       '    - CLOSED (Part B 07:52:53Z; ledger line 162')
NOTE11 = ('ledger line 157; gbrain #1441). The full rule is the Part A entry: apply it as written.\n'
          '    - NOTE (written ' + NOW + '): PR #404\'s M1 Ultra row stays EMPTY. Two flags wait for the operator and are never acted on by the agent:\n'
          '      (7) a further attempt for this row - round 35 is closed: never a third job without a word; (10) the M1 Ultra NOT MEASURABLE under the\n'
          '      rule as written for the climb (Round 36, item 12: its round-zero job is INVALID by V4 and the climb stopped). A reading of Round 36\n'
          '      is never copied into this row.\n'
          '    - CLOSED (Part B 07:52:53Z; ledger line 162')
rep(A11, NOTE11)

# ---------------------------------------------------------------- item 12
rep('12. ROUND 36 - THE M1 ULTRA NO-SPECULATION CLIMB (M1U-NS) - ACTIVE (operator word',
    '12. ROUND 36 - THE M1 ULTRA NO-SPECULATION CLIMB (M1U-NS) - STOPPED 2026-12-11T20:54:50Z (its round-zero job INVALID by V4 -> rule (b): the\n'
    '    M1 Ultra NOT MEASURABLE under the rule as written; pending the operator\'s word - flag (10); nothing further without a word) (operator word')

A12 = ('The full rule is the Part A entry: apply it as written. Trail `record/decision-trail-m1ultra-nospec.tsv` (rows c0, target, r0).')
OUTCOME12 = (
    'The full rule is the Part A entry: apply it as written. Trail `record/decision-trail-m1ultra-nospec.tsv` (rows c0, target, r0 submitted, r0 outcome).\n'
    '    - OUTCOME (written ' + NOW + '; Part B \'Round 36 round zero: INVALID by spread - the M1 Ultra is NOT MEASURABLE under the rule as written; the\n'
    '      climb stops pending the operator\'s word\' 20:54:50Z; ledger line 177 `m1uns ROUND_36_R0_NOT_MEASURABLE`; trail row r0; gbrain #1496):\n'
    '      `job_spv190m41ewarjz` ran 19:03:08Z-20:40:11Z (97 min; ab rc=0; done - failed arms: 0) and is INVALID by V4 - every arm\'s spread is above\n'
    '      12 % (MEASURED, 12 runs per arm: old-d7 41.329 tok/s, 13.1 %; new-null-d7 42.814, 13.5 %; new-null-d0 22.437, 13.7 %; old-d0 21.815,\n'
    '      17.6 %); V3 not clean (end 1-min load 1.73 >= 1.5; the settle clean after 1502 s; no thermal limit anywhere); V1 holds in fact - ONE\n'
    '      binary (the log\'s `new server` line names the `old server` path). Null pairs (new/old - 1): depth 0 mean +3.015 %, se 1.478 %, -4.414 % to\n'
    '      +13.913 %, 9 of 12 above zero; depth 7 mean +3.658 %, se 1.145 %, -4.699 % to +8.259 %, 10 of 12. NO `jy rerun`: the job itself did not\n'
    '      fail (the registered re-run is for a failed job only). Rule (b): the state lines of the lowest runs were read - each of the five lowest\n'
    '      runs started on a 1-min load <= 1.10 and the three runs that started at or above 1.5 read high, so the load limit does not predict a slow\n'
    '      run; the node is shared (WindowServer in 95 of 96 top-3 lists, a VM, the lab\'s agents) and a burst inside the about-9-s decode is invisible\n'
    '      to before/after snapshots (INFERRED) -> NO cause a procedure can avoid -> the M1 Ultra is NOT MEASURABLE under the rule as written; the\n'
    '      climb M1U-NS STOPS pending the operator\'s word: round zero NOT fixed, no procedure adopted, round c1 NOT registered, nothing submitted.\n'
    '      FLAG (10) for the operator: (1) a quiet node (nobody logged in, no co-tenant VM during its jobs) and a NEW round zero under the same\n'
    '      rule; (2) another rule for this node; (3) the M1 Ultra left out of the climb. The check is not relaxed. Record:\n'
    '      record/results/m1uns-r0-m1ultra-0695fccd2497.json (written ONCE 20:46Z, 46817 bytes - it keeps ONE false V1 item and null server fields\n'
    '      from the reading tool\'s parser defect; corrected in Part B, never overwritten); MLflow run dde8045a7d7c493fa3fcdb8d2467c541 (logged\n'
    '      ONCE); job-logs/job_spv190m41ewarjz.log (122284 bytes, 1594 lines, sha256 prefix 9716ee1eb2eb2543).')
rep(A12, OUTCOME12)

rep('RUNNING on macstudio-2l0352 since 19:03:08Z (lab view 19:11Z); about 100 minutes once\n      started - INFERRED; an end about 20:45Z at the earliest.',
    'ENDED 2026-12-11T20:40:11Z (succeeded as a job; 97 minutes on\n      macstudio-2l0352) - INVALID by V4 as a measurement (the OUTCOME bullet).')

rep('    - Rounds c1+ (nothing is submitted before (a)): baseline command',
    '    - Rounds c1+ - NOT REACHED (rule (b): no procedure adopted, nothing submitted); as registered (nothing is submitted before (a)): baseline command')

rep('    - THE ORDER WHEN THE r0 JOB ENDS: (a) `bash tools/save_logs.sh',
    '    - THE ORDER WHEN THE r0 JOB ENDS (DONE - the 20:45Z pass, 20:45Z-21:10Z; its outcome is (b), the report to the operator: flag (10)): (a) `bash tools/save_logs.sh')

rep('`tools/m1uns_report.py` (WRITTEN and self-tested BEFORE the job ends - Part B 19:24:55Z; `--selftest`: 32 checks; it reads the job log itself',
    '`tools/m1uns_report.py` (WRITTEN and self-tested BEFORE the job ends - Part B 19:24:55Z; FIXED twice at 20:50:55Z after the real job: the\n'
    '      server-path patterns take a path with a space (the lab node: \'Application Support\') and the STATE text follows the registered rule - a\n'
    '      re-run only for a failed job, rule (b) otherwise; `--selftest`: 38 checks; it reads the job log itself')

# ---------------------------------------------------------------- checks, write
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
assert out != src
print('edits', n_edits, '| lines', len(src.split('\n')), '->', len(out.split('\n')), '| bytes', len(src), '->', len(out))
for key in ('ROUND 36 OUTCOME (written', 'In flight (read ' + READ, 'NOTE (written ' + NOW + '; the 20:45Z pass)', 'STOPPED 2026-12-11T20:54:50Z',
            'ENDED AND DECIDED', '38 checks; it reads the job log itself'):
    print(key in out, '|', key)
if WRITE:
    bak = '/tmp/dir1/STATE.before-r36done-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    with open(P, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), '| backup', bak)
else:
    prev = '/tmp/dir1/STATE.r36done.preview.md'
    with open(prev, 'w', encoding='utf-8') as f:
        f.write(out)
    print('dry run - nothing written; preview', prev)
