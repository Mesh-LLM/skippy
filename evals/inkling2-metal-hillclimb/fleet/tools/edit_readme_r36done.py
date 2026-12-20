#!/usr/bin/env python3
"""README Round 36 section: the round-zero result (INVALID by V4 -> rule (b) -> NOT MEASURABLE; the climb stopped) and the tool fix.

Usage: edit_readme_r36done.py [--write]      (without --write: dry run)
Edits the README of the review-branch worktree in place (it is carried by the next record refresh).
"""
import sys

P = '/Users/jdumay/skippy-fleet-hillclimb/sync-main/evals/inkling2-metal-hillclimb/fleet/README.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
out = src


def rep(a, b):
    global out
    assert src.count(a) == 1, ('anchor count', src.count(a), a[:90])
    assert out.count(a) == 1, ('evolving count', out.count(a), a[:90])
    out = out.replace(a, b)


rep('## Round 36 (registered 2026-12-11T18:56:16Z; the round-zero job submitted 2026-12-11T19:02:54Z; in flight): the M1 Ultra no-speculation climb, M1U-NS',
    '## Round 36 (registered 2026-12-11T18:56:16Z; the round-zero job submitted 2026-12-11T19:02:54Z, ended 2026-12-11T20:40:11Z and is INVALID by V4 - the M1 Ultra\n'
    'NOT MEASURABLE under the rule as written; the climb stopped 2026-12-11T20:54:50Z, pending the operator\'s word): the M1 Ultra no-speculation climb, M1U-NS')

JOB = ('- The job: `job_spv190m41ewarjz`, `skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497`, running on `macstudio-2l0352` since\n'
       '  2026-12-11T19:03:08Z (about 100 minutes once started - inferred). The result file, once read: `record/results/m1uns-r0-m1ultra-0695fccd2497.json`.')
RESULT = '''- Result (measured; Part B "Round 36 round zero: INVALID by spread - the M1 Ultra is NOT MEASURABLE under the rule as written; the climb
  stops pending the operator's word", written 2026-12-11T20:54:50Z; ledger line 177): the job `job_spv190m41ewarjz`
  (`skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497`) ran 19:03:08Z-20:40:11Z on `macstudio-2l0352` (ab rc=0, no failed arm) and is
  INVALID by V4: every arm's spread is above 12 %. Result file: `record/results/m1uns-r0-m1ultra-0695fccd2497.json`; job log:
  `job-logs/job_spv190m41ewarjz.log`.

  | arm (12 runs) | mean tok/s | spread (max-min)/mean |
  |---|---|---|
  | old-d7 | 41.329 | 13.1 % |
  | new-null-d7 | 42.814 | 13.5 % |
  | new-null-d0 | 22.437 | 13.7 % |
  | old-d0 | 21.815 | 17.6 % |

  Null pairs (new arm over old arm - 1): depth 0 mean +3.015 %, standard error 1.478 %, from -4.414 % to +13.913 %, 9 of 12 above
  zero; depth 7 mean +3.658 %, standard error 1.145 %, from -4.699 % to +8.259 %, 10 of 12. V3: the settle is clean (1502 s) and no
  thermal limit was recorded; the end 1-min load was 1.73 against the limit 1.5. V1 holds: one binary (the log's `new server` line
  names the `old server` path).
- The decision, by the rule as written: the job itself did not fail, so it gets no re-run (the registered re-run is for a failed job).
  Rule (b) then applies: the state lines of the five lowest runs were read. Each of them started on a 1-min load of 1.10 or less and
  the three runs that started at or above 1.5 read high, so the load limit does not predict a slow run. The node is shared -
  WindowServer is in 95 of the 96 top-3 lists, with a virtual machine and the lab's agents - and a burst inside the roughly
  nine-second decode cannot be seen by snapshots taken before and after a run (inferred). No cause a procedure can avoid was found,
  so the M1 Ultra is reported NOT MEASURABLE under the rule as written and the climb stops, pending the operator's word: round zero
  is not fixed, no procedure was adopted, round c1 is not registered, nothing was submitted. The check was not relaxed. The
  operator's options, flagged and not acted on: a quiet node and a new round zero under the same rule; another rule for this node;
  or the M1 Ultra left out of the climb.
- A defect of the reading tool, found on this job and disclosed: the stored result file keeps one false V1 item ("the new server IS
  the old server") and null server fields - its patterns stopped a server path at a space and the lab node's path contains one. The
  tool was fixed after the reading (the patterns take a path with a space; its STATE text now offers a re-run only for a failed job);
  the corrected reading of the same log is in Part B. The result file and its MLflow run (logged once) were not rewritten: the
  metrics do not depend on the server fields.'''
rep(JOB, RESULT)

rep('`m1uns_report.py` (reads the round-zero job log: the rule as written).',
    '`m1uns_report.py` (reads the round-zero job log: the rule as written; fixed after the job - server paths with a space, the re-run offered\nonly for a failed job).')

assert out != src
print('lines', len(src.split('\n')), '->', len(out.split('\n')), '| bytes', len(src), '->', len(out))
if WRITE:
    with open(P, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN', P)
else:
    print('dry run - nothing written')
