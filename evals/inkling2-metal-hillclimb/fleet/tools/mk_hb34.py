#!/usr/bin/python3
"""mk_hb34.py - build the fleet-watch-34 prompt from the VERIFIED fleet-watch-33 file (asserted replacements only).

usage: mk_hb34.py [--write]
The in-flight paragraph is brought up to date for ONE job (the Round 34 c2 profile job): the Round 36 round-zero job ENDED
2026-12-11T20:40:11Z, is INVALID by V4 and the M1 Ultra is NOT MEASURABLE under the rule as written (the climb stopped). The pass order
loses its r0 close-out step (replaced by a one-line report), its status step names tools/status_pass5.py, and the heartbeat step names
fleet-watch-34 / its successor fleet-watch-35.
The 'as written' time is the real write time. The file is created once (O_EXCL, mode 600) under recovery-src/.
"""
import hashlib
import json
import os
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-33-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-34-prompt.txt'
SCH = os.path.expanduser('~/.paseo/schedules/74365f09.json')
write = '--write' in sys.argv
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

src = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(src.encode()).hexdigest() == '09575b35b27cf45570772fb0b4c0b2556a76586fb930c1b069757fd6fb5a3813', 'the 33 file as verified'
assert src.endswith('\n') and '\t' not in src and '\\' not in src
sch = json.load(open(SCH))
assert (sch.get('prompt') or '') == src[:-1] and len(sch['runs']) >= 8 and sch.get('status') == 'active', 'the 33 schedule as verified (8 runs or more)'

out = src
n = 0


def rep(a, b):
    """Replace an anchor that occurs once (asserted on the original and on the evolving text)."""
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:80])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:80])
    out = out.replace(a, b)
    n += 1


def between(a, b, new):
    """Replace the text from a start marker (inclusive) to an end marker (exclusive); both must occur once, a before b."""
    global out, n
    assert src.count(a) == 1 and src.count(b) == 1, ('marker count in the source', src.count(a), src.count(b), a[:60], b[:60])
    assert out.count(a) == 1 and out.count(b) == 1, ('marker count in the evolving text', out.count(a), out.count(b), a[:60], b[:60])
    i, j = out.index(a), out.index(b)
    assert i < j, 'the start marker must precede the end marker'
    out = out[:i] + new + out[j:]
    n += 1


# [1] the title line
rep('(fleet-watch-33, TWO jobs in flight: Round 36 - the M1 Ultra no-speculation climb M1U-NS, its round-zero job; Round 34',
    '(fleet-watch-34, ONE job in flight: Round 36 - the M1 Ultra no-speculation climb M1U-NS, STOPPED 2026-12-11T20:54:50Z (its round-zero '
    'job INVALID by V4; the M1 Ultra NOT MEASURABLE under the rule as written; flag (10)); Round 34')
rep("the target of both climbs is +50 % on each device's round zero; Round 35",
    "the target is +50 % on the M3 Ultra's round zero (55.044 tok/s); Round 35")

# [2] the operator-request paragraph: the M1 Ultra's climb is history
rep('The 100 tok/s number of the earlier answer is NO LONGER a stopping condition.',
    'The 100 tok/s number of the earlier answer is NO LONGER a stopping condition. The M1 Ultra\'s climb M1U-NS was STOPPED at '
    '2026-12-11T20:54:50Z before it had a round zero: the M1 Ultra is NOT MEASURABLE under the rule as written (Round 36 round zero; '
    'state file item 12; flag (10)).')

# [3] the in-flight paragraph
rep('In flight (as written 2026-12-11T19:31:12Z; the state file is authoritative): TWO lab jobs.',
    'In flight (as written ' + NOW + '; the state file is authoritative): ONE lab job (the Round 36 round-zero job has ENDED and is decided - see (C)).')
between('(C) ROUND 36 - the M1 Ultra no-speculation climb M1U-NS (operator word 18:42Z;',
        '(B) ROUND 35 - the M1 Ultra row of PR #404 - is CLOSED',
        '(C) ROUND 36 - the M1 Ultra no-speculation climb M1U-NS - STOPPED 2026-12-11T20:54:50Z (Part B; ledger line 177; state file item 12; trail '
        'record/decision-trail-m1ultra-nospec.tsv): its round-zero job `job_spv190m41ewarjz` (name skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497; ran '
        '19:03:08Z-20:40:11Z on macstudio-2l0352; a NULL A/B - one binary, twelve repetitions after a ten-minute sustained warm-up) is INVALID by V4 - '
        "every arm's spread is above 12 % (13.1 / 13.5 / 13.7 / 17.6 %); the job itself did not fail, so there is NO re-run; rule (b): the state lines of "
        "the lowest runs show no cause a procedure can avoid -> the M1 Ultra is NOT MEASURABLE under the rule as written; no round zero is fixed and "
        'round c1 is NOT registered. NOTHING IS SUBMITTED FOR IT without the operator\'s word - flag (10): (1) a quiet node and a NEW round zero under '
        'the same rule, (2) another rule for this node, (3) the M1 Ultra left out of the climb; never save, reduce, export or re-run for it again (its '
        'result file record/results/m1uns-r0-m1ultra-0695fccd2497.json and its MLflow run exist - never export it again); a reading of it is never copied '
        "into PR #404's M1 Ultra row. ")
rep('still queued at the 19:25Z read - 257 minutes', 'still queued at the 21:45Z read - 397 minutes')
rep('(lab view 19:25Z, read-only; inferred)', '(lab view 21:45Z, read-only; inferred)')

# [4] the CLOSED paragraph and the flags
rep('record only on the no-speculation target), round 30.',
    'record only on the no-speculation target), round 30, round 36 (the M1 Ultra climb: STOPPED 2026-12-11T20:54:50Z - its round-zero job is INVALID '
    "by V4 and the M1 Ultra is NOT MEASURABLE under the rule as written; nothing further without the operator's word - flag (10)).")
rep("the recurring dip on macstudio-2l0352 (Round 36's round-zero job records the node's state to read its cause);",
    "the recurring dip on macstudio-2l0352 (Round 36's round-zero job recorded the node's state before and after every run: the load limit does not "
    'predict a slow run and the node is shared - INFERRED; no cause a procedure can avoid was found);')
rep('the flag does not gate a profile round.',
    'the flag does not gate a profile round. (10) NEW 2026-12-11T20:54Z: the M1 Ultra NOT MEASURABLE under the rule as written for the climb (Round '
    '36): the round-zero job is INVALID by V4 though the job itself did not fail; options: (1) a quiet node and a NEW round zero under the same rule, '
    '(2) another rule for this node, (3) the M1 Ultra left out of the climb; until the word: nothing is submitted for the M1 Ultra; the M3 Ultra climb '
    'is not affected.')

# [5] the pass order
between('(2) A job that has NOT ended is noted with its status only (tools/status_pass4.py', '(3) When the r0 job ENDS',
        '(2) A job that has NOT ended is noted with its status only (tools/status_pass5.py <status file> <lab view> <pass line> <pass note> --write '
        "--hb <the id of THIS schedule> builds the state file's in-flight paragraph, the pass line and the note from the data; it refuses when c2 has "
        'left the active list). If the job has NOT ended: append the pass note (step 7), reply briefly with its status (round 36 and round 35 in one '
        'line each) and end the pass - never wait for a job in a sleep loop. ')
between('(3) When the r0 job ENDS', '(4) When the c2 job ENDS',
        '(3) Round 36 is STOPPED (state file item 12): there is NO r0 job left to read - its round-zero job ended 2026-12-11T20:40:11Z and is decided '
        '(INVALID by V4; the M1 Ultra NOT MEASURABLE under the rule as written); never save, reduce, export, re-run or submit for it again; a pass '
        'reports it in one line (flag (10)). ')
rep('the STATE line of m3uns_profile.py (or m3uns_report.py), the baseline and the target',   # the verified file says m3uns here
    'the STATE line of m3uns_profile.py, the baseline and the target')

# [6] the heartbeat step
rep('THIS schedule is fleet-watch-33 (created at the 8th run of fleet-watch-32 `63e33f28`, which is deleted once this one is verified; the state '
    'file is authoritative); its successor (fleet-watch-34, a NEW name;',
    'THIS schedule is fleet-watch-34 (created at the 8th run of fleet-watch-33 `74365f09`, which is deleted once this one is verified; the state '
    'file is authoritative); its successor (fleet-watch-35, a NEW name;')

# checks
assert '\t' not in out and '\\' not in out and out.endswith('\n')
for gone in ('fleet-watch-32', '63e33f28', 'status_pass4.py', 'TWO jobs', 'TWO lab jobs', '19:25Z', 'TWO in-flight jobs'):
    assert gone not in out, ('a stale text survived', gone)
assert out.count('flag (10)') >= 4 and out.count('status_pass5.py') == 1 and out.count('fleet-watch-35') == 1
assert out.count('fleet-watch-34') == 2, out.count('fleet-watch-34')
print('replacements', n, '| chars', len(src), '->', len(out), '| sha256', hashlib.sha256(out.encode()).hexdigest())
print('fleet-watch-34 occurrences: the title and the heartbeat step; fleet-watch-33 survives as the predecessor name:',
      out.count('fleet-watch-33'))
if write:
    if os.path.exists(OUT):
        raise SystemExit('refusing to overwrite ' + OUT)
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN', OUT, 'at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    open('/tmp/dir1/hb34.preview.txt', 'w', encoding='utf-8').write(out)
    print('dry run - nothing written; preview /tmp/dir1/hb34.preview.txt')
