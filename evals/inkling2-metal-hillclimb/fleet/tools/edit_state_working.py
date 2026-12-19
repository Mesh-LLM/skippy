#!/usr/bin/python3
"""Section 5: the WORK IN PROGRESS sentence of the 00:30Z pass (Round 34 c3 preparation).

Usage: edit_state_working.py <now> [--remove]      (dry run unless --write is also given)
--write           insert the sentence (once) with the time <now>
--write --remove  take the sentence out (the pass finished its c3 step)
"""
import sys, os, shutil, datetime
F = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
now = sys.argv[1]
assert now.startswith('2026-12-12T0'), now
WRITE = '--write' in sys.argv
REMOVE = '--remove' in sys.argv
src = open(F).read()
A = 'ENDED AND DECIDED: the ROUND 36 round-zero job'
assert src.count(A) == 1, src.count(A)
MARK = 'WORK IN PROGRESS (the 00:30Z pass, '
if REMOVE:
    i = src.index(MARK)
    j = src.index(A, i)
    assert j - i < 900, j - i
    out = src[:i] + src[j:]
else:
    assert MARK not in src, 'already present'
    NEW = ('WORK IN PROGRESS (the 00:30Z pass, last touched at {n}: it is preparing ROUND 34 climb round c3 - a LOCAL op-level diagnostic of the '
           'kept set first (never a job; local tokens/s never count), then the Part A registration, the build and the submit; the marker file '
           'r34-local/nodeprof/WORKING is touched at each step - a pass that finds the marker YOUNGER than 20 minutes writes NOTHING to the fleet '
           'record, submits nothing and stops; a pass that finds it OLDER takes the work over from this file; never two c3 registrations or submits). ').format(n=now)
    out = src.replace(A, NEW + A, 1)
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), last[:40]
print('lines', len(src.split('\n')), '->', len(out.split('\n')), '| remove' if REMOVE else '| insert')
if WRITE:
    os.makedirs('/tmp/dir1', exist_ok=True)
    if not os.path.exists('/tmp/dir1/STATE.before-working.md'):
        shutil.copy2(F, '/tmp/dir1/STATE.before-working.md')
    open(F, 'w').write(out)
    print('WRITTEN', datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
else:
    print('dry run')
