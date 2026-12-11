#!/usr/bin/python3
"""Item 0 SYNC bullet of the push of 21:05:21Z (tip 7433b26e). Usage: edit_state_sync7433.py [--write]"""
import sys, time, shutil
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
A = '   - SYNC (pushed; tip `dc3e52f6` at 19:26:45Z - Round 36 OPENED'
assert src.count(A) == 1, src.count(A)
NEW = (
    '   - SYNC (pushed; tip `7433b26e` at 21:05:21Z - ROUND 36 ROUND ZERO: the M1 Ultra NOT MEASURABLE under the rule as written, the climb M1U-NS stopped\n'
    '     pending the operator\'s word (flag (10)): the Part B entry of 20:54:50Z, ledger lines 176-178, the M1 Ultra trail row r0, the result file\n'
    '     m1uns-r0-m1ultra-0695fccd2497.json with the job log of `job_spv190m41ewarjz`, the fixed reading tool, `tools/status_pass5.py` (ONE in-flight\n'
    '     job), this file\'s items 0/5/8/11/12 and the README\'s Round 36 section; also carried the heartbeat-succession records; main `e8013579`\n'
    '     unchanged; ONE job in flight: `job_yay05byk7p911yc` (Round 34 c2), still queued at 20:59Z; ledger line 178; NOT yet on the branch: this\n'
    '     bullet, ledger line 178 and the pass line of this pass.\n')
out = src.replace(A, NEW + A)
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-sync7433-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    open(P, 'w', encoding='utf-8').write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('dry run - nothing written')
