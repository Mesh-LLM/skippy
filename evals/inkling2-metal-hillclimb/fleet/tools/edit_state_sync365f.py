#!/usr/bin/python3
"""Item 0 SYNC bullet of the push of 21:52:39Z (tip 365f1230). Usage: edit_state_sync365f.py [--write]"""
import sys, time, shutil
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
A = '   - SYNC (pushed; tip `7433b26e` at 21:05:21Z - ROUND 36 ROUND ZERO:'
assert src.count(A) == 1, src.count(A)
NEW = (
    '   - SYNC (pushed; tip `365f1230` at 21:52:39Z - HEARTBEAT SUCCESSION fleet-watch-33 `74365f09` -> fleet-watch-34 `6e526006` (Part B 21:50:31Z;\n'
    '     ledger lines 178-180): the succession records, `tools/mk_hb34.py`, `tools/verify_hb.py`, `tools/edit_state_hb34.py`, the patched\n'
    '     `tools/status_pass5.py`, the state file edits and ledger line 178 left by the 21:05Z push; main `e8013579` unchanged; ONE job in flight:\n'
    '     `job_yay05byk7p911yc` (Round 34 c2), still queued at 21:45Z; ledger line 180; NOT yet on the branch: this bullet, ledger line 180 and the pass\n'
    '     line of this pass.\n')
out = src.replace(A, NEW + A)
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-sync365f-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    open(P, 'w', encoding='utf-8').write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('dry run - nothing written')
