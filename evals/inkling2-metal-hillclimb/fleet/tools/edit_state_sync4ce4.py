#!/usr/bin/python3
"""Item 0 SYNC bullet of the push of 2026-12-12T00:09:07Z (tip 4ce4c56b). Usage: edit_state_sync4ce4.py [--write]"""
import sys, time, shutil
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
A = '   - SYNC (pushed; tip `365f1230` at 21:52:39Z - HEARTBEAT SUCCESSION fleet-watch-33 `74365f09` -> fleet-watch-34 `6e526006` (Part B 21:50:31Z;'
assert src.count(A) == 1, src.count(A)
NEW = (
    '   - SYNC (pushed; tip `4ce4c56b` at 00:09:07Z Dec 12 - HEARTBEAT SUCCESSION fleet-watch-34 `6e526006` -> fleet-watch-35 `fb7ca0dd` (Part B\n'
    '     00:08:23Z Dec 12; ledger line 181; gbrain #1518): the succession records, `tools/mk_hb35.py`, `tools/patch_status_pass5_0004.py`, the patched\n'
    '     `tools/status_pass5.py`, `tools/edit_state_hb35.py`, `tools/edit_state_hb34b.py`, `tools/edit_state_sync365f.py`, the state file edits and the pass\n'
    '     lines after 21:52Z Dec 11 left by that push; main `299e68ca` (it was `e8013579` at the last push - moved by others, not by this work; the CI it\n'
    '     triggers is not monitored); ONE job in flight: `job_yay05byk7p911yc` (Round 34 c2), RUNNING since 2026-12-11T23:35:15Z on macstudio-4f19n3; NOT yet on\n'
    '     the branch: this bullet, ledger lines 182 and later, and the pass line of this pass; the 34 and 35 prompt files are not carried (recovery-src/heartbeat\n'
    '     files are not copied by the refresh).\n')
out = src.replace(A, NEW + A)
assert '\t' not in out
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-sync4ce4-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    open(P, 'w', encoding='utf-8').write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    print('dry run - nothing written')
