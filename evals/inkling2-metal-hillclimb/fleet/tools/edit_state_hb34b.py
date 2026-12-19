#!/usr/bin/python3
"""edit_state_hb34b.py - phase b of the succession: the real deletion time of fleet-watch-33 `74365f09` (deleted 2026-12-11 about 21:53Z).

Usage: edit_state_hb34b.py [--write]      (without --write: dry run)
Item 8: the predecessor's sub-bullet becomes a DELETED bullet; the NOTE gets the time (with the time of this clause); section 5: the bullet's wording.
"""
import shutil
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
WRITE = '--write' in sys.argv
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
src = open(P, encoding='utf-8').read()
out = src


def rep(a, b):
    global out
    assert src.count(a) == 1, ('anchor count', src.count(a), a[:90])
    assert out.count(a) == 1, ('evolving count', out.count(a), a[:90])
    out = out.replace(a, b)


rep("   - The predecessor's paragraph, as written at its succession: `74365f09` fleet-watch-33 \"fleet-watch-33 (Round 36 r0 on the M1 Ultra and Round 34 c2 in flight;",
    "   - DELETED: `74365f09` fleet-watch-33 - `paseo delete_heartbeat` at about 21:53Z as the LAST step of the 21:45Z pass, only after the successor was\n"
    "     verified (the call returned success; the file confirmed gone from `~/.paseo/schedules/` at 21:53:38Z; `6e526006` is then the ONLY active\n"
    "     schedule - the files 894d39eb.json and 4cf83a56.json are old completed schedules, never deleted). EIGHT runs 19:45Z-21:45Z: six STATUS ONLY\n"
    "     passes, the 20:45Z pass that read the Round 36 round zero, the 21:45Z succession pass; the 21:00Z fire was never registered. Its paragraph, as\n"
    "     written at its succession: `74365f09` fleet-watch-33 \"fleet-watch-33 (Round 36 r0 on the M1 Ultra and Round 34 c2 in flight;")
rep('The predecessor `74365f09` is deleted as\n     the last step of the 21:45Z pass (the real time is written into its bullet by a second edit)',
    'The predecessor `74365f09` was deleted as\n     the last step of the 21:45Z pass (about 21:53Z; this clause added at ' + NOW + '; its bullet is above)')
rep('which is deleted as the last step\nof the 21:45Z pass - the real time is in item 8)',
    'deleted at about 21:53Z as the last step of\nthe 21:45Z pass, only after the verification - file confirmed gone 21:53:38Z)')
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
assert '\t' not in out
print('lines', len(src.split('\n')), '->', len(out.split('\n')))
if WRITE:
    bak = '/tmp/dir1/STATE.before-hb34b-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    with open(P, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), '| backup', bak)
else:
    print('dry run - nothing written')
