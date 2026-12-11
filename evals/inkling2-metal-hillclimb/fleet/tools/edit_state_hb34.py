#!/usr/bin/python3
"""edit_state_hb34.py - state file edits of the heartbeat succession fleet-watch-33 `74365f09` -> fleet-watch-34 `6e526006` (phase a).

Usage: edit_state_hb34.py [--write]      (without --write: dry run)
Item 8: a new first paragraph for fleet-watch-34 (the 33 paragraph becomes its sub-bullet) and a NOTE replacing the 21:02:59Z one;
section 5: the 'ONE HEARTBEAT EXISTS' bullet for fleet-watch-34. Every anchor must occur exactly once; the file keeps a pass line last.
The deletion time of `74365f09` is written by a second script AFTER the deletion (phase b).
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


def span(a, b, new):
    """Replace from a (inclusive) through b (inclusive); both must occur once and a must precede b."""
    global out
    for t, name in ((src, 'source'), (out, 'evolving')):
        assert t.count(a) == 1 and t.count(b) == 1, ('span anchor count in the ' + name, t.count(a), t.count(b), a[:70], b[:70])
    i, j = out.index(a), out.index(b)
    assert i < j, 'the start anchor must precede the end anchor'
    out = out[:i] + new + out[j + len(b):]


# 1. item 8: the new first paragraph; the 33 paragraph becomes a sub-bullet
A8 = '8. Heartbeat: ONE - `74365f09` fleet-watch-33 "fleet-watch-33 (Round 36 r0 on the M1 Ultra and Round 34 c2 in flight;'
NEW8 = (
    '8. Heartbeat: ONE - `6e526006` fleet-watch-34 "fleet-watch-34 (Round 34 c2 on the M3 Ultra in flight; target +50 % = 55.044 tok/s at depth 0; c1 KEPT,\n'
    '   standing 40.432; Round 36 stopped - the M1 Ultra NOT MEASURABLE under the rule as written; round 35 closed)", created 2026-12-11T21:49:43Z AT the 8th run of\n'
    '   its predecessor `74365f09` fleet-watch-33 - the registered threshold (at its 8th run at the latest by its 10th; Part B 21:50:31Z; ledger line 179;\n'
    '   gbrain #1498) - for ONE in-flight job: the climb round c2 (item 10). Cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-12T03:49:43Z (6.000 h after\n'
    '   creation); first fire 22:00Z. Its prompt is `recovery-src/heartbeat-fleet-watch-34-prompt.txt` (20114 chars, 20116 bytes, sha256\n'
    '   0f107a96d4d2fb3de9bef17164a89cfdeaa2465fff360954935a0b9de0e7b011; built by `tools/mk_hb34.py` from the VERIFIED 33 file by fourteen asserted replacements:\n'
    '   ONE job, the Round 36 outcome as (C), the pass order with `tools/status_pass5.py`, flag (10), the heartbeat step). CREATED THROUGH THE PASEO CLI -\n'
    '   `paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name ... --max-runs 14 --expires-in 6h --json "$(cat <the file>)"` (the binary under\n'
    '   /Applications/Paseo.app; its "this agent" is the environment\'s agent id, checked against the target agent before the call): the shell read the prompt\n'
    '   from the file, so the typing slip of the previous succession cannot recur. Verified 21:49:50Z (`tools/verify_hb.py 6e526006 <file> <agent> 74365f09`,\n'
    '   read AFTER the creation time): the stored prompt equals the file minus the trailing newline (20113 chars, sha256\n'
    '   19905cd446ae6ed93c96cfedd05c4099f8b7b922b293eb58403243ed4f0657b4); EVERY check of the template holds (id, active, maxRuns 14, runs 0, the target agent,\n'
    '   the cadence, the expiry 6.000 h after creation, the predecessor\'s eight runs). The successor is `fleet-watch-35` (a NEW name; its prompt written to\n'
    '   recovery-src/ first - `tools/mk_hb35.py` from the verified 34 file - with the in-flight paragraph brought up to date), created at 8 of its 14 runs at\n'
    '   the latest by the tenth: count the `runs` in `~/.paseo/schedules/6e526006.json`, never the fires; create it through the paseo CLI with the prompt read\n'
    '   from the file, verify with `tools/verify_hb.py`, then delete the old one ONLY once the successor is verified - as the last step of a pass. When no lab\n'
    '   job is in flight and nothing is due, create no successor and delete it (operator directive 20:05Z, \'Stop checking if there\'s nothing going on.\'). A pass\n'
    '   that reads the 33 prompt text (a queued fire of `74365f09` may still arrive as a message) is served by THIS schedule\'s order - never act on its\n'
    '   heartbeat step as written; this file is authoritative.\n'
    '   - The predecessor\'s paragraph, as written at its succession: `74365f09` fleet-watch-33 "fleet-watch-33 (Round 36 r0 on the M1 Ultra and Round 34 c2 in flight;')
rep(A8, NEW8)

# 2. item 8: the NOTE
span('   - NOTE (written 2026-12-11T21:02:59Z; the 20:45Z pass): ONE job is in flight now (c2, item 10) - the Round 36 round-zero job ENDED 20:40:11Z',
     "in flight (the successor rule above); its successor's prompt carries the ONE-job paragraph.",
     '   - NOTE (written ' + NOW + '; replaces the 21:02:59Z one): the succession is DONE - `6e526006` fleet-watch-34 is THE schedule and its prompt names\n'
     '     ONE in-flight job (c2, item 10) and the Round 36 outcome (item 12: NOT MEASURABLE; flag (10)); `tools/status_pass5.py` is its status step. The\n'
     '     long prompt stays: a shorter one that defers to this file is flag (8), waiting for the operator\'s word. The predecessor `74365f09` is deleted as\n'
     '     the last step of the 21:45Z pass (the real time is written into its bullet by a second edit); a queued fire of the 33 text may still arrive as a\n'
     '     message - it is served by THIS schedule\'s order.')

# 3. section 5: the ONE HEARTBEAT EXISTS bullet
span('ONE HEARTBEAT EXISTS: `74365f09`',
     'prompt file is recovery-src/heartbeat-fleet-watch-33-prompt.txt; this file is authoritative).',
     'ONE HEARTBEAT EXISTS: `6e526006`\n'
     'fleet-watch-34 (item 8; created 2026-12-11T21:49:43Z at the 8th run of its predecessor `74365f09` fleet-watch-33, which is deleted as the last step\n'
     'of the 21:45Z pass - the real time is in item 8), kept for ONE job (c2); first fire 22:00Z, expiring 2026-12-12T03:49:43Z; its\n'
     'prompt file is recovery-src/heartbeat-fleet-watch-34-prompt.txt; this file is authoritative).')

last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
assert '\t' not in out
print('lines', len(src.split('\n')), '->', len(out.split('\n')), '| bytes', len(src), '->', len(out))
for key in ('8. Heartbeat: ONE - `6e526006` fleet-watch-34', 'NOTE (written ' + NOW + '; replaces the 21:02:59Z one)', 'ONE HEARTBEAT EXISTS: `6e526006`'):
    assert out.count(key) == 1, key
if WRITE:
    bak = '/tmp/dir1/STATE.before-hb34a-' + time.strftime('%H%M%S', time.gmtime()) + '.md'
    shutil.copy2(P, bak)
    with open(P, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), '| backup', bak)
else:
    open('/tmp/dir1/STATE.hb34a.preview.md', 'w', encoding='utf-8').write(out)
    print('dry run - nothing written; preview /tmp/dir1/STATE.hb34a.preview.md')
