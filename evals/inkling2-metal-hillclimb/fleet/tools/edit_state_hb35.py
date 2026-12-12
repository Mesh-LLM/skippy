#!/usr/bin/python3
"""edit_state_hb35.py - the state file edits of the heartbeat succession fleet-watch-34 `6e526006` -> fleet-watch-35 `fb7ca0dd`
(unique anchors; dry run by default).

usage: edit_state_hb35.py a <Part B time> <ledger line> <gbrain id> [--write]
          phase a: item 8 (a new first paragraph; the 34 paragraph goes under a predecessor bullet), the item 8 NOTE, the section 5 line, item 10's c2 bullet
       edit_state_hb35.py b <delete time> <gone time> [--write]
          phase b: the predecessor bullet becomes DELETED (run only after paseo delete_heartbeat and the file check)
A backup of the state file is kept in /tmp/dir1/STATE.before-hb35a.md before the first write; the file must keep a pass line last.
"""
import os
import sys
import textwrap
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
args = sys.argv[1:]
write = '--write' in args
pos = [a for a in args if not a.startswith('--')]
assert pos and pos[0] in ('a', 'b'), __doc__
phase = pos[0]
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    """Replace an anchor that occurs once (asserted on the source and on the evolving text)."""
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:90])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:90])
    out = out.replace(a, b)
    n += 1


def fill(x, indent=''):
    y = textwrap.fill(x, width=140, initial_indent=indent, subsequent_indent=indent or '   ', break_long_words=False, break_on_hyphens=False)
    assert '\t' not in y
    return y


if phase == 'a':
    assert len(pos) == 4, __doc__
    partb, ledger, gbrain = pos[1], pos[2], pos[3]
    assert partb.startswith('2026-12-12T') and ledger.isdigit() and gbrain.isdigit(), (partb, ledger, gbrain)

    # [1] the section 5 line: the job counts and THE schedule
    rep('- 81 jobs, 80 succeeded, 0 running, 1 queued (c2), 0 UNKNOWN (read 2026-12-11T20:59Z). ONE HEARTBEAT EXISTS: `6e526006`',
        '- 81 jobs, 80 succeeded, 1 running (c2, since 2026-12-11T23:35:15Z), 0 queued, 0 UNKNOWN (read 2026-12-12T00:01:10Z). ONE HEARTBEAT EXISTS: `fb7ca0dd`')

    # [2] item 10: the c2 job bullet - the job STARTED
    rep('    - c2 - SUBMITTED 2026-12-11T15:08:11Z: `job_yay05byk7p911yc`',
        '    - c2 - SUBMITTED 2026-12-11T15:08:11Z, STARTED 2026-12-11T23:35:15Z after 507 minutes in the node\'s queue (RUNNING at the 00:00Z read; a CI job of '
        'the repository, `job_ssvxkyr31a1wwmw`, has run on the same node since 23:35:12Z - never touched; whether it disturbs the profile is for the reading '
        'tool\'s validity lines to say - INFERRED): `job_yay05byk7p911yc`')

    # [3] item 8: the new first paragraph; the 34 paragraph goes under a predecessor bullet (verbatim)
    A8 = '8. Heartbeat: ONE - `6e526006` fleet-watch-34 "fleet-watch-34 (Round 34 c2 on the M3 Ultra in flight;'
    B8 = '   - DELETED: `74365f09` fleet-watch-33 - '
    assert src.count(A8) == 1 and src.count(B8) == 1 and out.count(A8) == 1 and out.count(B8) == 1
    i, j = out.index(A8), out.index(B8)
    assert i < j
    old_para = out[i:j]
    assert old_para.endswith('this file is authoritative.\n') and old_para.count('\n') == 19, (old_para[-60:], old_para.count('\n'))
    pre = '8. Heartbeat: ONE - '
    pred = ('   - `6e526006` fleet-watch-34 - TO BE DELETED as the last step of the 00:00Z pass (the successor `fb7ca0dd` is verified). NINE runs '
            '2026-12-11T22:00Z-2026-12-12T00:00Z: seven STATUS ONLY passes (22:00Z-23:30Z) and the 00:00Z succession pass; its 8th-run fire (23:45Z, where the '
            'succession was due) was cut off at 23:47:01Z before it wrote anything. Its paragraph, as written at its succession: ') + old_para[len(pre):]
    NEW8 = (
        '8. Heartbeat: ONE - `fb7ca0dd` fleet-watch-35 "fleet-watch-35 (Round 34 c2 RUNNING on the M3 Ultra since 23:35Z Dec 11; target +50 % = 55.044 tok/s at '
        'depth 0; c1 KEPT, standing 40.432; Round 36 stopped - the M1 Ultra NOT MEASURABLE under the rule as written; round 35 closed)", created '
        '2026-12-12T00:03:43Z AT the 9th run of its predecessor `6e526006` fleet-watch-34 - inside the registered threshold (at its 8th run at the latest by its '
        '10th; the 8th-run fire of 23:45Z was cut off at 23:47:01Z before its heartbeat step and wrote nothing; Part B ' + partb + '; ledger line ' + ledger +
        '; gbrain #' + gbrain + ') - for ONE in-flight job: the climb round c2 (item 10), RUNNING since 2026-12-11T23:35:15Z. Cron `*/15 * * * *` UTC, maxRuns 14, '
        'expiring 2026-12-12T06:03:43Z (6.000 h after creation); first fire 00:15Z. Its prompt is `recovery-src/heartbeat-fleet-watch-35-prompt.txt` (20912 chars, '
        '20914 bytes, sha256 49fb21c27b98265c3395da7d3547fcc3f2d470bac7d5763ebf81c5f20ee7141f; built by `tools/mk_hb35.py` from the VERIFIED 34 file by five asserted '
        'replacements: the title; the in-flight paragraph for c2 RUNNING - 507 minutes in the node\'s queue, started 23:35:15Z, with a CI job of the repository '
        'that started on the same node 3 seconds before it (never touched; whether it disturbs the profile is for the reading tool\'s validity lines - INFERRED); '
        'the pass order\'s step (1) with the complete-lab-view rule - `jy jobs --status running,queued --limit 100`, because the listing is paginated at 25 rows; '
        'the heartbeat step). CREATED THROUGH THE PASEO CLI - `paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name ... --max-runs 14 --expires-in 6h '
        '--json "$(cat <the file>)"` (the binary under /Applications/Paseo.app; its "this agent" is the environment\'s agent id, checked against the target agent '
        'before the call): the shell read the prompt from the file. Verified 00:03:55Z (`tools/verify_hb.py fb7ca0dd <file> <agent> 6e526006`, read AFTER the '
        'creation time): the stored prompt equals the file minus the trailing newline (20911 chars, sha256 '
        '7ac703cdddeaf51c3dde8ef7951c11620d0e54575f06273abfb42f368ce2b305); EVERY check of the template holds (id, active, maxRuns 14, runs 0, the target agent, '
        'the cadence, the expiry 6.000 h after creation, the predecessor\'s nine runs). THE LAB VIEW IS PAGINATED (found 2026-12-12T00:00Z): `jy jobs --status '
        'running,queued` returns 25 rows and a next_cursor when the lab has more active jobs - read it with `--limit 100` into a mode-600 file and parse it, never '
        'print it raw; `tools/status_pass5.py` (patched by `tools/patch_status_pass5_0004.py`) refuses a view that is not complete and names the co-tenants of '
        'c2\'s node. The successor is `fleet-watch-36` (a NEW name; its prompt written to recovery-src/ first - `tools/mk_hb36.py` from the verified 35 file - with '
        'the in-flight paragraph brought up to date), created at 8 of its 14 runs at the latest by the tenth: count the `runs` in '
        '`~/.paseo/schedules/fb7ca0dd.json`, never the fires; create it through the paseo CLI with the prompt read from the file, verify with '
        '`tools/verify_hb.py`, then delete the old one ONLY once the successor is verified - as the last step of a pass. When no lab job is in flight and nothing '
        'is due, create no successor and delete it (operator directive 20:05Z, \'Stop checking if there\'s nothing going on.\'). The predecessor `6e526006` is '
        'deleted as the LAST step of the 00:00Z pass (its time is on its bullet below); a fire of the 34 text that still arrives as a message is served by THIS '
        'schedule\'s order - never act on its heartbeat step as written; this file is authoritative.')
    out = out[:i] + fill(NEW8) + '\n' + pred + out[j:]
    n += 1

    # [4] the item 8 NOTE
    a = ('   - NOTE (written 2026-12-11T21:52:16Z; replaces the 21:02:59Z one): the succession is DONE - `6e526006` fleet-watch-34 is THE schedule')
    assert src.count(a) == 1 and out.count(a) == 1
    i = out.index(a)
    j = out.index('\n   - ', i + len(a))
    cut = out[i:j]
    assert cut.endswith('it is served by THIS schedule\'s order.'), cut[-90:]
    NEWNOTE = (
        '   - NOTE (written ' + NOW + '; replaces the 21:52:16Z one): the succession is DONE - `fb7ca0dd` fleet-watch-35 is THE schedule and its prompt says c2 is '
        'RUNNING (item 10; started 2026-12-11T23:35:15Z, sharing its node with a CI job), the Round 36 outcome (item 12: NOT MEASURABLE; flag (10)) and the '
        'complete-lab-view rule (`jy jobs --status running,queued --limit 100` - the listing is paginated at 25 rows); `tools/status_pass5.py` is its status step. '
        'The long prompt stays: a shorter one that defers to this file is flag (8), waiting for the operator\'s word. The predecessor `6e526006` is deleted as the '
        'last step of the 00:00Z pass (its time is on its bullet); a fire of the 34 text may still arrive as a message - it is served by THIS schedule\'s order.')
    out = out[:i] + fill(NEWNOTE, '   ') + out[j:]
    n += 1
    assert out.count('8. Heartbeat: ONE - `fb7ca0dd` fleet-watch-35') == 1 and out.count('8. Heartbeat: ONE - `6e526006`') == 0
    assert out.count('ONE HEARTBEAT EXISTS: `fb7ca0dd`') == 1 and out.count('ONE HEARTBEAT EXISTS: `6e526006`') == 0
    assert out.count('TO BE DELETED as the last step of the 00:00Z pass') == 1
else:
    assert len(pos) == 3, __doc__
    tdel, tgone = pos[1], pos[2]
    assert tdel.startswith('2026-12-12T') and tgone.startswith('2026-12-12T'), (tdel, tgone)
    rep('   - `6e526006` fleet-watch-34 - TO BE DELETED as the last step of the 00:00Z pass (the successor `fb7ca0dd` is verified).',
        '   - DELETED: `6e526006` fleet-watch-34 - `paseo delete_heartbeat` at ' + tdel + ' as the LAST step of the 00:00Z pass, only after the successor was '
        'verified (the call returned success; the file confirmed gone from `~/.paseo/schedules/` at ' + tgone + '; `fb7ca0dd` is then the ONLY active schedule - '
        'the files 894d39eb.json and 4cf83a56.json are old completed schedules, never deleted).')
    assert 'TO BE DELETED' not in out

assert '\t' not in out
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-'), 'the file must keep a pass line last'
print('phase', phase, '| replacements', n, '| lines', src.count('\n'), '->', out.count('\n'), '| now', NOW)
if write:
    bak = '/tmp/dir1/STATE.before-hb35%s.md' % phase
    if not os.path.exists(bak):
        open(bak, 'w', encoding='utf-8').write(src)
    open(P, 'w', encoding='utf-8').write(out)
    assert open(P, encoding='utf-8').read() == out
    print('WRITTEN', P, 'at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    open('/tmp/dir1/STATE.hb35%s.preview.md' % phase, 'w', encoding='utf-8').write(out)
    print('DRY RUN - nothing written; preview /tmp/dir1/STATE.hb35%s.preview.md' % phase)
