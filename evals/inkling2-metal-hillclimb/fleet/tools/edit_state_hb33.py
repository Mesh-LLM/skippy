#!/usr/bin/python3
"""edit_state_hb33.py - the item 8 / item 12 edits of the heartbeat succession (dry run by default).

usage: edit_state_hb33.py a [--write]                     phase A: the fleet-watch-33 paragraph, the NOTE bullet, item 12's Tools bullet
       edit_state_hb33.py b <deleted at> <confirmed at> [--write]
                                                         phase B: the old fleet-watch-32 paragraph becomes a DELETED bullet
Every anchor must occur exactly once; the write is read back."""
import sys
import time

P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
BAK = {'a': '/tmp/dir1/STATE.before-hb33a.md', 'b': '/tmp/dir1/STATE.before-hb33b.md'}


def one(src, s, what):
    assert src.count(s) == 1, ('anchor count', what, src.count(s), s[:70])
    return src.index(s)


def cut(src, start, end):
    i = one(src, start, 'start')
    j = one(src, end, 'end')
    j = j + len(end)
    assert i < j, 'order'
    return i, j


PARA = (
    '8. Heartbeat: ONE - `74365f09` fleet-watch-33 "fleet-watch-33 (Round 36 r0 on the M1 Ultra and Round 34 c2 in flight; target +50 % on both devices; '
    'c1 KEPT, standing 40.432 tok/s at\n'
    '   depth 0; round 35 closed, not measured twice)", created 2026-12-11T19:34:52Z AFTER the 9th run of its predecessor - the registered threshold (at '
    'its 8th run at the latest\n'
    '   by its 10th; the Round 36 opening pass began 18:43Z, so the 18:45Z-19:30Z fires of the 32 schedule were registered failed and served nothing; '
    'Part B\n'
    '   19:39:20Z; ledger line 176; gbrain #1495) - for TWO in-flight jobs: the Round 36 round-zero job (item 12, read FIRST) and the climb round c2 '
    '(item 10).\n'
    '   Cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-12T01:35:51Z; first fire 19:45Z. Its prompt is\n'
    '   `recovery-src/heartbeat-fleet-watch-33-prompt.txt` (20837 chars, sha256 '
    '09575b35b27cf45570772fb0b4c0b2556a76586fb930c1b069757fd6fb5a3813; built by\n'
    '   `tools/mk_hb33.py` from the verified 32 file by eighteen asserted replacements; typed from the PRINTED FILE). The first typing (19:34:52Z) '
    'slipped at ONE\n'
    '   character - caught by the verification template 19:34:57Z, before any fire - and the schedule was RENEWED IN PLACE by a same-name call at '
    '19:35:51Z\n'
    '   (updatedAt; creation time and run count unchanged). Verified 19:35:58Z (selected keys only: the stored prompt equals the file minus the trailing '
    'newline,\n'
    '   20836 chars, sha256 dad052d7157d11a6ac0e95e30cfb7a450e1ff18e06cabf3ee037516c992ba36d; cadence; active; maxRuns 14; runs 0; the target agent; '
    'the\n'
    '   predecessor\'s nine runs). ONE template check did not hold, recorded as is: the expiry is 6.016 h after creation (the renewal moved it 59 s '
    'beyond the\n'
    '   template\'s 6.00 +- 0.01 h window) - not re-created for that. A pass that reads the 32 prompt text (a queued fire of `63e33f28` may still '
    'arrive as a\n'
    '   message) is served by THIS schedule\'s order - never act on its heartbeat step as written; this file is authoritative. The successor is '
    '`fleet-watch-34`\n'
    '   (a NEW name; its prompt written to recovery-src/ first with the in-flight paragraph brought up to date), created at 8 of its 14 runs at the '
    'latest by\n'
    '   the tenth: count the `runs` in `~/.paseo/schedules/74365f09.json`, never the fires. Verify via `~/.paseo/schedules/` AFTER the update time, '
    'then delete\n'
    '   an old one ONLY if a second, active fleet-watch schedule exists - as the last step of a pass. When no lab job is in flight and nothing is due, '
    'create no\n'
    '   successor and delete it (operator directive 20:05Z, \'Stop checking if there\'s nothing going on.\'). When the r0 job ENDS, a pass reads item 12 '
    'FIRST,\n'
    '   then c2 (item 10); a new round keeps the heartbeat for its job.'
)

S1 = '8. Heartbeat: ONE - `63e33f28` fleet-watch-32 '
E1 = ("When the c2 job ENDS, this schedule's passes do the reading of\n   item 10 (a new round keeps the heartbeat for its job).")
N0 = '   - NOTE (written 2026-12-11T19:12:48Z): the PROMPT TEXT of fleet-watch-32 predates Round 36'
N1 = 'the order brought up to date (TWO jobs; r0 first; items 12 and 10).'
T0 = '`tools/m1uns_report.py` (TO BE WRITTEN AND SELF-TESTED BEFORE THE JOB ENDS)'
T1 = ('`tools/m1uns_report.py` (WRITTEN and self-tested BEFORE the job ends - Part B 19:24:55Z; `--selftest`: 32 checks; it reads the job log itself\n'
      '      and writes its result file ONCE; the MLflow branch of it is `m1u-null` in `tools/mlflow_export.py`)')


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    write = '--write' in sys.argv
    mode = a[0]
    assert mode in ('a', 'b'), __doc__
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    src = open(P, encoding='utf-8').read()
    n0 = src.count('\n')
    out = src
    if mode == 'a':
        i = one(out, S1, 'S1')
        out = out[:i] + PARA + '\n' + out[i:]
        i, j = cut(out, N0, N1)
        note = ('   - NOTE (written ' + now[:10] + 'T' + now[11:] + '; replaces the 19:12:48Z one): the succession is DONE - `74365f09` fleet-watch-33 is '
                'THE schedule and its prompt names\n'
                '     BOTH in-flight jobs (the r0 job first) and the +50 % target. The long prompt stays: a shorter one that defers to this file is flag '
                '(8), waiting for\n'
                '     the operator\'s word. In the reply to \'See heartbeat\' (18:28Z-18:30Z) the operator was offered to have the heartbeat deleted until c2 '
                'actually starts -\n'
                '     no answer: TWO jobs are in flight, so it stays.')
        out = out[:i] + note + out[j:]
        i = one(out, T0, 'T0')
        out = out[:i] + T1 + out[i + len(T0):]
        assert out.count(S1) == 1 and out.count(PARA) == 1 and out.count(T0) == 0, 'after'
    else:
        t_del, t_conf = a[1], a[2]
        i, j = cut(out, S1, E1)
        dele = ('   - DELETED: `63e33f28` fleet-watch-32 (created 17:17:00Z at the 8th run of fleet-watch-31; prompt '
                '`recovery-src/heartbeat-fleet-watch-32-prompt.txt`,\n'
                '     16625 bytes, sha256 e44bdf07b0f41af05ae09c1692e3742b673d0dc4755b89118604d9a214941403, verified 17:17:07Z; NINE runs 17:30Z-19:30Z: '
                'five served as STATUS ONLY passes\n'
                '     17:30Z-18:30Z, four - 18:45Z, 19:00Z, 19:15Z, 19:30Z - registered failed because their fires arrived while the Round 36 opening '
                'pass ran; its prompt text\n'
                '     predated Round 36 - ONE job, the 100 tok/s target); `paseo delete_heartbeat 63e33f28` at ' + t_del + ' as the last step of the pass '
                'that created fleet-watch-33,\n'
                '     after the successor was verified; the file confirmed gone from `~/.paseo/schedules/` at ' + t_conf + '.')
        out = out[:i] + dele + out[j:]
        assert out.count(S1) == 0 and out.count(PARA) == 1, 'after'
    last = [l for l in out.split('\n') if l.strip()][-1]
    assert last.startswith('- 2026-'), 'the file must keep a pass line last'
    print('mode', mode, '| lines', n0, '->', out.count('\n'), '| chars', len(src), '->', len(out), '| now', now)
    if not write:
        return
    open(BAK[mode], 'w', encoding='utf-8').write(src)
    open(P, 'w', encoding='utf-8').write(out)
    assert open(P, encoding='utf-8').read() == out, 'read-back'
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), '| backup', BAK[mode])


if __name__ == '__main__':
    main()
