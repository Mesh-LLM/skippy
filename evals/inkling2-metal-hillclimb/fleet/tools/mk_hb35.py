#!/usr/bin/python3
"""mk_hb35.py - build the fleet-watch-35 prompt from the VERIFIED fleet-watch-34 file (asserted replacements only).

usage: mk_hb35.py <labview.json> [--write]
<labview.json> is the COMPLETE active lab view (`jy jobs --status running,queued --limit 100`): c2 must be RUNNING on its node there.
The in-flight paragraph is brought up to date: c2 STARTED (the 34 prompt still says queued) and shares its node with ONE CI job.
The pass order gains the complete-lab-view rule (the listing is paginated at 25 rows) and the heartbeat step names fleet-watch-35 / fleet-watch-36.
The 'as written' time is the real write time. The file is created once (O_EXCL, mode 600) under recovery-src/.
"""
import calendar
import hashlib
import json
import os
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = D + '/recovery-src/heartbeat-fleet-watch-34-prompt.txt'
OUT = D + '/recovery-src/heartbeat-fleet-watch-35-prompt.txt'
SCH = os.path.expanduser('~/.paseo/schedules/6e526006.json')
C2 = 'job_yay05byk7p911yc'
NODE = 'macstudio-4f19n3'
pos = [a for a in sys.argv[1:] if not a.startswith('--')]
write = '--write' in sys.argv
assert len(pos) == 1, __doc__
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
t = lambda x: calendar.timegm(time.strptime(x[:19], '%Y-%m-%dT%H:%M:%S'))   # noqa: E731  (UTC epoch)

src = open(SRC, encoding='utf-8').read()
assert hashlib.sha256(src.encode()).hexdigest() == '0f107a96d4d2fb3de9bef17164a89cfdeaa2465fff360954935a0b9de0e7b011', 'the 34 file as verified'
assert src.endswith('\n') and '\t' not in src and '\\' not in src
sch = json.load(open(SCH))
assert (sch.get('prompt') or '') == src[:-1] and len(sch['runs']) >= 8 and sch.get('status') == 'active', 'the 34 schedule as verified (8 runs or more)'

# the lab picture every number of the new paragraph is taken from
lv = json.load(open(pos[0]))
js = lv['jobs']
assert not lv.get('next_cursor') and len(js) == (lv.get('total') or len(js)), 'the lab view is not complete (read it with --limit 100)'
byid = {j['id']: j for j in js}
mine = byid[C2]
assert mine['status'] == 'running' and mine.get('machine') == NODE, 'c2 is not running on its node in this view'
co = [j for j in js if j.get('machine') == NODE and j['id'] != C2 and j.get('status') == 'running']
assert len(co) == 1 and co[0].get('kind') == 'ci', 'the co-tenants of the node differ from the expected ONE CI job: {}'.format([j['id'] for j in co])
lead = int(t(mine['started_at']) - t(co[0]['started_at']))
assert 0 <= lead < 60, lead
q = int((t(mine['started_at']) - t('2026-12-11T15:08:10Z')) // 60)
lv_time = time.strftime('%H:%MZ', time.gmtime(os.stat(pos[0]).st_mtime))
ci_name = co[0]['name'].replace(' · ', ' - ')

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
rep('(fleet-watch-34, ONE job in flight: Round 36', '(fleet-watch-35, ONE job in flight: Round 36')

# [2] the in-flight paragraph: the write time, then the c2 status (queued -> running, with the node's co-tenant)
rep('In flight (as written 2026-12-11T21:49:43Z; the state file is authoritative): ONE lab job',
    'In flight (as written ' + NOW + '; the state file is authoritative): ONE lab job')
between('queued 2026-12-11T15:08:11Z - still queued at the 21:45Z read',
        '; jobs of another workstream may be queued or running on the node, never touch any of them',
        'queued 2026-12-11T15:08:11Z - {q} minutes in the node\'s queue - and STARTED {start} on {node}: RUNNING at the 00:00Z read (read-only lab view '
        '{lv}, complete: {nact} active jobs); a CI job of the repository started on the SAME node {lead} seconds before it (`{ci}`, "{cin}") and may run '
        'alongside it - not this campaign\'s, never touched; whether it disturbs the profile is for the reading tool\'s validity lines to say when the job '
        'ends - INFERRED; about 40 minutes once started, inferred from c1, so it may end near 00:15Z'.format(
            q=q, start=mine['started_at'][:19] + 'Z', node=NODE, lv=lv_time, nact=len(js), lead=lead, ci=co[0]['id'], cin=ci_name))

# [3] the pass order: the lab view is paginated - a pass reads it complete
rep('never print a spec\'s env or any key). If the read fails (UNKNOWN entries)',
    'never print a spec\'s env or any key). The lab view that tools/status_pass5.py reads is `jy jobs --status running,queued --limit 100`, saved to a '
    'mode-600 file and parsed, never printed raw: the listing is paginated at 25 rows and the lab has had more active jobs than that since '
    '2026-12-12T00:00Z - the tool refuses a view that is not complete. If the read fails (UNKNOWN entries)')

# [4] the heartbeat step
rep('THIS schedule is fleet-watch-34 (created at the 8th run of fleet-watch-33 `74365f09`, which is deleted once this one is verified; the state '
    'file is authoritative); its successor (fleet-watch-35, a NEW name;',
    'THIS schedule is fleet-watch-35 (created at the 9th run of its predecessor fleet-watch-34 `6e526006` - the registered threshold is its 8th run at '
    'the latest by its 10th; its 8th-run fire was cut off at 23:47Z before this step - and it is deleted once this one is verified; the state file is '
    'authoritative); its successor (fleet-watch-36, a NEW name;')

# checks
assert '\t' not in out and '\\' not in out and out.endswith('\n')
for gone in ('fleet-watch-33', '74365f09', '21:45Z', '397 minutes', 'still queued'):
    assert gone not in out, ('a stale text survived', gone)
assert out.count('fleet-watch-35') == 2 and out.count('fleet-watch-34') == 1, (out.count('fleet-watch-35'), out.count('fleet-watch-34'))
assert out.count('fleet-watch-36') == 1 and out.count('6e526006') == 1 and out.count('--limit 100') == 1
print('replacements', n, '| chars', len(src), '->', len(out), '| sha256', hashlib.sha256(out.encode()).hexdigest())
print('c2 start', mine['started_at'][:19] + 'Z', '| queue minutes', q, '| co-tenant', co[0]['id'], co[0]['started_at'][:19] + 'Z', '| lead s', lead,
      '| view', lv_time, len(js), 'active')
if write:
    if os.path.exists(OUT):
        raise SystemExit('refusing to overwrite ' + OUT)
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(out)
    print('WRITTEN', OUT, 'at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
else:
    open('/tmp/dir1/hb35.preview.txt', 'w', encoding='utf-8').write(out)
    print('dry run - nothing written; preview /tmp/dir1/hb35.preview.txt')
