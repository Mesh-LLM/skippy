#!/usr/bin/python3
"""status_pass3.py - a STATUS ONLY pass while the c2 profile job stays queued (fleet-watch-32 era, 63e33f28); the lab picture is WRITTEN from the data.

usage: status_pass3.py <status-HHMM.txt> <pass-line-HHMM.txt> <pass-note-HHMM.txt> [--write]
The base texts are the newest pass-line-/pass-note-HHMM.txt files in /tmp/dir1 (never this pass's outputs). Every replacement is asserted.
"""
import json
import os
import re
import sys
import textwrap
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
D0 = '/tmp/dir1'
S = D + '/RECOVERY-STATE.md'
C2 = 'job_yay05byk7p911yc'
NODE = 'macstudio-4f19n3'
SID = '63e33f28'
WAVE = ['job_bwt8yakjjhd41te', 'job_kyr32k0nxaqevjp', 'job_03ch138cmv6e0r5']   # the other workstream's jobs that were queued ahead of c2
args = [a for a in sys.argv[1:] if not a.startswith('--')]
write = '--write' in sys.argv
assert len(args) == 3, __doc__
status_path, line_out, note_out = [os.path.abspath(a) for a in args]
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
hm = now[11:16] + 'Z'


def rep(text, old, new):
    assert text.count(old) == 1, ('replacement count', text.count(old), old[:80])
    return text.replace(old, new)


def sub1(text, pat, new, flags=0):
    ms = list(re.finditer(pat, text, flags))
    assert len(ms) == 1, ('regex count', len(ms), pat[:60])
    return text[:ms[0].start()] + new + text[ms[0].end():]


def slc(text, start, stop, new):
    assert text.count(start) == 1, ('slice start', text.count(start), start[:60])
    i = text.index(start)
    j = text.index(stop, i) + len(stop)
    return text[:i] + new + text[j:]


# 1. the status file
rows = [l.split() for l in open(status_path).read().strip().split('\n') if l.strip()]
assert len(rows) == 80, len(rows)
c = {}
for r in rows:
    c[r[1]] = c.get(r[1], 0) + 1
assert sorted(set(r[1] for r in rows if r[0] == C2)) == ['queued'], 'c2 is no longer queued - this script is not for that case'
assert c.get('queued') == 1 and c.get('succeeded') == 79, c
read = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(status_path).st_mtime))
rhm = read[11:16] + 'Z'
t = lambda x: time.mktime(time.strptime(x, '%Y-%m-%dT%H:%M:%SZ'))   # noqa: E731
mins = int((t(read) - t('2026-12-11T15:08:10Z')) // 60)
counts = ', '.join('%s %s' % (v, k) for k, v in sorted(c.items()))

# 2. the lab view (read-only; parsed, never printed raw)
cands = sorted(((os.stat(D0 + '/' + f).st_mtime, D0 + '/' + f) for f in os.listdir(D0) if re.fullmatch(r'labview-[0-9]{4}\.json', f)))
lv_path = cands[-1][1]
assert time.time() - cands[-1][0] < 900, 'the newest lab view is older than 15 minutes'
js = json.load(open(lv_path)).get('jobs') or []
lv_time = time.strftime('%H:%M', time.gmtime(os.stat(lv_path).st_mtime)) + 'Z'
n_act = len(js)
n_run = sum(1 for j in js if j.get('status') == 'running')
n_q = sum(1 for j in js if j.get('status') == 'queued')
byid = {j.get('id'): j for j in js}
mine = byid[C2]
on_node = sorted((j for j in js if j.get('machine') == NODE), key=lambda j: j.get('created_at') or '')
node_running = [j for j in on_node if j.get('status') == 'running']
node_queued = [j for j in on_node if j.get('status') == 'queued']
wave_ahead = [w for w in WAVE if w in byid and byid[w].get('status') == 'queued' and not byid[w].get('machine')
              and (byid[w].get('created_at') or '') < (mine.get('created_at') or '')]
other_ahead = [j['id'] for j in js if j.get('status') == 'queued' and not j.get('machine') and j.get('kind') == 'job'
               and j['id'] not in WAVE and (j.get('created_at') or '') < (mine.get('created_at') or '')]
gone = [w for w in WAVE if w not in byid]
print('lab view %s: active %d (%d running, %d queued) | on the node: %s | of the wave-stack jobs: queued ahead %s, not in the active list (ended) %s | other queued without a node: %d' % (
    lv_time, n_act, n_run, n_q, [(j['id'], j['status'], (j.get('started_at') or '')[11:16]) for j in on_node], wave_ahead, gone, len(other_ahead)))
assert all(j['id'] in WAVE or j['id'] == C2 for j in on_node), 'an unexpected job is on the node: hand-written update needed'

# 3. the sentences
if node_running:
    nr = len(node_running)
    part1 = ('on %s now runs another workstream\'s job %s (%s)' % (NODE, node_running[0]['id'], 'since ' + (node_running[0].get('started_at') or '')[11:16] + 'Z') if nr == 1
             else 'on %s now run %d jobs (%s)' % (NODE, nr, ', '.join(j['id'] for j in node_running)))
else:
    part1 = '%s shows no running job in this view' % NODE
if wave_ahead:
    part2 = '%d more job%s of that workstream (%s) %s queued AHEAD of c2 at the same priority' % (
        len(wave_ahead), '' if len(wave_ahead) == 1 else 's', ', '.join('`%s`' % w for w in wave_ahead), 'is' if len(wave_ahead) == 1 else 'are')
else:
    part2 = 'NO job of that workstream is queued ahead of c2 any more'
if gone:
    part2 += ' (%s %s left the active list)' % (', '.join('`%s`' % g for g in gone), 'has' if len(gone) == 1 else 'have')
concl = 'so the start of c2 is not near - INFERRED' if (node_running or wave_ahead or node_queued) else 'so c2 is next in this node\'s queue and its start should be near - INFERRED'
others = ('' if not other_ahead else '; %d other queued job%s without a node, created earlier (hwprobe jobs for other nodes - not on this node\'s queue)' % (len(other_ahead), '' if len(other_ahead) == 1 else 's'))
sent = '%s; %s; none touched%s; %s).' % (part1, part2, others, concl)
short = '%s; %s' % (
    ('the node is held by another workstream\'s running job %s' % node_running[0]['id']) if node_running else 'the node shows no running job in this view',
    ('%d of its jobs %s queued ahead of c2' % (len(wave_ahead), 'is' if len(wave_ahead) == 1 else 'are')) if wave_ahead else 'none of its jobs is queued ahead of c2 any more')

# 4. the schedule (selected keys only)
sch = json.load(open(os.path.expanduser('~/.paseo/schedules/%s.json' % SID)))
runs = [(r['scheduledFor'][11:16], r['status']) for r in sch['runs']]
nruns = len(runs)
assert runs[-1][1] == 'running' and 1 <= nruns < 8, runs
assert sch.get('maxRuns') == 14 and len(sch.get('prompt') or '') == 16622 and sch.get('status') == 'active'
assert (sch.get('target') or {}).get('agentId') == '7e5e6443-9613-475f-9c82-2a5b40706a9f'
nxt = sch['nextRunAt'][11:16] + 'Z'
exp = sch['expiresAt'][:10] + 'T' + sch['expiresAt'][11:19] + 'Z'

# 5. the base texts: the newest pass-line / pass-note files that are not this pass's outputs
bl = sorted(((os.stat(D0 + '/' + f).st_mtime, D0 + '/' + f) for f in os.listdir(D0)
             if re.fullmatch(r'pass-line-[0-9]{4}\.txt', f) and os.path.abspath(D0 + '/' + f) != line_out))
bn = sorted(((os.stat(D0 + '/' + f).st_mtime, D0 + '/' + f) for f in os.listdir(D0)
             if re.fullmatch(r'pass-note-[0-9]{4}\.txt', f) and os.path.abspath(D0 + '/' + f) != note_out))
line = open(bl[-1][1], encoding='utf-8').read().rstrip('\n')
note = open(bn[-1][1], encoding='utf-8').read().rstrip('\n')
print('bases:', os.path.basename(bl[-1][1]), os.path.basename(bn[-1][1]))
line = sub1(line, r'read 2026-12-11T[0-9:]+Z: 80 jobs, [0-9a-z, ]+UNKNOWN', 'read %s: 80 jobs, %s, 0 UNKNOWN' % (read, counts))
line = sub1(line, r'since 15:08:10Z - [0-9]+ minutes at the read', 'since 15:08:10Z - %d minutes at the read' % mins)
line = slc(line, 'read-only lab view at ', '- INFERRED).',
           'read-only lab view at %s: %s; the lab lists %d active jobs at the %s view (%d running, %d queued); %s).' % (lv_time, sent[:-2].rsplit('; ' + concl, 1)[0], n_act, lv_time, n_run, n_q, concl))
line = slc(line, 'HEARTBEAT: ONE - ', 'never the fires).',
           'HEARTBEAT: ONE - `63e33f28` fleet-watch-32: %d of 14 runs used at %s (%s), next fire %s, expiring %s; its successor fleet-watch-33 (a NEW name) is due at the 8th RUN at the latest by the tenth (count the runs in the schedule file, never the fires).'
           % (nruns, hm, ', '.join(x for x, _ in runs), nxt, exp))
assert note.count('read-only; none touched)') == 1, ('note stop marker', note.count('read-only; none touched)'))
note = slc(note, 'still queued at ', 'read-only; none touched)', 'still queued at %s (%s - lab view %s, read-only; none touched)' % (rhm, short, lv_time))
note = sub1(note, r'[0-9]+ of 14 runs used at [0-9:]+Z; next fire [0-9:]+Z;', '%d of 14 runs used at %s; next fire %s;' % (nruns, hm, nxt))
for x in (line, note):
    assert '\t' not in x and '\n' not in x
print('pass line %d chars; note %d chars; read %s; c2 queued %d minutes; runs %d; next fire %s' % (len(line), len(note), read, mins, nruns, nxt))
print('SENTENCE:', sent)

# 6. the state file: the 'In flight (read ...)' time and the whole queued clause
s = open(S, encoding='utf-8').read()
ms = list(re.finditer(r'In flight \(read [^;]*; status only, never a wait\): ONE job', s))
assert len(ms) == 1
mq = list(re.finditer(r'STILL QUEUED at .*?once started - inferred from c1;', s, re.S))
assert len(mq) == 1 and s.count('STILL QUEUED at ') == 1, len(mq)
print('state: in-flight read time %s -> %s' % (re.search(r'In flight \(read ([^;]*);', s).group(1), read))
clause = textwrap.fill('STILL QUEUED at %s, %d minutes: at the read-only lab view of %s %s; about 40 minutes once started - inferred from c1;'
                       % (rhm, mins, lv_time, sent[:-2]), width=150, break_long_words=False, break_on_hyphens=False)
assert '\t' not in clause
if write:
    s2 = s[:ms[0].start()] + 'In flight (read %s; status only, never a wait): ONE job' % read + s[ms[0].end():]
    mq = list(re.finditer(r'STILL QUEUED at .*?once started - inferred from c1;', s2, re.S))
    assert len(mq) == 1
    s2 = s2[:mq[0].start()] + clause + s2[mq[0].end():]
    assert s2.count('## 5. Jobs (state read ') == 1 and '\t' not in s2
    assert s2.rstrip('\n').split('\n')[-1].startswith('- 20')
    open(S, 'w', encoding='utf-8').write(s2)
    assert open(S, encoding='utf-8').read() == s2
    for p, x in ((line_out, line), (note_out, note)):
        with open(p, 'x', encoding='utf-8') as f:
            f.write(x + '\n')
    print('WRITTEN: state file (clause %d lines) + %s + %s' % (clause.count('\n') + 1, os.path.basename(line_out), os.path.basename(note_out)))
