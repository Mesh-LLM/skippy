#!/usr/bin/python3
"""status_pass5.py - a STATUS ONLY pass while ONE lab job is in flight: the Round 34 c2 profile job (the M3 Ultra climb). The lab
picture is WRITTEN from the data - never from a base text. (Successor of status_pass4.py, which served TWO in-flight jobs until the
Round 36 round-zero job ended 2026-12-11T20:40:11Z and was decided NOT MEASURABLE under the rule as written.)

usage: status_pass5.py <status-HHMM.txt> <labview-HHMM.json> <pass-line-HHMM.txt> <pass-note-HHMM.txt> [--write]
                      [--hb <schedule id>] [--head "<pass log head>"] [--tail "<pass log tail>"] [--para-only]
--para-only: rewrite the state file's 'In flight' paragraph and nothing else (no pass line, no note, no branch-tip check) - for a pass
that pushes the review branch after it and writes its pass note after the push.
The tool REFUSES (nothing written) when the in-flight set is not exactly [c2], or c2 is neither queued nor running: that pass follows
the close-out order of the state file (item 10).
The pass line and the note are generated from the data; --head / --tail replace the STATUS ONLY head / the no-push tail.
The pass-line and pass-note files are opened with mode 'x': a re-run needs NEW file names.
"""
import calendar
import json
import os
import re
import subprocess
import sys
import textwrap
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
S = D + '/RECOVERY-STATE.md'
C2 = 'job_yay05byk7p911yc'
R0 = 'job_spv190m41ewarjz'          # ENDED 2026-12-11T20:40:11Z - decided, closed for this tool
C2_NAME = 'skippy-inkling2-m3uns-c2-m3ultra-e56817b4c437'
R0_NAME = 'skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497'
NODE_C2 = 'macstudio-4f19n3'
AGENT = '7e5e6443-9613-475f-9c82-2a5b40706a9f'
WAVE = ['job_bwt8yakjjhd41te', 'job_kyr32k0nxaqevjp', 'job_03ch138cmv6e0r5']   # the other workstream's jobs that were queued ahead of c2
PREV = {'34': ('74365f09', 8), '35': ('6e526006', 9)}   # the predecessor schedule id and the run it was created at, by fleet-watch number
CLI = ('create it through the paseo CLI - paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name ... --max-runs 14 --expires-in 6h '
       '--json "$(cat <the verified prompt file>)" - so the prompt is read from the file, never typed; then tools/verify_hb.py <id> <file> <agent> <predecessor id>')
argv = sys.argv[1:]
opts = {}
pos = []
i = 0
while i < len(argv):
    if argv[i] in ('--write', '--para-only'):
        opts[argv[i]] = True
    elif argv[i] in ('--hb', '--head', '--tail'):
        opts[argv[i]] = argv[i + 1]
        i += 1
    else:
        pos.append(argv[i])
    i += 1
assert len(pos) == 4, __doc__
status_path, lv_path, line_out, note_out = [os.path.abspath(a) for a in pos]
write = '--write' in opts
para_only = '--para-only' in opts
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
hm = now[11:16] + 'Z'
t = lambda x: calendar.timegm(time.strptime(x[:19], '%Y-%m-%dT%H:%M:%S'))   # noqa: E731  (UTC epoch; time.mktime would read it as local time)
stamp = lambda p: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(p).st_mtime))   # noqa: E731


def sub_block(text, pat, new):
    ms = list(re.finditer(pat, text, re.S))
    assert len(ms) == 1, ('regex count', len(ms), pat[:70])
    return text[:ms[0].start()] + new + text[ms[0].end():]


def fill(x):
    y = textwrap.fill(x, width=150, break_long_words=False, break_on_hyphens=False)
    assert '\t' not in y
    return y


# 1. the status file
rows = [l.split() for l in open(status_path).read().strip().split('\n') if l.strip()]
assert len(rows) >= 81, len(rows)
st = {r[0]: r[1] for r in rows}
c = {}
for r in rows:
    c[r[1]] = c.get(r[1], 0) + 1
live = sorted(k for k, v in st.items() if v != 'succeeded')
assert live == [C2], ('the in-flight set changed: {} - this tool is not for that case'.format(live))
assert st[C2] in ('queued', 'running'), st[C2]
assert st.get(R0) == 'succeeded', ('the Round 36 r0 job is not a closed succeeded job: {} - this tool is not for that case'.format(st.get(R0)))
read = stamp(status_path)
rhm = read[11:16] + 'Z'
counts = ', '.join('{} {}'.format(v, k) for k, v in sorted(c.items()))
mins_c2 = int((t(read) - t('2026-12-11T15:08:10Z')) // 60)

# 2. the lab view (read-only; parsed, never printed raw)
assert time.time() - os.stat(lv_path).st_mtime < 900, 'the lab view is older than 15 minutes'
lj = json.load(open(lv_path))
js = lj.get('jobs') or []
assert not lj.get('next_cursor') and len(js) == (lj.get('total') or len(js)), \
    'the lab view is a truncated page (the listing is paginated at 25 rows): read it with --limit 100'
lv_time = time.strftime('%H:%M', time.gmtime(os.stat(lv_path).st_mtime)) + 'Z'
n_act = len(js)
n_run = sum(1 for j in js if j.get('status') == 'running')
n_q = sum(1 for j in js if j.get('status') == 'queued')
byid = {j.get('id'): j for j in js}
mins_q = (int((t((byid[C2].get('started_at') or '2026-12-11T15:08:10')[:19] + 'Z') - t('2026-12-11T15:08:10Z')) // 60) if C2 in byid else 0)
assert C2 in byid, 'c2 left the active list: this tool is not for that case'
mine = byid[C2]
assert mine.get('status') == st[C2], 'status file and lab view disagree'
assert R0 not in byid, 'the r0 job is in the active list again: this tool is not for that case'

on_node = sorted((j for j in js if j.get('machine') == NODE_C2), key=lambda j: j.get('created_at') or '')
node_running = [j for j in on_node if j.get('status') == 'running' and j['id'] != C2]   # c2 itself is not a co-tenant
if mine.get('status') == 'running':
    assert not [w for w in WAVE if w in byid], 'a job that was queued ahead of c2 is active again while c2 runs - describe it by hand'
wave_ahead = [w for w in WAVE if w in byid and byid[w].get('status') == 'queued' and not byid[w].get('machine')
              and (byid[w].get('created_at') or '') < (mine.get('created_at') or '')]
other_ahead = [j['id'] for j in js if j.get('status') == 'queued' and not j.get('machine') and j.get('kind') == 'job'
               and j['id'] not in WAVE and (j.get('created_at') or '') < (mine.get('created_at') or '')]
gone = [w for w in WAVE if w not in byid]
if mine.get('status') == 'running':
    part1 = ('c2 has the node {} to itself in this view'.format(NODE_C2) if not node_running else
             'c2 SHARES the node {} with {} other running job{}: {}'.format(
                 NODE_C2, len(node_running), '' if len(node_running) == 1 else 's', ', '.join(
                     'the {} `{}` (started {}Z{})'.format(
                         'CI job' if j.get('kind') == 'ci' else 'job', j['id'], (j.get('started_at') or '')[11:16],
                         '' if not j.get('started_at') or not mine.get('started_at') else ', {} seconds {} c2'.format(
                             abs(int(t(j['started_at']) - t(mine['started_at']))), 'before' if t(j['started_at']) < t(mine['started_at']) else 'after'))
                     for j in node_running)))
elif node_running:
    nr = len(node_running)
    part1 = ('on {} now runs another workstream\'s job {} ({})'.format(NODE_C2, node_running[0]['id'], 'since ' + (node_running[0].get('started_at') or '')[11:16] + 'Z') if nr == 1
             else 'on {} now run {} jobs ({})'.format(NODE_C2, nr, ', '.join(j['id'] for j in node_running)))
else:
    part1 = '{} shows no running job in this view'.format(NODE_C2)
if mine.get('status') == 'running':
    part2 = 'the node\'s former holder and every job that was queued ahead of c2 ({}) left the active list'.format(
        ', '.join('`{}`'.format(w) for w in WAVE))
elif wave_ahead:
    part2 = '{} more job{} of that workstream ({}) {} queued AHEAD of c2 at the same priority'.format(
        len(wave_ahead), '' if len(wave_ahead) == 1 else 's', ', '.join('`{}`'.format(w) for w in wave_ahead), 'is' if len(wave_ahead) == 1 else 'are')
else:
    part2 = 'NO job of that workstream is queued ahead of c2 any more'
if gone and mine.get('status') != 'running':
    part2 += ' ({} {} left the active list)'.format(', '.join('`{}`'.format(g) for g in gone), 'has' if len(gone) == 1 else 'have')
others = ('' if not other_ahead or mine.get('status') == 'running' else '; {} other queued job{} without a node, created earlier (other workstreams\' jobs - not on this node\'s queue)'.format(
    len(other_ahead), '' if len(other_ahead) == 1 else 's'))
if mine.get('status') == 'running':
    concl = ('about 40 minutes once started - inferred from c1' + ('; whether a co-tenant disturbs the profile is for the reading tool\'s validity '
              'lines to say when the job ends - INFERRED' if node_running else ''))
elif node_running and wave_ahead:
    concl = 'so the start of c2 is not near - INFERRED'
elif node_running:
    concl = 'so c2 waits for that job to end (its duration is not known) - INFERRED'
else:
    concl = 'so c2 is next in this node\'s queue and its start should be near - INFERRED'
sent = '{}; {}; none touched{}; {}.'.format(part1, part2, others, concl)
c2_line = ('is QUEUED (since 15:08:10Z - {} minutes at the read, no node assigned at the read; read-only lab view at {}: {}; the lab lists {} active '
           'jobs at the {} view ({} running, {} queued); {})'.format(mins_c2, lv_time, sent[:-1].rsplit('; ' + concl, 1)[0], n_act, lv_time, n_run, n_q, concl)
           if st[C2] == 'queued' else
           'is RUNNING on {} since {} ({} minutes in the node\'s queue before that; read-only lab view at {}: {}; {})'.format(
               NODE_C2, (mine.get('started_at') or '')[11:16] + 'Z', mins_q, lv_time, sent[:-1].rsplit('; ' + concl, 1)[0], concl))
print('lab view {}: active {} ({} running, {} queued) | c2 node: {} | wave ahead {}, gone {} | other ahead {}'.format(
    lv_time, n_act, n_run, n_q, [(j['id'], j['status']) for j in on_node], wave_ahead, gone, len(other_ahead)))

# 3. the schedule (selected keys only): the ONE active fleet-watch schedule
sd = os.path.expanduser('~/.paseo/schedules/')
act = []
for f in os.listdir(sd):
    try:
        pj = json.load(open(sd + f))
    except Exception:
        continue
    nm = pj.get('name') or ''
    if pj.get('status') == 'active' and re.match(r'fleet-watch-\d+ ', nm):
        act.append((f[:-5], pj))
if opts.get('--hb'):
    act = [(k, v) for k, v in act if k == opts['--hb']]
assert len(act) == 1, 'exactly one active fleet-watch schedule expected: {}'.format([k for k, _ in act])
sid, sch = act[0]
num = int(re.match(r'fleet-watch-(\d+) ', sch['name']).group(1))
runs = [(r['scheduledFor'][11:16], r['status']) for r in sch['runs']]
nruns = len(runs)
nxt = sch['nextRunAt'][11:16] + 'Z'
exp = sch['expiresAt'][:10] + 'T' + sch['expiresAt'][11:19] + 'Z'
assert sch.get('maxRuns') == 14 and (sch.get('target') or {}).get('agentId') == AGENT, 'schedule keys'
if str(num) in PREV:
    pid, prun = PREV[str(num)]
    old = os.path.expanduser('~/.paseo/schedules/{}.json'.format(pid))
    succ = ('ITS successor is fleet-watch-{} (a NEW name; its prompt written to recovery-src/ first with the in-flight paragraph brought up to date), '
            'due at the 8th RUN at the latest by the tenth'.format(num + 1))
    note_hb = ('THIS schedule is fleet-watch-{} (created {} at run {} of its predecessor fleet-watch-{} `{}`, {}); ITS successor is fleet-watch-{}, '
               'a NEW name, created at the 8th RUN at the latest by the tenth from the verified file - count the runs in ~/.paseo/schedules/{}.json, never '
               'the fires ({}); when no lab job is in flight and nothing is due: no successor, DELETE it (operator directive 20:05Z Dec 10); the old one '
               'deleted last'.format(num, sch['createdAt'][:19] + 'Z', prun, num - 1, pid,
                                     'deleted - its schedule file is gone' if not os.path.exists(old) else 'WHOSE SCHEDULE FILE STILL EXISTS - check before any deletion',
                                     num + 1, sid, CLI))
else:
    succ = ('ITS successor is fleet-watch-{} (a NEW name; its prompt written to recovery-src/ first with the in-flight paragraph = ONE job, c2, and the '
            'Round 36 outcome), due at the 8th RUN at the latest by the tenth'.format(num + 1))
    note_hb = ('THIS schedule is fleet-watch-{} (created {}; its prompt still names TWO jobs - the Round 36 r0 job ENDED 2026-12-11T20:40:11Z: stale there, '
               'the state file is authoritative, and its status_pass4 step is replaced by tools/status_pass5.py); ITS successor is fleet-watch-{}, a NEW name, '
               'created at the 8th RUN at the latest by the tenth from the verified file - count the runs in ~/.paseo/schedules/{}.json, never the fires; '
               'when no lab job is in flight and nothing is due: no successor, DELETE it (operator directive 20:05Z Dec 10); the old one deleted last'.format(
                   num, sch['createdAt'][:19] + 'Z', num + 1, sid))
due = nruns >= 8
print('SCHEDULE {}: {} runs {} next {} exp {} | {}'.format(sid, sch['name'][:40], runs, nxt, exp, 'SUCCESSION DUE' if due else 'succession not due'))

# 4. the branch tip (read-only)
tip = subprocess.run(['git', '-C', D + '/sync-main', 'rev-parse', '--short=8', 'HEAD'], capture_output=True, text=True).stdout.strip()
if not para_only:
    dirty = subprocess.run(['git', '-C', D + '/sync-main', 'status', '--porcelain'], capture_output=True, text=True).stdout.strip()
    assert not dirty, 'sync-main is not clean'

# 5. the 'In flight' paragraph of the state file
R0_DONE = ('ENDED AND DECIDED: the ROUND 36 round-zero job `{}` (the M1 Ultra no-speculation climb M1U-NS) ran 2026-12-11T19:03:08Z-20:40:11Z and is INVALID '
           'by V4 - every arm\'s spread is above 12 %; the job itself did not fail, so NO re-run; rule (b): no cause a procedure can avoid -> the M1 '
           'Ultra is NOT MEASURABLE under the rule as written; the climb STOPS pending the operator\'s word - flag (10); nothing is submitted for it '
           'without a word (Part B 20:54:50Z; ledger line 177; trail row r0; item 12). The climb round c1'.format(R0))
c2_queued_txt = 'STILL QUEUED at {}, {} minutes: at the read-only lab view of {} {}; about 40 minutes once started - inferred from c1'.format(rhm, mins_c2, lv_time, sent[:-1])
c2_run_txt = 'RUNNING at {} (started {}Z, {} minutes in the node\'s queue): at the read-only lab view of {} {}; {}'.format(
    rhm, (mine.get('started_at') or '')[11:16], mins_q, lv_time, sent[:-1].rsplit('; ' + concl, 1)[0], concl)
para = fill('In flight (read {}; status only, never a wait): ONE job - ROUND 34 climb round c2, the depth-0 PROFILE job `{}` ({}), queued '
            '2026-12-11T15:08:11Z ({}; no A/B arm and no baseline arm, so nothing is kept or reverted by it; read with `tools/m3uns_profile.py 2`, '
            'WRITTEN and self-tested at 2026-12-11T15:33:23Z (`tools/m3uns_profile.py --selftest`: 41 checks); item 10). {}'.format(
                read, C2, C2_NAME, c2_queued_txt if st[C2] == 'queued' else c2_run_txt, R0_DONE))

# 6. the pass line and the note
line = note = None
if not para_only:
    head = opts.get('--head') or 'STATUS ONLY - nothing ended (read {read}: {n} jobs, {counts}, 0 UNKNOWN): ONE job in flight.'
    tail = opts.get('--tail') or ('No close-out, no push this pass (the review branch\'s head is {tip}; everything recorded so far is on it); '
                                  'PR #404\'s table is unchanged.')
    line = ''.join([
        head.format(read=read, n=len(rows), counts=counts),
        ' (1) The ROUND 34 climb round c2 `{}` (the depth-0 PROFILE job {}) {}.'.format(C2, C2_NAME, c2_line),
        ' ROUND 36 (the M1 Ultra no-speculation climb, M1U-NS) is STOPPED: its round-zero job `{}` ENDED 2026-12-11T20:40:11Z, INVALID by V4 -> rule (b) -> '
        'the M1 Ultra NOT MEASURABLE under the rule as written; pending the operator\'s word (flag (10): a quiet node and a new round zero under the same '
        'rule / another rule / the M1 Ultra left out).'.format(R0),
        ' STANDING on the M3 Ultra 40.432 tok/s at depth 0 (round zero 36.696; c1 KEPT by the rule as written, +10.189 %; the climb-branch commit '
        'FLAGGED, not made - flag (9)); TARGET of the M3 Ultra climb +50 % on its round zero = 55.044 tok/s - not reached (the 100 tok/s number is no '
        'longer a stopping condition).',
        ' HEARTBEAT: ONE - `{}` fleet-watch-{}: {} of 14 runs used at {} ({}), next fire {}, expiring {}; {}.'.format(
            sid, num, nruns, hm, ', '.join(x for x, _ in runs), nxt, exp, succ),
        ' ROUND 35 stays CLOSED (NOT MEASURED a second time; awaiting the operator\'s word on flag (7)). ROUND 32 STAYS HELD.',
        ' ' + tail.format(tip=tip)])
    note = ''.join([
        'ONE lab job is in flight (read state file sections 5 and 8 item 10 first; the rule is Part A \'Round 34\' of record/FLEET.md). ROUND 36 IS STOPPED '
        '(2026-12-11T20:54:50Z): its round-zero job {} ENDED 20:40:11Z INVALID by V4 and the M1 Ultra is NOT MEASURABLE under the rule as written - nothing '
        'further for the M1 Ultra without the operator\'s word (item 0 flag (10)); never save, reduce, export or re-run for it again (its result file and '
        'its MLflow run exist: never export m1uns-r0-m1ultra-0695fccd2497.json again).'.format(R0),
        ' ROUND 35 IS CLOSED (2026-12-11T07:52:53Z): NOT MEASURED a second time - never save, reduce, export, re-run or submit for it again; a further '
        'attempt waits for the operator\'s word (item 0 flag (7)). TARGET of the M3 Ultra climb (operator word 2026-12-11): +50 % on its round zero at '
        'depth 0, no speculation = 55.044 tok/s (round zero 36.696); a KEPT round whose paired gain resolves at +50 % or more STOPS the climb (report '
        'rounds run, wins kept, the measured delta from the original baseline, what was tried and rejected; flag the depth-0 qualification of the kept set '
        'on the other five measurable devices before anything is proposed for PR #404); the 100 tok/s number is no longer a stopping condition.',
        ' ROUND 34 (the M3 Ultra no-speculation climb): c1 is KEPT (job_c7w6qrgfxf5bk3q; Part B 14:33:51Z; ledger line 168): round zero 36.696 -> '
        'STANDING 40.432 tok/s at depth 0 (+10.189 %); its MLflow run is logged ONCE - never export m3uns-c1-m3ultra-e2416e016c21.json again; the '
        'climb-branch commit is FLAGGED, not made (flag (9) - never commit, branch or push code without the operator\'s word).',
        ' IN FLIGHT: the climb round c2 {} ({}; a PROFILE round: no verdict, the standing number stays 40.432; queued 2026-12-11T15:08:11Z - {} - '
        'never touch another workstream\'s job). When the c2 job ENDS: bash tools/save_logs.sh fleet-jobs-all.json; in ONE step /usr/bin/python3 '
        'tools/m3uns_profile.py 2 --write && .venv-mlflow/bin/python tools/mlflow_export.py --write m3uns-c2-m3ultra-e56817b4c437.json (MLflow ONCE - grep '
        'record/mlflow-runs.json first; never tools/reduce.py for this job shape); INVALID -> the ONE jy rerun {} (invalid twice -> NOT MEASURED: tell '
        'the operator and STOP); valid -> Part B (the profile tables, E / T and the hypothesis check, the bounds with the byte-count and instrumentation '
        'caveats, the candidate list for c3), the trail row c2 \'measured\', the ledger line, gbrain, state file items 5 and 10, the README; then round c3 '
        '(ONE hypothesis and its bound in Part A BEFORE its spec; candidate = c1d8ffcd + the fourteen kept patches + c3\'s own patch; the baseline arm '
        'rebuilt from c1d8ffcd); refresh + push; the pass note.'.format(C2, C2_NAME, c2_line[len('is '):], C2),
        ' ONE heartbeat: {} fleet-watch-{} (prompt file under recovery-src/; {} of 14 runs used at {}; next fire {}; expires {}; {}).'.format(
            sid, num, nruns, hm, nxt, exp, note_hb),
        ' Round 32 stays HELD. The depth-7 gain is reported and never decided on. PR #404\'s code is untouched; nothing is merged without the operator\'s '
        'word. A reading of the M1 Ultra climb is never copied into PR #404\'s M1 Ultra row.'])
    for x in (line, note, para):
        assert '\t' not in x
    assert '\n' not in line and '\n' not in note
    print('pass line {} chars; note {} chars; read {}; c2 queued {} minutes; schedule {} runs {}'.format(len(line), len(note), read, mins_c2, sid, nruns))
    print('SENTENCE:', sent)

# 7. the state file
s = open(S, encoding='utf-8').read()
print('state: in-flight read time {} -> {}'.format(re.search(r'In flight \(read ([^;]*);', s).group(1), read))
s2 = sub_block(s, r'In flight \(read [^\n]*\n?.*?item 12\)\. The climb round c1', para)
assert s2.count('## 5. Jobs (state read ') == 1 and '\t' not in s2 and s2.count('In flight (read ') == 1
assert s2.rstrip('\n').split('\n')[-1].startswith('- 20')
if write:
    open(S, 'w', encoding='utf-8').write(s2)
    assert open(S, encoding='utf-8').read() == s2
    if not para_only:
        for p, x in ((line_out, line), (note_out, note)):
            with open(p, 'x', encoding='utf-8') as f:
                f.write(x + '\n')
    print('WRITTEN: state file (paragraph {} lines){}'.format(
        para.count('\n') + 1, '' if para_only else ' + {} + {}'.format(os.path.basename(line_out), os.path.basename(note_out))))
else:
    print('DRY RUN - nothing written')
