#!/usr/bin/python3
"""build_record.py - assemble record/FLEET.md and record/ledger-fleet.jsonl once, from the recovered text and the logs.

usage: build_record.py [--write] [--force]        dry run by default; refuses to overwrite unless --force
Sources: the gbrain mirror page of the record (recovery-src/gbrain-project-page.md), the lab job table
(fleet-jobs-all.json) and the rebuilt result files (record/results/*.json). Nothing is typed in from memory.
"""
import json
import os
import re
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
PAGE = D + '/recovery-src/gbrain-project-page.md'
OUT = D + '/record/FLEET.md'
LEDGER = D + '/record/ledger-fleet.jsonl'


def checks(page):
    """Rebuilt numbers against the recovered text (the text was generated from the original record)."""
    out = []
    st = next(s for s in page.split('\n') if s.startswith('- **Round 18 (generation matrix):**'))
    rec = {m.group(1): float(m.group(2)) for m in re.finditer(r'(M1 Ultra|M2 Air|M3 Ultra|M6 a|M6 b|M5 Pro A|M5 Pro B) ([0-9]+\.[0-9]+)(?![0-9])', st)}
    lab = {'m1ultra': 'M1 Ultra', 'm2air': 'M2 Air', 'm3ultra': 'M3 Ultra', 'm6a': 'M6 a', 'm6b': 'M6 b', 'm5pro-a': 'M5 Pro A', 'm5pro-b': 'M5 Pro B'}
    n18 = 0
    for dev, name in lab.items():
        v = json.load(open(D + '/record/results/fleet-r18-%s.json' % dev))['depths']['7']['robust_mean_tps']
        ok = name in rec and abs(rec[name] - v) < 0.006
        out.append(('round 18 depth-7 robust mean, %s: rebuilt %.3f, recovered text %s' % (name, v, rec.get(name)), ok))
        n18 += ok
    tot = hit = 0
    miss = []
    for f in sorted(os.listdir(D + '/record/results')):
        o = json.load(open(D + '/record/results/' + f))
        if o.get('kind') != 'ab':
            continue
        for arm, a in o['ab']['arms'].items():
            tot += 1
            if ('%.2f' % a['mean_tps']) in page:
                hit += 1
            else:
                miss.append('%s %s %.2f' % (f.replace('.json', ''), arm, a['mean_tps']))
    out.append(('round 18 depth-7 robust means equal to the recovered text on %d of 7 devices' % n18, n18 == 7))
    out.append(('for information, not a pass/fail check: %d of the %d arm means of the A/B jobs appear verbatim (two decimals) in the recovered text;'
                ' the text does not print every arm of every job (round 19 is on its own page). The standing arms of the lab table were checked one by one:' % (hit, tot), None))
    return out


def standing(page):
    """The standing arms of the lab table: the rebuilt value must be printed in the recovered text."""
    v = json.load(open(D + '/record/verdicts.json'))
    out = []
    for dev in v['order']:
        e = v[dev]
        if not e['file']:
            continue
        val = json.load(open(D + '/record/results/' + e['file']))['ab']['arms'][e['arm']]['mean_tps']
        out.append(('%s, standing arm `%s` of %s: %.3f' % (e['label'], e['arm'], e['file'], val), ('%.3f' % val) in page or ('%.2f' % val) in page))
    return out


def main():
    write = '--write' in sys.argv
    force = '--force' in sys.argv
    assert not os.path.exists(OUT) or force, 'record/FLEET.md exists; pass --force to rebuild it'
    page = open(PAGE).read()
    L = page.split('\n')
    a = next(i for i, s in enumerate(L) if s.startswith('# Skippy on Apple Silicon'))
    b = next(i for i, s in enumerate(L) if s.startswith('## Related pages'))
    body = '\n'.join(L[a:b]).rstrip('\n')
    jobs = json.load(open(D + '/fleet-jobs-all.json'))
    ck = checks(page) + standing(page)
    table = open(D + '/record/LAB-TABLE.md').read().rstrip('\n')
    state = [s for s in L if s.startswith('- **Round ')]
    ended = sorted(j['id'] for j in jobs if os.path.exists('%s/job-logs/%s.log' % (D, j['id'])))
    nres = len(os.listdir(D + '/record/results'))

    def render(now):
        head = [
            '# Fleet program record: Skippy Inkling 2 Mini (Q4) on the lab\'s Apple Silicon devices',
            '',
            '**REBUILT RECORD, written %s.** The original record was lost when the operator\'s Mac restarted at about' % now,
            '2026-12-10T02:57Z and macOS emptied `/tmp`. This file has two parts:',
            '',
            '- **Part A** is the recovered text: the gbrain mirror page of the record, fetched 2026-12-10T03:16Z, from its',
            '  title to the operator sections. The page was generated from the original record (state as of 2026-12-10T02:38Z),',
            '  so it is a faithful rendering, not the original file. Its sentence "Where the record lives" is out of date:',
            '  the record now lives in `/Users/jdumay/skippy-fleet-hillclimb/record/`.',
            '- **Part B** holds what was written after the loss: the rebuild, its checks, and every later entry.',
            '',
            'Durable location (a restart cannot wipe it): `/Users/jdumay/skippy-fleet-hillclimb/`: `record/` (this file,',
            '`ledger-fleet.jsonl`, `results/*.json`, `LAB-TABLE.md`, `verdicts.json`), `job-logs/<job id>.log` (every fleet',
            'job\'s full log copied from the lab control plane), `tools/` (`reduce.py`, `table.py`, `jobs_status.py`,',
            '`save_logs.sh`), `RECOVERY-STATE.md` (state file every pass reads first).',
            '',
            '---', '', '# Part B: entries since the rebuild', '',
            '## The rebuild (written %s)' % now, '',
            '1. **Raw logs.** %d fleet job logs copied from the lab control plane to `job-logs/` (every fleet job of rounds 18 to 29' % len(ended),
            '   except the two still in flight). The lab kept them all.',
            '2. **Result files.** %d files in `record/results/`, one per job, each reduced from the job\'s own log by' % nres,
            '   `tools/reduce.py` (round 18: per-run depth-sweep results; A/B jobs: every run value, the harness mean, the robust',
            '   mean and the paired gains against `old` and `stock`; round 20: bandwidth and isolated kernel lines; round 21: knob',
            '   lines; round 29: the sweep cells, noise, gate). The derived tables of rounds 18 to 21 are in Part A.',
            '3. **Checks against the recovered text** (a number counts only if the log gives it):', '']
        head += ['   - %s %s' % ('    ' if ok is None else ('OK  ' if ok else 'XX  '), t) for t, ok in ck]
        head += [
            '4. **Record.** Part A below; the ledger was rebuilt as one line per lab job plus one line per round outcome as',
            '   recorded in Part A (each marked `"rebuilt": true`). New ledger entries are appended as before.',
            '',
            '**Not recovered:** the working copy with the uncommitted patch stacks and the old tools. The patch stacks have to be',
            'rebuilt from the job definitions on the lab before any new job is submitted.', '',
            '## Lab performance table (rebuilt from the result files)', '', table, '',
            '## Jobs in flight at the rebuild', '',
            '- `job_9sw57h37z32qbe7`: round 26 re-run on the M2 Air (the ONE allowed re-run; never submit it again); running since',
            '  2026-12-10T02:11:37Z, expected to end about 04:30Z.',
            '- `job_3cs4yv30meqxq4m`: round 29 step 1, the attention-kernel setting sweep on the M3 Ultra; queued since',
            '  2026-12-10T02:14:19Z (its node is busy with other users\' jobs).', '',
            '---', '', '# Part A: recovered text (the gbrain mirror page, fetched 2026-12-10T03:16Z)', '']
        return '\n'.join(head) + body + '\n'

    for attempt in range(6):
        now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        text = render(now)
        if not write:
            break
        open(OUT, 'w').write(text)
        assert open(OUT).read() == text, 'read-back'
        mt = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(OUT).st_mtime))
        if mt == now:
            break
    assert mt == now if write else True, ('the record timestamp must equal the real write time', now, mt)
    led = []
    for j in jobs:
        p = '%s/job-logs/%s.log' % (D, j['id'])
        st = {'succeeded': 'JOB_ENDED', 'failed': 'JOB_FAILED', 'running': 'JOB_RUNNING', 'queued': 'JOB_QUEUED'}.get(j['status'], j['status'])
        res = None
        for f in sorted(os.listdir(D + '/record/results')):
            if json.load(open(D + '/record/results/' + f)).get('job') == j['id']:
                res = f
        rm = re.search(r'-(r\d+)-', j['name'])
        led.append({'id': ('fleet-%s' % rm.group(1)) if rm else j['name'].replace('skippy-inkling2-', ''), 'status': st,
                    'note_utc': j.get('ended_at') or now, 'note': 'the lab\'s timestamps for the job (created %s)' % j.get('created_at'),
                    'device': (re.search(r'-(m5pro-[ab]|[a-z0-9]+)-[0-9a-f]{12}$', j['name']) or [None, None])[1],
                    'jobs': j['id'], 'context': '%s; log %s; result file %s' % (j['name'], 'copied' if os.path.exists(p) else 'not copied (in flight)', res or 'none'),
                    'rebuilt': True, 'rebuilt_utc': now})
    for s in state:
        m = re.match(r'^- \*\*Round (\d+) \((.*?)\):\*\* (.*)$', s)
        rest = m.group(3)
        cut = rest.find('. ')
        status, ctx = (rest, '') if cut < 0 else (rest[:cut + 1], rest[cut + 2:])
        led.append({'id': 'fleet-r%s' % m.group(1), 'status': status, 'note_utc': '2026-12-10T02:38Z', 'note': 'as of (the time of the recovered state section)',
                    'device': None, 'jobs': None, 'context': ctx[:900], 'rebuilt': True, 'rebuilt_utc': now})
    led.append({'id': 'fleet-record', 'status': 'REBUILT', 'note_utc': now, 'device': None, 'jobs': None,
                'context': 'the record, the result files (%d) and this ledger were rebuilt from the lab job logs and the gbrain mirror page after the restart of 2026-12-10T02:57Z wiped /tmp; %d job logs copied' % (nres, len(ended)),
                'rebuilt': False, 'rebuilt_utc': now})
    ltext = ''.join(json.dumps(x, sort_keys=True) + '\n' for x in led)
    print('FLEET.md %d lines; ledger %d lines; checks: %d OK, %d failed, %d informational' % (text.count('\n'), len(led), sum(1 for _, ok in ck if ok), sum(1 for _, ok in ck if ok is False), sum(1 for _, ok in ck if ok is None)))
    for t, ok in ck:
        print('  %s %s' % ('--' if ok is None else ('OK' if ok else 'XX'), t[:300]))
    if write:
        assert not os.path.exists(LEDGER) or force, 'ledger exists; pass --force'
        open(LEDGER, 'w').write(ltext)
        assert open(LEDGER).read() == ltext, 'read-back'


if __name__ == '__main__':
    main()
