#!/usr/bin/python3
"""r29_closeout.py - record the round-29 step-2 verdicts (the flash-attention vec rows in the full model).

usage: r29_closeout.py [<device> ...] [--write]        default: m5pro-a m5pro-b m6b
       r29_closeout.py --selftest                      exercises the write path on built cases, in a temporary copy
The verdicts come from r29_verdict.py (the rule AS WRITTEN). Without --write this prints the Part B entry and the
changes it would make; nothing is written. With --write it
  (1) adds one Part B entry to record/FLEET.md for the devices decided (tools/record_entry.py; the time written is
      the real write time),
  (2) appends one ledger line per device (status ROUND_29_STEP2_<DECISION>; note_utc = the real write time),
  (3) writes record/verdicts.json['round29_step2'][<device>] = {file, job, decision, label_note, note} for every
      decided device (so that no device is decided twice), and changes the STANDING ARM of a device only when KEPT:
      verdicts.json[<device>] = {label, file = the job's result file, arm = 'defaults', status, note}; tools/table.py
      then reads that device's number from the new file,
  (4) appends one row to record/decision-trail-m6-100tps.tsv when the M6 b is KEPT (its standing number becomes the
      job's `defaults` mean),
  (5) rewrites record/LAB-TABLE.md (tools/table.py --write).
Every step is idempotent: a device that already has its entry, its ledger line or its decision is not written twice.
MLflow (tools/mlflow_export.py --write <file>) runs right after reduce.py in the same step, never here; the gbrain
fact is written by the pass. An INVALID first job is not a decision: the tool prints the one allowed `jy rerun` and
records nothing.
NOT done by this tool after a KEPT (the pass does it, in the order of the state file): the family's row becomes a
patch of the kept stack after the 21 - the candidate file as measured, checked by a local build and correctness run.
Where the two nodes of one GPU family get different verdicts, which rows a kept file carries is FLAGGED to the
operator: nothing is built for that family until the operator answers.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
sys.path.insert(0, ROOT + '/tools')
import r29_verdict as V  # noqa: E402

VERDICTS = ROOT + '/record/verdicts.json'
LEDGER = ROOT + '/record/ledger-fleet.jsonl'
FLEET = ROOT + '/record/FLEET.md'
ENTRIES = ROOT + '/recovery-src'
TABLE = ROOT + '/tools/table.py'
RECORD_ENTRY = ROOT + '/tools/record_entry.py'
LABTABLE = ROOT + '/record/LAB-TABLE.md'
TRAIL = ROOT + '/record/decision-trail-m6-100tps.tsv'
REAL = (VERDICTS, LEDGER, FLEET, LABTABLE, TRAIL)   # the files the self-test must leave untouched
CAND = 'dspark-favec-fleet-rows.patch'
BID = 'b4c2f1b83a40'
BLOCK = 'round29_step2'
FAMILY = {d: V.CFG[d]['fam'] for d in V.CFG}
KEPT_STATUS = 'gain kept (round 29)'
BLOCK_NOTE = ('Round 29 step 2 (the flash-attention vec row (2, 4) at the fleet point, in the full model, on the old base plus the kept '
              'stack): per device the result file, the job, the decision by the rule as written and its note. The standing arm of a '
              'device changes only on KEPT (arm defaults, the number read by tools/table.py from that result file).')
WHAT_FOLLOWS = {
    'KEPT': "the family's row becomes a patch of the kept stack after the 21 (the candidate file as measured, checked by a local build "
            'and correctness run); this device\'s standing number becomes the job\'s `defaults` mean.',
    'REJECTED': 'the candidate is not +1.0 % faster than the table configuration on a valid job: the lever is closed for this '
                'generation and the pipeline is unchanged.',
    'UNDECIDED': 'nothing is kept and nothing is closed on this device; a new job is an operator decision.',
}


def r3(x):
    return None if x is None else round(float(x), 3)


def f3(x):
    return 'n/a' if x is None else '%.3f' % x


def decision_of(o):
    return o['decision']


def verdicts():
    return json.load(open(VERDICTS))


def dump_verdicts(v):
    """record/verdicts.json keeps its layout: indent 1, insertion order (the devices in 'order' stay where they are), a trailing newline."""
    text = json.dumps(v, indent=1) + '\n'
    open(VERDICTS, 'w').write(text)
    assert open(VERDICTS).read() == text and json.loads(text) == v, 'read-back'


def gather(want):
    """(the devices with a decision, the pending ones, the invalid first jobs, the already recorded ones)."""
    verd = verdicts()
    blk = verd.get(BLOCK, {})
    outs, pending, invalid_first, already = [], [], [], []
    for dev in want:
        o = V.verdict_for(dev)
        j = V.jobs_for(dev)
        if j is not None:                       # the verdict tool does not carry these two; the entry and the ledger line name the first job
            o['is_rerun'] = j[2]
            o['first_job'] = j[1]
        if blk.get(dev, {}).get('decision'):
            already.append(dev)
        elif 'decision' not in o:
            pending.append(o)
        elif o['decision'] == 'INVALID':
            invalid_first.append(o)
        else:
            outs.append(o)
    return outs, pending, invalid_first, already


def node_text(o):
    s = o['settle']
    if s['settled_after_s'] is not None:
        return 'settled after %s s, 1-min load %s' % (s['settled_after_s'], s['loads_at_start'])
    return 'the settle gave up, 1-min load %s (lower bound)' % (s['loads_at_start'],)


def note_for(o, d):
    h, v2 = o['h1'], o['v2']
    body = 'round 29 step 2: %s - defaults against table %+.3f %% (se %s %%, %d of 6 pairs positive, robust %+.3f %%); table against old %s %% (se %s %%)' % (
        d, h['mean_gain_pct'], f3(h['se_pct']), h['pairs_positive'], h['robust_gain_pct'], f3(v2['mean_gain_pct']), f3(v2['se_pct']))
    if d == 'KEPT' and o.get('fallback'):
        body += '; kept on the clean decision pair of the re-run, labelled "%s" (both jobs fail V2 alone)' % o['label']
    if o.get('label') == 'lower bound (node busy)':
        body += '; the job is labelled "%s"' % o['label']
    if d == 'KEPT':
        body += "; the family's row (2, 4) at the fleet point becomes a patch of the kept stack; the standing number is this job's defaults mean"
    elif d == 'REJECTED':
        body += '; the lever is closed for this generation; the pipeline is unchanged'
    else:
        body += '; nothing kept, nothing closed'
    return body


def changes_for(outs):
    return {o['dev']: {'file': o['file'], 'job': o['job'], 'decision': decision_of(o), 'label_note': o.get('label'),
                       'note': note_for(o, decision_of(o))} for o in outs}


def family_flag(changes):
    """A line when the two nodes of one GPU family hold different verdicts (the block as it stands plus the changes)."""
    blk = dict(verdicts().get(BLOCK, {}))
    blk.update(changes)
    out = []
    for fam in sorted(set(FAMILY.values())):
        ds = {d: blk[d]['decision'] for d in blk if d in FAMILY and FAMILY[d] == fam}
        if len(set(ds.values())) > 1:
            out.append('FLAGGED to the operator: the nodes of GPU family %d hold different verdicts (%s) - which rows a kept file for '
                       'family %d carries is not decided by this tool; nothing is built for it until the operator answers.' % (
                           fam, ', '.join('%s %s' % kv for kv in sorted(ds.items())), fam))
    return out


def entry_text(outs):
    verd = verdicts()
    names = ', '.join(verd[o['dev']]['label'] for o in outs)
    L = ['#### Round 29 — step 2: the verdict on %s (written <NOW>)' % names, '']
    L.append('Every number below is read from the device\'s own job log (%s); the rule is Part A "Round 29 — step 2", applied as written. '
             '`old` = the kept stack (skippy `ebd048c8`, llama.cpp pin `5bacb7c8`, the 21 patches); `defaults` = the same plus `%s`, no knob '
             '(bundle `%s`); `table` = the candidate binary with the switch set to the configuration before the round ((1, 4) on the M5 Pros, '
             '(1, 1) on the M6 b); `alt` = the candidate binary with (4, 4). Tokens per second, mean of 6 interleaved runs per arm.' %
             (', '.join('`record/results/%s`' % o['file'] for o in outs), CAND, BID))
    L += ['', '| device (job) | old | defaults | table | alt | `defaults` against `table`: paired mean, se, pairs positive, robust gain | '
          'V2, `table` against `old`: paired mean, se (the device\'s reference) | one ids value | the node when the timed phase began | decision |',
          '|---|---:|---:|---:|---:|---|---|---|---|---|']
    for o in outs:
        h, v2 = o['h1'], o['v2']
        L.append('| %s (`%s`) | %s | %s | %s | %s | %+.3f %%, se %s %%, %d of %d, %+.3f %% | %s %%, se %s %% (ref %s %%) | %s | %s | **%s**%s |' % (
            verd[o['dev']]['label'], o['job'], r3(o['means']['old']), r3(o['means']['defaults']), r3(o['means']['table']), r3(o['means']['alt']),
            h['mean_gain_pct'], f3(h['se_pct']), h['pairs_positive'], len(h['pairs']), h['robust_gain_pct'],
            f3(v2['mean_gain_pct']), f3(v2['se_pct']), v2['reference'], ', '.join(o['ids']['values']) or '-', node_text(o), decision_of(o),
            (' - ' + o['label']) if o.get('label') else ''))
    L.append('')
    for o in outs:
        d, h, lab = decision_of(o), o['h1'], verd[o['dev']]['label']
        line = '- *%s, decision by the registered rule:* **%s**. `defaults` against `table` %+.3f %% (se %s %%, %d of %d pairs positive, robust gain %+.3f %%).' % (
            lab, d, h['mean_gain_pct'], f3(h['se_pct']), h['pairs_positive'], len(h['pairs']), h['robust_gain_pct'])
        if d == 'KEPT' and o.get('fallback'):
            line += (' Both jobs fail V2 alone (the first job `%s`, its re-run `%s`); the clean decision pair of the re-run holds - every pair at '
                     'least +1.0 %%, the mean at least 3 x its standard error, both spreads at most 12 %% - so KEPT with the registered label '
                     '"%s".' % (o['first_job'], o['job'], o['label']))
        elif d == 'KEPT':
            line += ' H1 holds on a valid job.'
        elif d == 'REJECTED':
            line += ' The candidate is not +1.0 % faster than the table configuration on a valid job: the lever is closed for this generation.'
        elif o['valid']:
            line += ' Valid at +1.0 %% or more, missed: %s.' % ', '.join(k for k, v in h['conditions'].items() if not v)
        else:
            line += ' The re-run is invalid (%s): no keep, no close.' % ('; '.join(o['invalid_because']) or 'see the verdict output')
        line += ' H2, `alt` (4, 4) against `table`: %s %% (se %s %%) - recorded only%s.' % (
            f3(o['h2']['mean_gain_pct']), f3(o['h2']['se_pct']), ', and it ranks as in the sweep cell' if o['h2']['holds'] else
            '; it does NOT rank as in the sweep cell')
        L.append(line)
        if o['valid'] or o.get('fallback'):
            sp = o['spread_pct']
            L.append('  Validity: `ab rc=0`; the candidate binaries differ; one record per run (24 timed + 3 warm-up); ids %s in every run%s; '
                     'V2 %s - `table` against `old` %s %% against the reference %s %% (se %s %%); arm spreads %s %% (`old`), %s %% (`defaults`), '
                     '%s %% (`table`), %s %% (`alt`); the proof lines: `FA_VEC_CFG` in every `table` and `alt` run, none in a `defaults` run, '
                     'and the fleet key\'s pick line `q=2 ne=4 src=row` in all 6 `defaults` runs.' % (
                         ', '.join(o['ids']['values']), '' if o['ids']['all_runs_equal_the_reference'] else ' - NOT the reference 280359ac9279c7e0',
                         'holds' if o['v2_ok'] else 'FAILS', f3(o['v2']['mean_gain_pct']), o['v2']['reference'], f3(o['v2']['se_pct']),
                         sp['old'], sp['defaults'], sp['table'], sp['alt']))
        L.append('  The V2 reading fixed before measurement and FLAGGED to the operator (the reference pair is `table` against `old`): the literal '
                 'pair of the registered sentence, `defaults` against `old`, is %s %% (se %s %%) - reported only.' % (
                     f3(o['v2_literal_pair']['mean_gain_pct']), f3(o['v2_literal_pair']['se_pct'])))
    L.append('- *What follows:* ' + ' '.join('%s: %s%s' % (
        verd[o['dev']]['label'], WHAT_FOLLOWS[decision_of(o)],
        ' A kept file for this generation waits for the family flag below.' if family_flag(changes_for(outs)) and FAMILY[o['dev']] == 10 else '')
        for o in outs))
    L += family_flag(changes_for(outs))
    L.append('- The standing numbers of the lab table change only where KEPT (the job\'s `defaults` mean, read by `tools/table.py` from the '
             'result file); every other number of the table stays. Nothing is merged and no pull request is opened by this.')
    return '\n'.join(L)


def ledger_has(dev, jid):
    for line in open(LEDGER):
        d = json.loads(line)
        if d.get('id') == 'fleet-r29' and d.get('device') == dev and str(d.get('jobs', '')).startswith(jid) and \
                str(d.get('status', '')).startswith('ROUND_29_STEP2_'):
            return True
    return False


def standing_entry(o, verd):
    """verdicts.json[<device>] when KEPT: the same keys in the same order as every standing entry; only file, arm, status and note change."""
    e = verd[o['dev']]
    return {'label': e['label'], 'file': o['file'], 'arm': 'defaults', 'status': KEPT_STATUS, 'note': note_for(o, 'KEPT')}


def trail_row(o, now):
    return [time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(now)), 'r29.2',
            'fa_vec row (2, 4) for GPU family 11 at the fleet point (bucket KV 2, batch 4), in the full model (step-2 A/B, arms old | defaults | table | alt)',
            'defaults %s vs table %s: %+.3f %% (se %s %%, %d of 6) (%s, %s)' % (r3(o['means']['defaults']), r3(o['means']['table']), o['h1']['mean_gain_pct'],
                                                                               f3(o['h1']['se_pct']), o['h1']['pairs_positive'], o['file'], o['job']),
            'KEPT - the row becomes a patch of the kept stack; standing arm = defaults', '%.3f' % o['means']['defaults']]


def record(outs, changes, run_table=True):
    """The write path; every step skips what exists."""
    done = []
    text = entry_text(outs)
    first = text.split('\n')[0].split('(written')[0].strip()
    if first in open(FLEET).read():
        done.append('Part B entry already present')
    else:
        now = time.strftime('%Y-%m-%dT%H%M%SZ', time.gmtime())
        p = '%s/entry-r29-step2-verdicts-%s.md' % (ENTRIES, now)
        open(p, 'w').write(text + '\n')
        r = subprocess.run(['/usr/bin/python3', RECORD_ENTRY, p, '--write'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(r.stdout.rstrip('\n')[:220])
        assert r.returncode == 0 and first in open(FLEET).read(), 'Part B entry not written (rc %s): %s' % (r.returncode, r.stdout[-600:])
        done.append('Part B entry written')
    todo = [o for o in outs if not ledger_has(o['dev'], o['job'])]
    if todo:
        lines = []
        for o in todo:
            d = decision_of(o)
            lines.append({'id': 'fleet-r29', 'status': 'ROUND_29_STEP2_%s' % d, 'device': o['dev'], 'jobs': o['job'],
                          'context': note_for(o, d) + ('; job %s is the jy rerun of %s' % (o['job'], o['first_job']) if o.get('is_rerun') else '')})
        mt = None
        for attempt in range(6):
            now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            for x in lines:
                x['note_utc'] = now
            with open(LEDGER, 'a') as f:
                for x in lines:
                    f.write(json.dumps(x, sort_keys=True) + '\n')
                f.flush()
                os.fsync(f.fileno())
            mt = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(LEDGER).st_mtime))
            if mt == now:
                break
        assert mt == now, ('the ledger time must equal the real write time', now, mt)
        done.append('%d ledger line(s) written at %s' % (len(lines), now))
    verd = verdicts()
    blk = verd.setdefault(BLOCK, {})
    new = {k: v for k, v in changes.items() if not blk.get(k, {}).get('decision')}
    stood = []
    if new:
        blk.update(new)
        verd['_' + BLOCK] = BLOCK_NOTE
        for dev in sorted(new):
            o = next(x for x in outs if x['dev'] == dev)
            if new[dev]['decision'] == 'KEPT' and verd[dev].get('file') != new[dev]['file']:
                verd[dev] = standing_entry(o, verd)
                stood.append(dev)
        dump_verdicts(verd)
        done.append('verdicts.json %s: %s' % (BLOCK, ', '.join('%s=%s' % (k, v['decision']) for k, v in sorted(new.items()))))
        if stood:
            done.append('standing arm now defaults, read from the round-29 file: ' + ', '.join(stood))
    for o in outs:
        if o['dev'] == 'm6b' and decision_of(o) == 'KEPT':
            rows = [x for x in open(TRAIL).read().split('\n') if x.strip()]
            if not any(o['job'] in x for x in rows):
                row = trail_row(o, time.time())
                src = open(TRAIL).read()
                add = ('' if src.endswith('\n') or not src else '\n') + '\t'.join(row) + '\n'
                with open(TRAIL, 'a') as f:
                    f.write(add)
                    f.flush()
                    os.fsync(f.fileno())
                got = [x for x in open(TRAIL).read().split('\n') if x.strip()]
                assert got[:len(rows)] == rows and got[len(rows):] == ['\t'.join(row)], 'trail read-back'
                done.append('decision trail: one row for the M6 b (standing_tps_m6b %s)' % row[-1])
    if run_table:
        r = subprocess.run(['/usr/bin/python3', TABLE, '--write'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tab = open(LABTABLE).read()
        assert r.returncode == 0 and all(KEPT_STATUS in tab for _ in stood) and (not stood or KEPT_STATUS in tab), \
            'the lab table was not rewritten (rc %s): %s' % (r.returncode, r.stdout[-600:])
        assert abs(time.time() - os.stat(LABTABLE).st_mtime) < 30, 'the lab table was not rewritten now'
        done.append('record/LAB-TABLE.md rewritten')
    return done


def selftest():
    """The write path on built r29-shaped cases (from r29_verdict.fixture_factory), in a temporary copy of the record."""
    global VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE, TRAIL
    import calendar
    ok = True
    real = (VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE, TRAIL)

    def sha(path):
        return hashlib.sha256(open(path, 'rb').read()).hexdigest()

    before = {p: sha(p) for p in REAL}

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-88s %s' % (name, 'OK' if cond else 'FAIL'))
        if not cond and detail is not None:
            print('    %s' % (json.dumps(detail, sort_keys=True)[:700] if isinstance(detail, dict) else str(detail)[:700]))

    tmp = tempfile.mkdtemp(prefix='r29-closeout-')
    shutil.copytree(ROOT + '/record', tmp + '/record')
    shutil.copytree(ROOT + '/tools', tmp + '/tools')
    os.makedirs(tmp + '/recovery-src')
    shutil.copy(ROOT + '/recovery-src/gbrain-project-page.md', tmp + '/recovery-src/gbrain-project-page.md')
    tp = tmp + '/tools/table.py'
    tsrc = open(ROOT + '/tools/table.py').read()
    assert tsrc.count("D = '%s'" % ROOT) == 1, 'tools/table.py does not name the root exactly once'
    open(tp, 'w').write(tsrc.replace("D = '%s'" % ROOT, "D = '%s'" % tmp))   # the copy must read and write the TEMPORARY record only
    rep = tmp + '/tools/record_entry.py'
    src = open(ROOT + '/tools/record_entry.py').read()
    assert src.count("FLEET = '/Users/jdumay/skippy-fleet-hillclimb/record/FLEET.md'") == 1
    open(rep, 'w').write(src.replace("FLEET = '/Users/jdumay/skippy-fleet-hillclimb/record/FLEET.md'", "FLEET = '%s/record/FLEET.md'" % tmp))
    VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE, TRAIL = (tmp + '/record/verdicts.json', tmp + '/record/ledger-fleet.jsonl',
                                                                             tmp + '/record/FLEET.md', tmp + '/recovery-src', tp, rep,
                                                                             tmp + '/record/LAB-TABLE.md', tmp + '/record/decision-trail-m6-100tps.tsv')
    assert FLEET not in REAL and all(REAL)
    saved = (V.jobs_for, V.R, V.L, V.ROOT)
    RUNS = {}
    build = V.fixture_factory()          # reads the recorded mould log through the REAL job-logs directory: build it before L is redirected
    try:
        os.makedirs(tmp + '/logs')
        V.R, V.L, V.ROOT = tmp + '/record/results/', tmp + '/logs/', tmp
        V.jobs_for = lambda dev: ({'id': RUNS[dev][0], 'name': V.NAME % dev, 'rerun_of': RUNS[dev][2]}, RUNS[dev][1], RUNS[dev][2] is not None)
        keep = [2.1, 2.4, 1.9, 2.3, 2.0, 2.2]
        far = [5.0, 5.2, 4.8, 5.1, 4.9, 5.0]
        plan = {'m5pro-a': dict(name='a', kw=dict(gains=keep)),
                'm5pro-b': dict(name='b', kw=dict(gains=[0.4, 0.2, 0.5, 0.3, 0.1, 0.3])),
                'm6b': dict(name='c', kw=dict(gains=[4.0, -0.5, 3.5, 0.0, 3.0, 2.0]))}
        table = []
        for dev, p in plan.items():
            rp, lp = build(tmp, p['name'], dev=dev, **p['kw'])
            shutil.copy(rp, V.R + 'fleet-r29-%s.json' % dev)
            shutil.copy(lp, V.L + 'job_first_%s.log' % dev)
            RUNS[dev] = ('job_first_' + dev, 'job_first_' + dev, None)
            table.append({'id': 'job_first_' + dev, 'name': V.NAME % dev})
        json.dump(table, open(tmp + '/fleet-jobs-all.json', 'w'))

        def snap():
            return {p: sha(p) for p in (VERDICTS, LEDGER, FLEET, LABTABLE, TRAIL)}

        print('the write path on built cases (KEPT on M5 Pro A, REJECTED on M5 Pro B, UNDECIDED on the M6 b), in a temporary copy:')
        outs, pending, invalid_first, already = gather(list(plan))
        chk('three decisions gathered, none pending, none invalid, none recorded', len(outs) == 3 and not pending and not invalid_first and not already)
        chk('decisions KEPT / REJECTED / UNDECIDED', [decision_of(o) for o in outs] == ['KEPT', 'REJECTED', 'UNDECIDED'], [o.get('decision') for o in outs])
        text = entry_text(outs)
        a = next(o for o in outs if o['dev'] == 'm5pro-a')
        chk('the Part B entry carries the decisions and the numbers', all(k in text for k in (
            '**KEPT**', '**REJECTED**', '**UNDECIDED**', '%+.3f %%' % a['h1']['mean_gain_pct'], 'reported only', 'FLAGGED to the operator', '280359ac9279c7e0')))
        chk('no doubled percent sign in the entry text (the REJECTED sentence printed "+1.0 %%" in a dry run at 13:33Z, before the fix)',
            '%%' not in text and 'not +1.0 % faster' in text, [l[:160] for l in text.split('\n') if '%%' in l])
        fl = family_flag(changes_for(outs))
        chk('the family flag names both nodes of family 10 (KEPT on A, REJECTED on B) and stands in the entry', len(fl) == 1 and 'family 10' in fl[0] and
            'm5pro-a KEPT' in fl[0] and 'm5pro-b REJECTED' in fl[0] and fl[0] in text, fl)
        v0 = verdicts()
        st0 = {d: dict(v0[d]) for d in plan}
        n_ledger = len(open(LEDGER).read().splitlines())
        n_trail = len([x for x in open(TRAIL).read().split('\n') if x.strip()])
        done = record(outs, changes_for(outs))
        chk('five steps done (entry, ledger, verdicts, the standing arm, the table); no trail row', len(done) == 5 and any('standing arm' in d for d in done) and
            not any('trail' in d for d in done), done)
        m = re.search(r'#### Round 29 — step 2: the verdict on M5 Pro A, M5 Pro B, M6 b \(written (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\)', open(FLEET).read())
        chk('the Part B entry is in the record with a real timestamp', bool(m) and
            abs(time.time() - calendar.timegm(time.strptime(m.group(1), '%Y-%m-%dT%H:%M:%SZ'))) < 60, m.group(0) if m else open(FLEET).read()[-900:])
        lines = [json.loads(x) for x in open(LEDGER).read().splitlines()[n_ledger:]]
        chk('three ledger lines, one per device, sorted keys, statuses right', len(lines) == 3 and sorted(x['status'] for x in lines) ==
            ['ROUND_29_STEP2_KEPT', 'ROUND_29_STEP2_REJECTED', 'ROUND_29_STEP2_UNDECIDED'] and all(x['id'] == 'fleet-r29' for x in lines)
            and {x['device'] for x in lines} == set(plan))
        chk('no doubled percent sign in the ledger contexts', all('%%' not in x['context'] for x in lines),
            [x['context'][:160] for x in lines if '%%' in x['context']])
        v1 = verdicts()
        blk = v1[BLOCK]
        chk('verdicts.json round29_step2 holds the three decisions with file and job', sorted(blk) == sorted(plan) and
            blk['m5pro-a']['decision'] == 'KEPT' and blk['m5pro-a']['file'] == 'fleet-r29-m5pro-a.json' and blk['m5pro-a']['job'] == 'job_first_m5pro-a')
        chk('the standing arm changes for the KEPT device only (arm defaults, the round-29 file)',
            v1['m5pro-a']['arm'] == 'defaults' and v1['m5pro-a']['file'] == 'fleet-r29-m5pro-a.json' and v1['m5pro-a']['status'] == KEPT_STATUS and
            all(v1[d] == st0[d] for d in ('m5pro-b', 'm6b')) and list(v1) == list(v0) + [BLOCK, '_' + BLOCK] and v1['order'] == v0['order'])
        tab = open(tmp + '/record/LAB-TABLE.md').read()
        def shown(e):   # the number the table prints for a standing entry, read as tools/table.py reads it
            return json.load(open(tmp + '/record/results/' + e['file']))['ab']['arms'][e['arm']]['mean_tps']
        chk('the lab table: the KEPT device shows its defaults mean and the new status; the other two are unchanged',
            '| M5 Pro A | 106.11 | %.2f |' % a['means']['defaults'] in tab and tab.count(KEPT_STATUS) == 1 and
            '| M5 Pro B | 105.49 | %.2f |' % shown(st0['m5pro-b']) in tab and '| M6 b | 71.88 | %.2f |' % shown(st0['m6b']) in tab)
        chk('no trail row when the M6 b is not KEPT', len([x for x in open(TRAIL).read().split('\n') if x.strip()]) == n_trail)
        s1 = snap()
        outs2, pending2, invalid2, already2 = gather(list(plan))
        chk('a second run finds all three recorded and writes nothing', already2 == list(plan) and not outs2 and not pending2 and not invalid2 and snap() == s1)

        # ---- a second built scenario: the M6 b re-run, KEPT on the clean decision pair (both jobs fail V2 alone)
        rp, lp = build(tmp, 'c_first', keep, table_gains=far, dev='m6b')
        shutil.copy(rp, V.R + 'fleet-r29-m6b.json')
        shutil.copy(lp, V.L + 'job_first_m6b.log')
        rp, lp = build(tmp, 'c_rerun', keep, table_gains=far, dev='m6b')
        shutil.copy(rp, V.R + 'fleet-r29-m6b-rerun.json')
        shutil.copy(lp, V.L + 'job_rerun_m6b.log')
        json.dump(table + [{'id': 'job_rerun_m6b', 'name': V.NAME % 'm6b', 'rerun_of': 'job_first_m6b'}], open(tmp + '/fleet-jobs-all.json', 'w'))
        RUNS['m6b'] = ('job_rerun_m6b', 'job_first_m6b', 'job_first_m6b')
        v = verdicts()
        del v[BLOCK]['m6b']                       # the M6 b is decided again in this second scenario
        dump_verdicts(v)
        print('the M6 b re-run, KEPT on the clean decision pair with the registered label:')
        outs, pending, invalid_first, already = gather(['m6b'])
        c = outs[0] if outs else {}
        chk('one decision gathered: KEPT with the label, read from the re-run file', len(outs) == 1 and decision_of(c) == 'KEPT' and
            c.get('label') == 'kept with the reference arm disturbed in both jobs' and c.get('file') == 'fleet-r29-m6b-rerun.json' and c.get('is_rerun'), c)
        text = entry_text(outs)
        chk('the entry names both jobs and the label', 'job_first_m6b' in text and 'job_rerun_m6b' in text and 'kept with the reference arm disturbed in both jobs' in text)
        chk('no doubled percent sign in the entry text of the re-run scenario', '%%' not in text, [l[:160] for l in text.split('\n') if '%%' in l])
        n_trail = len([x for x in open(TRAIL).read().split('\n') if x.strip()])
        n_ledger = len(open(LEDGER).read().splitlines())
        done = record(outs, changes_for(outs))
        rows = [x for x in open(TRAIL).read().split('\n') if x.strip()]
        last = rows[-1].split('\t')
        chk('six steps done (entry, ledger, verdicts, the standing arm, the trail row, the table)', len(done) == 6 and any('decision trail' in d for d in done), done)
        chk('the trail gains exactly one row: round r29.2, the job, KEPT, the defaults mean', len(rows) == n_trail + 1 and last[1] == 'r29.2' and
            'job_rerun_m6b' in last[3] and last[4].startswith('KEPT') and last[5] == '%.3f' % c['means']['defaults'], last)
        v2 = verdicts()
        chk('the M6 b standing arm becomes defaults from the re-run file', v2['m6b']['arm'] == 'defaults' and v2['m6b']['file'] == 'fleet-r29-m6b-rerun.json')
        tab = open(tmp + '/record/LAB-TABLE.md').read()
        chk('the lab table shows the M6 b defaults mean', '| M6 b | 71.88 | %.2f |' % c['means']['defaults'] in tab and tab.count(KEPT_STATUS) == 2)
        lines = [json.loads(x) for x in open(LEDGER).read().splitlines()[n_ledger:]]
        chk('one ledger line, noting the re-run', len(lines) == 1 and lines[0]['status'] == 'ROUND_29_STEP2_KEPT' and 'is the jy rerun of job_first_m6b' in lines[0]['context'])
        s2 = snap()
        chk('a third run writes nothing', gather(['m6b'])[3] == ['m6b'] and snap() == s2)

        # ---- the family flag, on the block as it now stands plus a hypothetical change
        flag = family_flag({'m5pro-a': {'decision': 'KEPT'}, 'm5pro-b': {'decision': 'REJECTED'}})
        chk('the family flag names the two nodes of family 10 when their verdicts differ', len(flag) == 1 and 'family 10' in flag[0] and
            'm5pro-a KEPT' in flag[0] and 'm5pro-b REJECTED' in flag[0], flag)
        chk('no family flag when the two nodes agree', not family_flag({'m5pro-a': {'decision': 'KEPT'}, 'm5pro-b': {'decision': 'KEPT'}}))
        return 0 if ok else 1
    except BaseException as e:   # a crash is a failed self-test, never a passed one
        ok = False
        print('  %-88s FAIL (%s: %s)' % ('the self-test ran to its end without an exception', type(e).__name__, e))
        raise
    finally:
        V.jobs_for, V.R, V.L, V.ROOT = saved
        VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE, TRAIL = real
        shutil.rmtree(tmp, ignore_errors=True)
        after = {p: sha(p) for p in REAL}
        same = after == before
        ok = ok and same
        print('  %-88s %s' % ('the real record, ledger, verdicts.json, lab table and decision trail are untouched', 'OK' if same else 'FAIL'))
        print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return 0


def main():
    if '--selftest' in sys.argv:
        return selftest()
    write = '--write' in sys.argv
    want = [a for a in sys.argv[1:] if not a.startswith('-') and a in V.CFG] or list(V.CFG)
    outs, pending, invalid_first, already = gather(want)
    for o in pending:
        print('%-9s %s' % (o['dev'], o['state']))
    for dev in already:
        print('%-9s already recorded: %s' % (dev, verdicts()[BLOCK][dev]['decision']))
    for o in invalid_first:
        print('%-9s INVALID on the first job (%s): ONE `jy rerun %s` is allowed, never a second submit; nothing is recorded' % (
            o['dev'], '; '.join(o['invalid_because']), o['job']))
    if not outs:
        print('no device has a round-29 step-2 decision to record')
        return 0
    print()
    print(entry_text(outs).replace('<NOW>', '<write time>'))
    changes = changes_for(outs)
    print()
    for dev, c in sorted(changes.items()):
        print('verdicts.json %s[%s]: %s' % (BLOCK, dev, json.dumps(c, sort_keys=True)))
        if c['decision'] == 'KEPT':
            print('   standing arm [%s]: file %s, arm defaults%s' % (dev, c['file'], '' if verdicts()[dev].get('file') != c['file'] else ' - already set'))
    for f in family_flag(changes):
        print(f)
    if not write:
        print()
        print('dry run - nothing written; re-run with --write to record')
        return 0
    for d in record(outs, changes):
        print(d)
    return 0


if __name__ == '__main__':
    sys.exit(main())
