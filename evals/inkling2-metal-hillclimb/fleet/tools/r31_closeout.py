#!/usr/bin/python3
"""r31_closeout.py - record the round-31 verdicts (the remaining port) of the devices whose jobs have ended.

usage: r31_closeout.py [<device> ...] [--write]        default: the six devices of round 31
       r31_closeout.py --selftest                      exercises the write path on built cases, in a temporary copy
The verdicts come from r31_verdict.py (the rule AS WRITTEN). Without --write this prints the Part B entry and the
verdicts.json change it would make; nothing is written. With --write it
  (1) adds one Part B entry to record/FLEET.md (tools/record_entry.py; the time written is the real write time),
  (2) appends one ledger line per device (status ROUND_31_<DECISION>; note_utc = the real write time),
  (3) writes record/verdicts.json['round31'][<device>] = {file, job, decision, paired, label, label_note, note},
  (4) rewrites record/LAB-TABLE.md (tools/table.py --write), which prints the third block from (3).
`paired` is what the rule read (paired mean, se, se limit, pairs in favour, pairs, robust gain, an excluded dipped run);
it is null for UNDECIDED: an invalid job establishes no reading, the table shows the means for the record only.
Every step is idempotent: a device that already has its entry, its ledger line or its decision is not written twice.
MLflow (tools/mlflow_export.py --write <file>) runs right after reduce.py in the same step, never here; the gbrain fact
is written by the pass. An INVALID first job is not a decision: the tool prints the one allowed `jy rerun` and records
nothing; an invalid re-run is UNDECIDED. The standing numbers do not change in this round, as registered.
"""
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
import r31_verdict as V  # noqa: E402

VERDICTS = ROOT + '/record/verdicts.json'
LEDGER = ROOT + '/record/ledger-fleet.jsonl'
FLEET = ROOT + '/record/FLEET.md'
ENTRIES = ROOT + '/recovery-src'
TABLE = ROOT + '/tools/table.py'
RECORD_ENTRY = ROOT + '/tools/record_entry.py'
LABTABLE = ROOT + '/record/LAB-TABLE.md'
REAL = (VERDICTS, LEDGER, FLEET, LABTABLE)   # the files the self-test must leave untouched
KEY = 'round31'
HEADING = '#### Round 31 - the remaining port: the verdict on '
TABLE_BLOCK = 'The remaining port (round 31)'
BUNDLE = 'ea305f2f17bf'
LEDGER_ID = 'fleet-r31'
WHAT_FOLLOWS = {
    'KEPT': 'KEPT on this device: the seven ported patches are proposed for `llama_cpp/patches` for this generation after the twenty-eight.',
    'NEUTRAL': 'NEUTRAL on this device: H2 holds and H1 is not met; the seven ported patches are proposed as build inputs only, not as a claimed gain.',
    'REVERT': 'REVERT on this device: the seven ported patches are not proposed for this generation.',
    'UNDECIDED': 'UNDECIDED on this device: the job and its one re-run are both invalid; nothing is kept and nothing is reverted.',
}
PROPOSED = {'KEPT': 'the seven patches are proposed for llama_cpp/patches for this generation after the twenty-eight',
            'NEUTRAL': 'proposed as build inputs only', 'REVERT': 'not proposed for this generation'}


def r3(x):
    return None if x is None else round(float(x), 3)


def decision_of(o):
    return o['decision'] if o['valid'] else 'UNDECIDED'


def verdicts():
    return json.load(open(VERDICTS))


def dump_verdicts(v):
    """record/verdicts.json keeps its layout: indent 1, insertion order (the devices in 'order' stay where they are), a trailing newline."""
    text = json.dumps(v, indent=1) + '\n'
    open(VERDICTS, 'w').write(text)
    assert open(VERDICTS).read() == text and json.loads(text) == v, 'read-back'


def gather(want):
    """(the devices with a decision, the pending ones, the invalid first jobs, the already recorded ones)."""
    r31 = verdicts().get(KEY, {})
    outs, pending, invalid_first, already = [], [], [], []
    for dev in want:
        if r31.get(dev, {}).get('decision'):
            already.append(dev)
            continue
        j, first, is_rerun = V.jobs_for(dev)
        if j is None:
            pending.append({'dev': dev, 'state': 'NOT SUBMITTED YET'})
            continue
        o = V.verdict_for(dev, j['id'], V.result_path(j), standing=V.standing_number(dev))
        o['is_rerun'], o['first_job'] = is_rerun, first
        if 'decision' not in o:
            pending.append(o)
        elif not o['valid'] and not is_rerun:
            invalid_first.append(o)
        else:
            outs.append(o)
    return outs, pending, invalid_first, already


def f3(x):
    return 'n/a' if x is None else '%.3f' % float(x)


def se_text(h):
    return 'n/a' if h['se_pct'] is None else '%.3f' % h['se_pct']


def invalid_note(o, verd):
    """"For the record only": the means of a device whose job and its re-run are both invalid."""
    s = 'the %s reads `sync` %s and `full` %s' % (verd[o['dev']]['label'], f3(o['means']['sync']), f3(o['means']['full']))
    if o.get('label'):
        s += ', labelled "%s"' % o['label']
    return s


def h0_text(outs, verd):
    """The H0 line: where the two stacks stand against the standing numbers (cross-pin differences, never levers). A valid job is read;
    where the job and its re-run of a device are both invalid (UNDECIDED) the line says so and quotes the means for the record only;
    the line never carries a blank fragment when the entry has no valid device or no standing number."""
    good = [o for o in outs if o['valid']]
    bad = [o for o in outs if not o['valid']]
    s = '- *H0, where the two stacks stand against the standing numbers (no threshold; cross-pin differences, never levers):* '
    if good:
        parts = []
        for o in good:
            cp = o['h0']['cross_pin_difference_pct']
            parts.append('%s `sync` %s, `full` %s%s' % (verd[o['dev']]['label'], f3(o['means']['sync']), f3(o['means']['full']),
                                                       '' if cp is None else ' (%+.3f %% and %+.3f %% against the standing %s)' % (
                                                           cp['sync'], cp['full'], f3(o['h0']['standing_old_base']))))
        s += '; '.join(parts) + '.'
        if all(o['h0']['cross_pin_difference_pct'] is None for o in good):
            s += ' No standing number with a result file: the differences are not read.'
    else:
        s += 'nothing is read here - an invalid job establishes no reading.'
    if bad:
        if good:
            s += ' Nothing is read on %s: the job and its one re-run are both invalid.' % ' and '.join('the %s' % verd[o['dev']]['label'] for o in bad)
        s += (' For the record only, from the invalid re-run%s: %s - not a reading and not a decision.' %
              ('s' if len(bad) > 1 else '', '; '.join(invalid_note(o, verd) for o in bad)))
    return s


def entry_text(outs):
    verd = verdicts()
    names = ', '.join(verd[o['dev']]['label'] for o in outs)
    L = [HEADING + '%s (written <NOW>)' % names, '']
    L.append('Every number below is read from the device\'s own job log (%s); the rule is Part A "Round 31", applied as written. `sync` = the round-30 '
             'stack on the review branch (skippy `b47d9179`, llama.cpp pin `918fe468`: the checkout\'s queue with the fourteen campaign entries, plus the '
             'fourteen portable patches); `full` = the same plus the seven ported patches (bundle `%s`).' % (
                 ', '.join('`record/results/%s`' % o['file'] for o in outs), BUNDLE))
    L += ['', '| device (job) | sync (`old`) | full | full against sync: paired mean, se, pairs in favour, robust gain | one ids value in each arm '
          '(sync / full; draft n / accepted) | the node when the timed phase began | decision |',
          '|---|---:|---:|---|---|---|---|']
    for o in outs:
        h, v3 = o['h1'], o['v3']
        acc = sorted({tuple(x) for t, x in o['v2']['draft_n_and_accepted_per_run'].items() if not t.startswith('warmup')})
        node = ('settled after %s s, 1-min load %s' % (v3['settled_after_s'], v3['load_at_start'])) if v3['settled_after_s'] is not None \
            else ('the settle gave up, 1-min load %s' % (v3['load_at_start'],))
        bad = '' if o['valid'] else ' (invalid job)'
        if o['valid']:
            paired = '%+.3f %%, se %s %%, %d of %d, %+.3f %%' % (h['mean_gain_pct'], se_text(h), h['pairs_in_favour'], h['pairs'], h['robust_gain_pct'])
            if h['pairs'] != 6:
                paired += ' (one dipped run excluded with its pair)'
        else:
            paired = 'not read (invalid job)'
        v2 = o['v2']
        ids = ('%s / %s' % (', '.join(v2['ids']['sync']), ', '.join(v2['ids']['full']))) if v2['one_value_per_arm'] else 'not one value in each arm'
        L.append('| %s (`%s`) | %s | %s | %s | %s (%s) | %s | **%s**%s |' % (
            verd[o['dev']]['label'], o['job'], f3(o['means']['sync']) + bad, f3(o['means']['full']) + bad, paired, ids,
            ' / '.join('%s/%s' % a for a in acc) or '-', node, decision_of(o), (' - ' + o['label']) if o.get('label') else ''))
    L.append('')
    for o in outs:
        d, h = decision_of(o), o['h1']
        line = '- *%s, decision by the registered rule:* %s.' % (verd[o['dev']]['label'], d)
        if d == 'UNDECIDED':
            line += ' Invalid in both jobs: %s (the first job `%s`, its re-run `%s`); nothing is kept and nothing is reverted on this device.' % (
                '; '.join(o['invalid_because']) or 'see the verdict output', o['first_job'], o['job'])
        else:
            line += ' `full` against `sync` %+.3f %% (se %s %%, %d of %d pairs in favour, robust gain %+.3f %%).' % (
                h['mean_gain_pct'], se_text(h), h['pairs_in_favour'], h['pairs'], h['robust_gain_pct'])
            if o['v4']['excluded_run_and_pair']:
                line += ' One dipped run (%s %s) was excluded with its pair: the pairs are read on %d, where "5 of 6" reads "%d of %d".' % (
                    o['v4']['excluded_run_and_pair']['arm'], o['v4']['excluded_run_and_pair']['suffix'], h['pairs'], 4 if h['pairs'] == 5 else 5, h['pairs'])
            if d == 'REVERT' and str(o.get('decision_because', '')).startswith('the two arms'):
                line += ' REVERT by the ids rule: %s, whatever the speed. H1 %s.' % (o['decision_because'], 'holds' if h['holds'] else 'is not met')
            else:
                line += ' H1 %s (the standard-error limit is %s %%); H2 %s.' % (
                    'holds' if h['holds'] else 'is not met', 'n/a' if h['se_limit_pct'] is None else '%.3f' % h['se_limit_pct'],
                    'holds' if o['h2']['holds'] else 'fails')
        if o.get('label'):
            line += ' Label: "%s".' % o['label']
        L.append(line)
        if o['valid']:
            x = o['v4']['excluded_run_and_pair']
            L.append('  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value in each arm%s; arm spreads '
                     '%s %% (`sync`) and %s %% (`full`)%s; the two proof lines (`inkling2 widths:`, `spec draft-dspark: no-logits default active`) in all '
                     '6 `full` runs and in no `sync` run.' % (
                         '' if o['v2']['equals_the_old_base_reference'] else ' - a value new on this pin, which V2 does not count a failure',
                         o['v4']['spread_pct']['sync'], o['v4']['spread_pct']['full'],
                         '' if not x else '; one dipped run excluded, the arm\'s spread read on the five: %s %%' % o['v4']['arm_spread_after_exclusion_pct']))
    L.append(h0_text(outs, verd))
    L.append('- *What follows:* ' + ' '.join('%s: %s' % (verd[o['dev']]['label'], WHAT_FOLLOWS[decision_of(o)]) for o in outs))
    L.append('- The standing numbers of the lab table do not change in this round; the third block of the table (`sync` = the `old` mean, `full` = the '
             '`full` mean, read from the result file named above, with the paired statistics the rule read) carries one row per device of this entry. '
             'Nothing is merged and no pull request is opened by this.')
    return '\n'.join(L)


def note_for(o, d):
    verd = verdicts()
    h = o['h1']
    if d == 'UNDECIDED':
        body = 'round 31: UNDECIDED - the job and its one re-run are both invalid (%s); nothing is kept or reverted' % (
            '; '.join(o['invalid_because']) or 'see Part B')
    else:
        body = 'round 31: %s - full (the round-30 stack + the seven ported patches) against sync %+.3f %% (se %s %%, %d of %d pairs, robust %+.3f %%)' % (
            d, h['mean_gain_pct'], se_text(h), h['pairs_in_favour'], h['pairs'], h['robust_gain_pct'])
        if o['v4']['excluded_run_and_pair']:
            body += '; one dipped run (%s %s) excluded with its pair' % (
                o['v4']['excluded_run_and_pair']['arm'], o['v4']['excluded_run_and_pair']['suffix'])
        if d == 'REVERT':
            body += '; ' + ('two ids values between the arms, whatever the speed' if str(o.get('decision_because', '')).startswith('the two arms')
                            else 'H2 fails on a valid job')
        body += '; ' + PROPOSED[d]
    if o.get('label'):
        body += '; the %s is labelled "%s"' % ('re-run' if d == 'UNDECIDED' else 'job', o['label'])
    return body


def changes_for(outs):
    verd = verdicts()
    out = {}
    for o in outs:
        d = decision_of(o)
        h = o['h1']
        # paired is null for UNDECIDED: an invalid job establishes no reading (the lab table prints "not read (invalid job)")
        paired = None if d == 'UNDECIDED' else {
            'mean_gain_pct': h['mean_gain_pct'], 'se_pct': h['se_pct'], 'se_limit_pct': h['se_limit_pct'], 'pairs_in_favour': h['pairs_in_favour'],
            'pairs': h['pairs'], 'robust_gain_pct': h['robust_gain_pct'], 'excluded_run_and_pair': o['v4']['excluded_run_and_pair']}
        out[o['dev']] = {'file': o['file'], 'job': o['job'], 'decision': d, 'paired': paired, 'label': verd[o['dev']]['label'],
                         'label_note': o.get('label'), 'note': note_for(o, d)}
    return out


def ledger_has(dev, jid):
    for line in open(LEDGER):
        d = json.loads(line)
        if d.get('id') == LEDGER_ID and d.get('device') == dev and str(d.get('jobs', '')).startswith(jid) and str(d.get('status', '')).startswith('ROUND_31_'):
            return True
    return False


def record(outs, changes, run_table=True):
    """The write path; every step skips what exists."""
    done = []
    text = entry_text(outs)
    first = text.split('\n')[0].split('(written')[0].strip()
    if first in open(FLEET).read():
        done.append('Part B entry already present')
    else:
        now = time.strftime('%Y-%m-%dT%H%M%SZ', time.gmtime())
        p = '%s/entry-r31-verdicts-%s.md' % (ENTRIES, now)
        open(p, 'w').write(text + '\n')
        r = subprocess.run(['/usr/bin/python3', RECORD_ENTRY, p, '--write'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(r.stdout.rstrip('\n')[:200])
        assert r.returncode == 0 and first in open(FLEET).read(), 'Part B entry not written (rc %s): %s' % (r.returncode, r.stdout[-600:])
        done.append('Part B entry written')
    todo = [o for o in outs if not ledger_has(o['dev'], o['job'])]
    if todo:
        lines = []
        for o in todo:
            d = decision_of(o)
            lines.append({'id': LEDGER_ID, 'status': 'ROUND_31_%s' % d, 'device': o['dev'], 'jobs': o['job'],
                          'context': note_for(o, d) + ('; job %s is the jy rerun of %s' % (o['job'], o['first_job']) if o.get('is_rerun') else '')})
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
    r31 = verd.setdefault(KEY, {})
    new = {k: v for k, v in changes.items() if not r31.get(k, {}).get('decision')}
    if new:
        r31.update(new)
        verd['_round31'] = ('Round 31, the remaining port (review branch b47d9179, llama.cpp pin 918fe468): per device the result file, the job, the '
                            'decision by the rule as written and `paired`, the statistics the rule read (one dipped run excluded with its pair where it '
                            'says so; null when the decision is UNDECIDED - the job and its re-run are both invalid, nothing is read). tools/table.py '
                            'reads the means (old = sync, full = full) from the result files and the standing number from the first block; the standing '
                            'numbers do not change in this round.')
        dump_verdicts(verd)
        done.append('verdicts.json round31: ' + ', '.join('%s=%s' % (k, v['decision']) for k, v in sorted(new.items())))
    if run_table:
        r = subprocess.run(['/usr/bin/python3', TABLE, '--write'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert r.returncode == 0 and TABLE_BLOCK in open(LABTABLE).read(), \
            'the lab table has no remaining-port block (rc %s): %s' % (r.returncode, r.stdout[-600:])
        done.append('record/LAB-TABLE.md rewritten with the remaining-port block')
    return done


def selftest():
    """The write path on built round-31-shaped cases (from r31_verdict.fixture), in a temporary copy of the record."""
    global VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE
    ok = True
    real = (VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE)   # taken BEFORE anything is redirected

    def sha(path):
        import hashlib
        return hashlib.sha256(open(path, 'rb').read()).hexdigest()

    before = {p: sha(p) for p in REAL}

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-100s %s' % (name, 'OK' if cond else 'FAIL'))
        if not ok and detail:
            print('    %s' % (detail,))

    tmp = tempfile.mkdtemp(prefix='r31-closeout-')
    shutil.copytree(ROOT + '/record', tmp + '/record')
    shutil.copytree(ROOT + '/tools', tmp + '/tools')
    os.makedirs(tmp + '/recovery-src')
    shutil.copy(ROOT + '/recovery-src/gbrain-project-page.md', tmp + '/recovery-src/gbrain-project-page.md')
    tp = tmp + '/tools/table.py'
    tsrc = open(tp).read()
    assert tsrc.count("D = '%s'" % ROOT) == 1, 'tools/table.py does not name the root exactly once'
    open(tp, 'w').write(tsrc.replace("D = '%s'" % ROOT, "D = '%s'" % tmp))   # the copy must read and write the TEMPORARY record only
    rep = tmp + '/tools/record_entry.py'
    src = open(rep).read()
    assert src.count("FLEET = '/Users/jdumay/skippy-fleet-hillclimb/record/FLEET.md'") == 1
    open(rep, 'w').write(src.replace("FLEET = '/Users/jdumay/skippy-fleet-hillclimb/record/FLEET.md'", "FLEET = '%s/record/FLEET.md'" % tmp))
    VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE = (tmp + '/record/verdicts.json', tmp + '/record/ledger-fleet.jsonl', tmp + '/record/FLEET.md',
                                                                         tmp + '/recovery-src', tp, rep, tmp + '/record/LAB-TABLE.md')
    assert FLEET not in REAL and all(REAL)
    # the TEMPORARY copy starts without a round-31 block and without any round-31 verdict entry of Part B (record() skips an entry whose heading
    # it finds already present, and the all-UNDECIDED built case carries the M6 b's heading); the real files are hashed before and after
    v = json.load(open(VERDICTS))
    v.pop(KEY, None)
    v.pop('_' + KEY, None)
    dump_verdicts(v)
    mark = '\n---\n\n# Part A: recovered text'
    fh, ft = open(FLEET).read().split(mark)
    kept, skipping = [], False
    for line in fh.split('\n'):
        if line.startswith('#'):
            skipping = line.startswith(HEADING)
        if not skipping:
            kept.append(line)
    open(FLEET, 'w').write('\n'.join(kept) + mark + ft)
    n_ledger = len(open(LEDGER).read().splitlines())
    src = {d: V.recorded(d) for d in V.RECORDED}      # the M3 Ultra and the M5 Pro A round-30 records: two different source logs
    saved = (V.jobs_for, V.result_path, V.L, V.standing_number)
    try:
        #           device    source    built case
        cases = (('m1ultra', 'm3ultra', dict(mode='const_gain', gain=2.0, dip=(3, 0.70))),    # one tolerated dipped run: KEPT on 5 pairs
                 ('m2air', 'm3ultra', dict(mode='const_gain', gain=0.2)),                       # NEUTRAL
                 ('m3ultra', 'm3ultra', dict(mode='asis')),                                      # the recorded round-30 arms, renamed: KEPT
                 ('m5pro-a', 'm5pro-a', dict(mode='const_gain', gain=-1.0)),                    # REVERT: H2 fails
                 ('m5pro-b', 'm5pro-a', dict(mode='const_gain', gain=2.0, ids='between')),      # REVERT by the ids rule
                 ('m6b', 'm3ultra', dict(mode='const_gain', gain=0.2, dip=(3, 0.70), busy=True)))   # invalid -> the invalid RE-RUN: UNDECIDED
        plan = {}
        for dev, s, kw in cases:
            d = os.path.join(tmp, dev)
            os.makedirs(d)
            res_p, log_p = V.fixture(d, *src[s][:2], **kw)       # the A/B block and the log's lines (recorded() also returns the standing number)
            # the result files stand where the real ones do (record/results/fleet-r31-<device>.json): tools/table.py reads them from there by name
            dst = tmp + '/record/results/fleet-r31-%s.json' % dev
            shutil.copy(res_p, dst)
            plan[dev] = (dst, log_p)
        V.jobs_for = lambda dev: ({'id': 'job_fix_' + dev, 'name': V.NAME % dev}, 'job_first_' + dev, dev == 'm6b')
        V.result_path = lambda j: plan[j['id'][len('job_fix_'):]][0]
        V.L = tmp + '/L/'
        os.makedirs(V.L)
        for dev, (res_p, log_p) in plan.items():
            shutil.copy(log_p, V.L + 'job_fix_%s.log' % dev)
        V.standing_number = lambda dev: 150.0
        print('the write path on six built cases (KEPT on five pairs after a dipped run, NEUTRAL, KEPT, REVERT by H2, REVERT by the ids rule, and an '
              'invalid re-run = UNDECIDED), in a temporary copy:')
        outs, pending, invalid_first, already = gather(list(plan))
        chk('six decisions gathered, none pending, none an invalid first job, none already recorded',
            len(outs) == 6 and not pending and not invalid_first and not already, [o.get('state') for o in pending] + [o['dev'] for o in invalid_first + already])
        chk('decisions KEPT / NEUTRAL / KEPT / REVERT / REVERT / UNDECIDED',
            [decision_of(o) for o in outs] == ['KEPT', 'NEUTRAL', 'KEPT', 'REVERT', 'REVERT', 'UNDECIDED'], [decision_of(o) for o in outs])
        chk('the first KEPT reads five pairs (the dipped run excluded with its pair), the recorded M3 Ultra case +23.721 % on six',
            outs[0]['h1']['pairs'] == 5 and outs[0]['h1']['pairs_in_favour'] == 5 and outs[0]['v4']['excluded_run_and_pair'] == {'arm': 'full', 'suffix': 'd7-r3'}
            and abs(outs[2]['h1']['mean_gain_pct'] - 23.721) < 0.011 and outs[2]['h1']['pairs'] == 6, [o['h1'] for o in outs[:3]])
        chk('the two REVERTs carry their reason: H2 fails on the one, two ids values between the arms on the other',
            outs[3]['decision_because'] == 'H2 fails on a valid job' and str(outs[4]['decision_because']).startswith('the two arms give two ids values')
            and outs[4]['h1']['holds'], [o['decision_because'] for o in outs[3:5]])
        und = outs[5]
        chk('the UNDECIDED case is an invalid re-run (V4 spread) labelled "lower bound (node busy)"',
            (not und['valid']) and und['is_rerun'] and und['invalid_because'] == ['V4 spread'] and und['label'] == 'lower bound (node busy)', und)
        h0 = lambda t: next(l for l in t.split('\n') if l.startswith('- *H0'))
        blank = lambda t: re.search(r':\* \. |is +- a |; \. |\. \.|\(\)|` `|%%', t)      # a blank fragment, or a doubled percent sign
        tu = entry_text([und])
        hu = h0(tu)
        chk('an entry of UNDECIDED devices only: H0 says that nothing is read, quotes the means for the record, reads no cross-pin difference',
            'nothing is read here - an invalid job establishes no reading.' in hu
            and ('For the record only, from the invalid re-run: the M6 b reads `sync` %s and `full` %s, labelled "lower bound (node busy)" - not a reading and not a decision.'
                 % (f3(json.load(open(plan['m6b'][0]))['ab']['arms']['old']['mean_tps']), f3(json.load(open(plan['m6b'][0]))['ab']['arms']['full']['mean_tps']))) in hu, hu)
        chk('the all-UNDECIDED entry carries no blank fragment and prints "(invalid job)" on its means, not a paired reading',
            not blank(tu) and 'not read (invalid job)' in tu and '(invalid job)' in tu and '**UNDECIDED**' in tu, blank(tu) and blank(tu).group(0))
        text = entry_text(outs)
        if os.environ.get('R31C_SHOW'):      # the built entry, for a read before the first real one
            print(text.replace('<NOW>', '<write time>'))
            print()
        hh = h0(text)
        chk('a mixed entry: H0 keeps the five valid readings with their cross-pin differences, then the explicit sentence for the UNDECIDED device',
            hh.count('against the standing 150.000)') == 5 and all(k in hh for k in (
                # the means of the built cases, each against the self-test's standing number 150.0
                'M1 Ultra `sync` 106.904, `full` 103.582 (-28.731 % and -30.945 % against the standing 150.000)',
                'M2 Air `sync` 106.904, `full` 107.118 (-28.731 % and -28.588 % against the standing 150.000)',
                'M3 Ultra `sync` 106.904, `full` 132.262 (-28.731 % and -11.825 % against the standing 150.000)',
                'M5 Pro A `sync` 82.783, `full` 81.955 (-44.811 % and -45.363 % against the standing 150.000)',
                'M5 Pro B `sync` 82.783, `full` 84.439 (-44.811 % and -43.707 % against the standing 150.000)'))
            and 'Nothing is read on the M6 b: the job and its one re-run are both invalid.' in hh
            and 'For the record only, from the invalid re-run: the M6 b reads' in hh, hh)
        body = text.split('| device (job)')[1].split('- *What follows')[0]
        chk('the mixed entry carries every number, both reasons and the decisions', all(k in body for k in (
            '**KEPT**', '**NEUTRAL**', '**REVERT**', '**UNDECIDED**', 'lower bound (node busy)', '+23.721 %', '+2.000 %', '+0.200 %', '-1.000 %',
            '(55/55)', 'REVERT by the ids rule: the two arms give two ids values', 'H2 fails', 'One dipped run (full d7-r3) was excluded with its pair',
            '"4 of 5"', 'not read (invalid job)', '1111111111111111', '280359ac9279c7e0')) and not blank(text), body)
        import copy
        o0 = copy.deepcopy(outs[1])
        o0['h0']['cross_pin_difference_pct'] = None
        hn = h0(entry_text([o0]))
        chk('a valid device without a standing number: no blank difference fragment',
            ' No standing number with a result file: the differences are not read.' in hn and not blank(entry_text([o0])), hn)
        # an INVALID FIRST JOB is not a decision: gather puts it apart, and main() prints the one allowed `jy rerun`; nothing is recorded
        d = os.path.join(tmp, 'm5pro-a-first')
        os.makedirs(d)
        res_p, log_p = V.fixture(d, *src['m5pro-a'][:2], mode='const_gain', gain=2.0, dip=(3, 0.70))
        r = json.load(open(res_p))
        r['ab']['arms']['full']['runs']['new-full-d7-r5'] *= 0.70          # a second dipped run: V4 fails, no dipped run is tolerated
        V.resync_full_pairs(r)
        open(res_p, 'w').write(json.dumps(r, indent=1, sort_keys=True) + '\n')
        saved_for = V.jobs_for
        V.jobs_for = lambda dev: ({'id': 'job_firstonly_' + dev, 'name': V.NAME % dev}, 'job_firstonly_' + dev, False)
        V.result_path = lambda j: res_p
        V.L = tmp + '/L/'
        shutil.copy(log_p, V.L + 'job_firstonly_m5pro-a.log')
        o_bad, p_bad, i_bad, a_bad = gather(['m5pro-a'])
        chk('an invalid FIRST job is not a decision: it is put apart (one `jy rerun`), nothing to record',
            not o_bad and not p_bad and not a_bad and len(i_bad) == 1 and i_bad[0]['invalid_because'] == ['V4 spread'], [o['dev'] for o in o_bad])
        V.jobs_for = saved_for
        V.result_path = lambda j: plan[j['id'][len('job_fix_'):]][0]
        n_ledger = len(open(LEDGER).read().splitlines())
        done_u = record([und], changes_for([und]))       # an entry of UNDECIDED devices only
        chk('the all-UNDECIDED entry is recorded in four steps (entry, ledger, verdicts, table)', len(done_u) == 4, done_u)
        done = record(outs[:5], changes_for(outs[:5]))   # an entry of valid devices only
        chk('four steps done (entry, ledger, verdicts, table)', len(done) == 4, done)
        rec = open(FLEET).read()
        import calendar

        def stamped(names):
            # the LAST heading of this name (a real record may hold earlier entries of the same name)
            ms = re.findall(re.escape(HEADING + '%s (written ' % names) + r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\)', rec)
            return bool(ms) and abs(time.time() - calendar.timegm(time.strptime(ms[-1], '%Y-%m-%dT%H:%M:%SZ'))) < 60
        names = ', '.join(json.load(open(VERDICTS))[d_]['label'] for d_ in list(plan)[:5])   # the devices in the order they were asked for
        chk('both Part B entries are in the record with real timestamps, their devices in the asked order',
            stamped('M6 b') and stamped(names), rec[-1800:])
        lines = [json.loads(x) for x in open(LEDGER).read().splitlines()[n_ledger:]]
        und_line = next((x for x in lines if x['device'] == 'm6b'), {})
        chk('six ledger lines, one per device, sorted keys, statuses right, the re-run named', len(lines) == 6 and sorted(x['status'] for x in lines) ==
            ['ROUND_31_KEPT', 'ROUND_31_KEPT', 'ROUND_31_NEUTRAL', 'ROUND_31_REVERT', 'ROUND_31_REVERT', 'ROUND_31_UNDECIDED']
            and all(x['id'] == 'fleet-r31' for x in lines) and 'job_fix_m6b is the jy rerun of job_first_m6b' in und_line.get('context', '')
            and all(l == json.dumps(json.loads(l), sort_keys=True) for l in open(LEDGER).read().splitlines()[n_ledger:]), lines)
        r31 = json.load(open(VERDICTS))[KEY]
        chk('verdicts.json round31: the paired statistics as the rule read them (five pairs where a run was excluded), none for the UNDECIDED device',
            r31['m1ultra']['paired']['pairs'] == 5 and r31['m1ultra']['paired']['excluded_run_and_pair'] == {'arm': 'full', 'suffix': 'd7-r3'}
            and r31['m3ultra']['paired']['pairs'] == 6 and r31['m3ultra']['paired']['mean_gain_pct'] == 23.721 and r31['m5pro-a']['paired']['mean_gain_pct'] == -1.0
            and r31['m6b']['paired'] is None and r31['m6b']['decision'] == 'UNDECIDED'
            and 'both invalid (V4 spread)' in r31['m6b']['note'] and 'the re-run is labelled "lower bound (node busy)"' in r31['m6b']['note']
            and 'two ids values between the arms, whatever the speed' in r31['m5pro-b']['note'] and 'H2 fails on a valid job' in r31['m5pro-a']['note']
            and 'one dipped run (full d7-r3) excluded with its pair' in r31['m1ultra']['note'], json.dumps(r31, sort_keys=True))
        chk('the standing block and the main-pin block of verdicts.json are untouched',
            all(r31[d_] for d_ in plan) and '_round31' in json.load(open(VERDICTS)) and json.load(open(VERDICTS))['_main_pin'] == v['_main_pin']
            and json.load(open(VERDICTS))['main_pin'] == v['main_pin'] and json.load(open(VERDICTS))['order'] == v['order'])
        tab = open(tmp + '/record/LAB-TABLE.md').read()
        chk('the lab table keeps its standing block and its main-pin block and gains the remaining-port block',
            '| M1 Ultra | 68.83 | 71.73 |' in tab and "Main's pin - the sync bench (round 30)" in tab and '| M3 Ultra | 106.904 | 132.262 | +23.721 %' in tab
            and TABLE_BLOCK in tab and tab.count('| **') == 0 and all(k in tab for k in ('| KEPT |', '| NEUTRAL |', '| REVERT |', '| UNDECIDED |', 'lower bound (node busy)')), tab[-2600:])
        row31 = [l for l in tab.split(TABLE_BLOCK)[1].split('\n') if l.startswith('| ') and not l.startswith('| Device') and not l.startswith('|---') and ' | ' in l and l.count(' | ') >= 6][:6]
        und_rows = [l for l in row31 if ' | UNDECIDED | ' in l]
        chk('the remaining-port block has one row per device (six), the UNDECIDED one reading nothing, every decided one a numeric paired reading',
            len(row31) == 6 and len(und_rows) == 1 and und_rows[0].startswith('| M6 b | 106.904 (invalid job) | %s (invalid job) | not read (invalid job) | not read (invalid job) | UNDECIDED | lower bound (node busy) |'
                         % f3(json.load(open(plan['m6b'][0]))['ab']['arms']['full']['mean_tps']))
            and all(re.search(r'\| [+-][0-9.]+ % \(se ', l) and re.search(r'\| [+-][0-9.]+ %, [+-][0-9.]+ % \| (?:KEPT|NEUTRAL|REVERT) \|', l) for l in row31 if ' | UNDECIDED | ' not in l)
            # the cross-pin columns are computed by the table from the REAL standing numbers of the temporary copy (M1 Ultra 71.73: 106.904 / 71.73 - 1 = +49.033 %)
            and '| M1 Ultra | 106.904 | 103.582 | +2.000 % (se 0.000 %, 5 of 5); one dipped run excluded with its pair | +49.033 %, +44.401 % | KEPT | - |' in row31, row31)
        outs2, pending2, invalid2, already2 = gather(list(plan))
        chk('a second run finds all six recorded and writes nothing', already2 == list(plan) and not outs2 and not pending2 and not invalid2,
            [o['dev'] for o in outs2 + pending2 + invalid2])
        return 0 if ok else 1
    except BaseException as e:   # a crash is a failed self-test, never a passed one
        ok = False
        print('  %-80s FAIL (%s: %s)' % ('the self-test ran to its end without an exception', type(e).__name__, e))
        raise
    finally:
        V.jobs_for, V.result_path, V.L, V.standing_number = saved
        VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE = real
        shutil.rmtree(tmp, ignore_errors=True)
        after = {p: sha(p) for p in REAL}
        same = after == before
        ok = ok and same
        print('  %-80s %s' % ('the real record, ledger, verdicts.json and lab table are untouched', 'OK' if same else 'FAIL'))
        print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return 0


def main():
    if '--selftest' in sys.argv:
        return selftest()
    write = '--write' in sys.argv
    want = [a for a in sys.argv[1:] if not a.startswith('-')] or V.DEVS
    try:
        outs, pending, invalid_first, already = gather(want)
    except V.CrossCheck as e:
        print('CROSS-CHECK FAILED - %s\nnothing is recorded until the result file and this reader agree' % e)
        return 2
    for o in pending:
        print('%-9s %s' % (o['dev'], o['state']))
    for dev in already:
        print('%-9s already recorded: %s' % (dev, verdicts()[KEY][dev]['decision']))
    for o in invalid_first:
        print('%-9s INVALID on the first job (%s): ONE `jy rerun %s` is allowed, never a second submit; nothing is recorded' % (
            o['dev'], '; '.join(o['invalid_because']), o['job']))
    if not outs:
        print('no device has a round-31 decision to record')
        return 0
    print()
    print(entry_text(outs).replace('<NOW>', '<write time>'))
    changes = changes_for(outs)
    print()
    for dev, c in sorted(changes.items()):
        print('verdicts.json round31[%s]: %s' % (dev, json.dumps(c, sort_keys=True)))
    if not write:
        print()
        print('dry run - nothing written; re-run with --write to record')
        return 0
    for d in record(outs, changes):
        print(d)
    return 0


if __name__ == '__main__':
    sys.exit(main())
