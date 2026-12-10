#!/usr/bin/python3
"""r30_closeout.py - record the round-30 verdicts (the sync bench) of the devices whose jobs have ended.

usage: r30_closeout.py [<device> ...] [--write]        default: the six devices of round 30
       r30_closeout.py --selftest                      exercises the write path on a built case, in a temporary copy
The verdicts come from r30_verdict.py (the rule AS WRITTEN). Without --write this prints the Part B entry and the
verdicts.json change it would make; nothing is written. With --write it
  (1) adds one Part B entry to record/FLEET.md (tools/record_entry.py; the time written is the real write time),
  (2) appends one ledger line per device (status ROUND_30_<DECISION>; note_utc = the real write time),
  (3) writes record/verdicts.json['main_pin'][<device>] = {file, job, decision, reference_arm, label, label_note, note},
  (4) rewrites record/LAB-TABLE.md (tools/table.py --write), which prints the main-pin block from (3).
Every step is idempotent: a device that already has its entry, its ledger line or its decision is not written twice.
MLflow (tools/mlflow_export.py --write <file>) runs right after reduce.py in the same step, never here; the gbrain fact
is written by the pass. An INVALID first job is not a decision: the tool prints the one allowed `jy rerun` and records
nothing; an invalid re-run is UNDECIDED. The standing numbers do not change in this round, as registered.
UNDECIDED establishes no main reference for the device: verdicts.json carries reference_arm null, the lab table prints 'none (invalid job)', and the
entry quotes the means of the invalid jobs for the record only (H0 line; fixed 2026-12-10T14:45Z - the first version printed a blank H0 sentence
for an entry without a valid device; self-test, whose new checks fail on that version: recovery-src/r30-closeout-selftest-before-fix.txt).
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
import r30_verdict as V  # noqa: E402

VERDICTS = ROOT + '/record/verdicts.json'
LEDGER = ROOT + '/record/ledger-fleet.jsonl'
FLEET = ROOT + '/record/FLEET.md'
ENTRIES = ROOT + '/recovery-src'
TABLE = ROOT + '/tools/table.py'
RECORD_ENTRY = ROOT + '/tools/record_entry.py'
LABTABLE = ROOT + '/record/LAB-TABLE.md'
REAL = (VERDICTS, LEDGER, FLEET, LABTABLE)   # the files the self-test must leave untouched
BUNDLE = 'e2416e016c21'
WHAT_FOLLOWS = {
    'KEPT': 'KEPT on the new pin: the twenty-eight entries (the fourteen campaign queue entries and the fourteen portable patches) are '
            'proposed for `llama_cpp/patches` for this generation; the main reference on the new pin is the measured `sync` mean.',
    'NEUTRAL': 'NEUTRAL: H2 holds and H1 is not met; the entries are proposed as build inputs only, not as a claimed gain; the main '
               'reference on the new pin is the `old` mean.',
    'REVERT': 'REVERT on this device: H2 fails on a valid job; the ported set is not proposed for this generation and the next round '
              'splits it (instrumentation, fusions, kernel and defaults); the main reference on the new pin is the `old` mean.',
    'UNDECIDED': 'UNDECIDED: the job and its one re-run are both invalid; nothing is kept and nothing is reverted on this device.',
}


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
    verd = verdicts()
    mp = verd.get('main_pin', {})
    outs, pending, invalid_first, already = [], [], [], []
    for dev in want:
        j, first, is_rerun = V.jobs_for(dev)
        o = V.verdict_for(dev, j['id'], V.result_path(j), standing=V.standing_number(dev))
        o['is_rerun'] = is_rerun
        o['first_job'] = first
        if mp.get(dev, {}).get('decision'):
            already.append(dev)
        elif 'decision' not in o:
            pending.append(o)
        elif not o['valid'] and not is_rerun:
            invalid_first.append(o)
        else:
            outs.append(o)
    return outs, pending, invalid_first, already


def f3(x):
    return 'n/a' if x is None else '%.3f' % float(x)


def invalid_note(o, verd):
    """"For the record only": the means of a device whose job and its re-run are both invalid."""
    s = 'the %s reads `main` %s and `main + ported` %s' % (verd[o['dev']]['label'], f3(o['means']['old']), f3(o['means']['sync']))
    if o.get('label'):
        s += ', its re-run labelled "%s"' % o['label']
    return s


def h0_text(outs, verd):
    """The H0 line. A main reference is established by a VALID job only. Where the job and its re-run of a device are both
    invalid (UNDECIDED) the line says so, quotes the means for the record only and reads no cross-pin difference; the line
    never carries a blank fragment when the entry has no valid device or no standing number."""
    good = [o for o in outs if o['valid']]
    bad = [o for o in outs if not o['valid']]
    s = '- *H0, the main references on the new pin (no threshold):* '
    if good:
        s += '; '.join('%s %s' % (verd[o['dev']]['label'], r3(o['h0']['main_reference'])) for o in good)
        diffs = [(o, o['h0']['cross_pin_difference_pct']) for o in good]
        s += '. Against the standing numbers, taken on the old base (skippy `ebd048c8`, pin `5bacb7c8`, the full stack), the difference is '
        if any(d is not None for _, d in diffs):
            s += '; '.join('%s %+.3f %%' % (verd[o['dev']]['label'], d) for o, d in diffs if d is not None) + ' - a cross-pin difference, never a lever.'
        else:
            s += 'not read (no standing number with a result file).'
    else:
        s += 'none is established here - an invalid job establishes no main reference.'
    if bad:
        if good:
            s += ' No main reference is established on %s: the job and its one re-run are both invalid.' % ' and '.join('the %s' % verd[o['dev']]['label'] for o in bad)
        s += (' For the record only, from the invalid re-run%s: %s - not a main reference and not a decision; the cross-pin difference '
              'is not read for an invalid job.') % ('s' if len(bad) > 1 else '', '; '.join(invalid_note(o, verd) for o in bad))
    return s


def entry_text(outs):
    verd = verdicts()
    names = ', '.join(verd[o['dev']]['label'] for o in outs)
    L = ['#### Round 30 - the sync bench: the verdict on %s (written <NOW>)' % names, '']
    L.append('Every number below is read from the device\'s own job log (%s); the rule is Part A "Round 30", applied as written. `main` = main '
             'as it stands (skippy `db181d1a`, llama.cpp pin `918fe468`, main\'s queue); `main + ported` = the same plus the fourteen campaign '
             'queue entries and the fourteen portable patches (bundle `%s`).' % (', '.join('`record/results/%s`' % o['file'] for o in outs), BUNDLE))
    L += ['', '| device (job) | main (`old`) | main + ported (`sync`) | `sync` against `main`: paired mean, se, pairs in favour, robust gain | '
          'one ids value (draft n / accepted) | the node when the timed phase began | decision |',
          '|---|---:|---:|---|---|---|---|']
    for o in outs:
        h, v3 = o['h1'], o['v3']
        acc = sorted({tuple(x) for t, x in o['v2']['draft_n_and_accepted_per_run'].items() if not t.startswith('warmup')})
        node = ('settled after %s s, 1-min load %s' % (v3['settled_after_s'], v3['load_at_start'])) if v3['settled_after_s'] is not None \
            else ('the settle gave up, 1-min load %s' % (v3['load_at_start'],))
        L.append('| %s (`%s`) | %s | %s | %+.3f %%, se %s %%, %d of %d, %+.3f %% | %s (%s) | %s | **%s**%s |' % (
            verd[o['dev']]['label'], o['job'], f3(o['means']['old']), f3(o['means']['sync']), h['mean_gain_pct'],
            'n/a' if h['se_pct'] is None else '%.3f' % h['se_pct'], h['pairs_in_favour'], len(h['pairs']), h['robust_gain_pct'],
            ', '.join(o['v2']['ids']), ' / '.join('%s/%s' % a for a in acc) or '-', node, decision_of(o),
            (' - ' + o['label']) if o.get('label') else ''))
    L.append('')
    for o in outs:
        d, h = decision_of(o), o['h1']
        line = '- *%s, decision by the registered rule:* %s. `sync` against `main` %+.3f %% (se %s %%, %d of %d pairs in favour, robust gain %+.3f %%).' % (
            verd[o['dev']]['label'], d, h['mean_gain_pct'], 'n/a' if h['se_pct'] is None else '%.3f' % h['se_pct'],
            h['pairs_in_favour'], len(h['pairs']), h['robust_gain_pct'])
        if d != 'UNDECIDED':
            line += ' H1 %s; H2 %s.' % ('holds' if h['holds'] else 'is not met', 'holds' if o['h2']['holds'] else 'fails')
        else:
            line += ' Invalid in both jobs: %s (the first job `%s`, its re-run `%s`).' % ('; '.join(o['invalid_because']) or 'see the verdict output', o['first_job'], o['job'])
        if o.get('label'):
            line += ' Label: "%s".' % o['label']
        if d == 'REVERT' and h['mean_gain_pct'] > 0:
            line += (' NOTE, written with the verdict and changing no reading: this REVERT rests on the standard-error clause alone (H2 asks for '
                     'se <= 0.3 %%); the paired mean is positive on %d of %d pairs. The rule is applied as written; whether that clause was '
                     'written for effects near 1 %% is the operator\'s call (flagged in the pass report).' % (h['pairs_in_favour'], len(h['pairs'])))
        L.append(line)
        if o['valid']:
            L.append('  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value over the whole job%s; '
                     'arm spreads %s %% (`old`) and %s %% (`sync`); the proof lines (`IQ2XXS_MV_TUNING`, `MUL_MV_ID_TUNING`) in all 6 `sync` runs and in no `old` run.' % (
                         '' if o['v2']['equals_the_old_base_reference'] else ' - a value new on this pin, which V2 does not count a failure',
                         o['v4']['spread_pct']['old'], o['v4']['spread_pct']['sync']))
    L.append(h0_text(outs, verd))
    L.append('- *What follows:* ' + ' '.join('%s: %s' % (verd[o['dev']]['label'], WHAT_FOLLOWS[decision_of(o)]) for o in outs))
    L.append('- The standing numbers of the lab table do not change in this round; the main-pin block of the table (`main` = the `old` mean, `main + ported` = the '
             '`sync` mean, read from the result file named above) carries one row per device of this entry. Nothing is merged and no pull request is opened by this.')
    return '\n'.join(L)


def note_for(o, d):
    verd = verdicts()
    h = o['h1']
    if d == 'UNDECIDED':
        body = 'round 30: UNDECIDED - the job and its one re-run are both invalid (%s); nothing is kept or reverted' % ('; '.join(o['invalid_because']) or 'see Part B')
    else:
        tail = {('KEPT', True): '; the 28 entries are proposed for llama_cpp/patches for this generation; the main reference is the sync mean',
                ('NEUTRAL', True): '; the entries are proposed as build inputs only; the main reference is the old mean',
                ('REVERT', True): '; the ported set is not proposed for this generation; the next round splits it; the main reference is the old mean'}[(d, True)]
        body = 'round 30: %s - sync against main %+.3f %% (se %s %%, %d of 6 pairs, robust %+.3f %%)%s' % (
            d, h['mean_gain_pct'], 'n/a' if h['se_pct'] is None else '%.3f' % h['se_pct'], h['pairs_in_favour'], h['robust_gain_pct'], tail)
    if d == 'REVERT' and h['mean_gain_pct'] > 0:
        body += ('; NOTE: the REVERT rests on the standard-error clause alone (se above 0.3 %%) while the paired mean is positive on %d of 6 pairs - '
                 'the rule as written, flagged to the operator' % h['pairs_in_favour'])
    if o.get('label'):
        body += '; the %s is labelled "%s"' % ('re-run' if d == 'UNDECIDED' else 'job', o['label'])
    return body


def changes_for(outs):
    verd = verdicts()
    out = {}
    for o in outs:
        d = decision_of(o)
        # reference_arm is null for UNDECIDED: an invalid job establishes no main reference (the lab table prints 'none (invalid job)')
        out[o['dev']] = {'file': o['file'], 'job': o['job'], 'decision': d, 'reference_arm': {'KEPT': 'sync', 'NEUTRAL': 'old', 'REVERT': 'old'}.get(d),
                         'label': verd[o['dev']]['label'], 'label_note': o.get('label'), 'note': note_for(o, d)}
    return out


def ledger_has(dev, jid):
    for line in open(LEDGER):
        d = json.loads(line)
        if d.get('id') == 'fleet-r30' and d.get('device') == dev and str(d.get('jobs', '')).startswith(jid) and str(d.get('status', '')).startswith('ROUND_30_'):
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
        p = '%s/entry-r30-verdicts-%s.md' % (ENTRIES, now)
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
            lines.append({'id': 'fleet-r30', 'status': 'ROUND_30_%s' % d, 'device': o['dev'], 'jobs': o['job'],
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
    mp = verd.setdefault('main_pin', {})
    new = {k: v for k, v in changes.items() if not mp.get(k, {}).get('decision')}
    if new:
        mp.update(new)
        verd['_main_pin'] = ('Round 30, the sync bench (llama.cpp pin 918fe468): per device the result file, the decision by the rule as written, and '
                             'which arm is the main reference on the new pin (sync when KEPT, old when NEUTRAL or REVERT, null when UNDECIDED: an invalid job establishes no main '
                             'reference). tools/table.py reads the numbers from the '
                             'result files; the standing numbers of the first block do not change in this round.')
        if any(x.get('operator_decision') for x in mp.values()):
            # the operator's decision of 2026-12-10T20:12Z stands BESIDE the rule's verdict (tools/m5pro_operator_decision.py); a later
            # write of this key must not drop its description
            verd['_main_pin'] += (' Since 2026-12-10T20:12Z an entry can carry `operator_decision`: a decision the OPERATOR took beside the rule '
                                  '(m5pro-a and m5pro-b: the ported set is proposed for GPU family 10); `decision`, `reference_arm` and the '
                                  'numbers stay what the rule as written gives, and `label_note` is what the lab table prints in its Label column.')
        dump_verdicts(verd)
        done.append('verdicts.json main_pin: ' + ', '.join('%s=%s' % (k, v['decision']) for k, v in sorted(new.items())))
    if run_table:
        r = subprocess.run(['/usr/bin/python3', TABLE, '--write'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert r.returncode == 0 and "Main's pin - the sync bench (round 30)" in open(LABTABLE).read(), \
            'the lab table has no main-pin block (rc %s): %s' % (r.returncode, r.stdout[-600:])
        done.append('record/LAB-TABLE.md rewritten with the main-pin block')
    return done


def selftest():
    """The write path on a built r30-shaped case (from r30_verdict.fixture), in a temporary copy of the record."""
    global VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE
    import ablog
    ok = True
    real = (VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE)   # taken BEFORE anything is redirected

    def sha(path):
        import hashlib
        return hashlib.sha256(open(path, 'rb').read()).hexdigest()

    before = {p: sha(p) for p in REAL}

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-80s %s' % (name, 'OK' if cond else 'FAIL'))
        if not cond and detail:
            print('    %s' % (detail,))

    tmp = tempfile.mkdtemp(prefix='r30-closeout-')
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
    VERDICTS, LEDGER, FLEET, ENTRIES, TABLE, RECORD_ENTRY, LABTABLE = (tmp + '/record/verdicts.json', tmp + '/record/ledger-fleet.jsonl', tmp + '/record/FLEET.md',
                                                                         tmp + '/recovery-src', tp, rep, tmp + '/record/LAB-TABLE.md')
    assert FLEET not in REAL and all(REAL)
    # the TEMPORARY copy starts without a main-pin block: three devices are recorded in the real one since 11:45Z, and the five built
    # cases must all be new here (the real file is not touched - it is hashed before and after)
    v = json.load(open(VERDICTS))
    v.pop('main_pin', None)
    v.pop('_main_pin', None)
    dump_verdicts(v)
    # ...and without the real round-30 verdict entries of Part B (that of the M2 Air since 14:45Z, that of the M1 Ultra since 15:46Z):
    # record() skips an entry whose heading it finds already present, and the all-UNDECIDED built case carries the M1 Ultra's heading
    # (the self-test FAILED on that from 15:46Z on, until this repair; the real file is not touched)
    mark = '\n---\n\n# Part A: recovered text'
    fh, ft = open(FLEET).read().split(mark)
    kept, skipping = [], False
    for line in fh.split('\n'):
        if line.startswith('#'):
            skipping = line.startswith('#### Round 30 - the sync bench: the verdict on ')
        if not skipping:
            kept.append(line)
    open(FLEET, 'w').write('\n'.join(kept) + mark + ft)
    n_removed = len(fh.split('\n')) - len(kept)
    saved = (V.jobs_for, V.result_path, V.L, V.standing_number)
    try:
        ab = json.load(open(ROOT + '/record/results/fleet-r27-m5pro-b.json'))['ab']
        arms = ab['arms']
        src_log = ablog.lines(ROOT + '/job-logs/job_3yhjk7x41fa0a7r.log')
        _, j0, j1 = ablog.result_json(src_log)
        head = [s for i, s in enumerate(src_log) if not (j0 <= i <= j1) and not s.startswith('NLMARK ') and 'defaults' not in s
                and not V.RAW.match(s) and not V.PROOF.search(s)]
        raw = {}
        for s in src_log:
            m = V.RAW.match(s)
            if m:
                raw[m.group(1)] = m.group(2)
        tags = V.proof_tags(ROOT + '/job-logs/job_3yhjk7x41fa0a7r.log')
        fx = {}
        for name, kw in (('kept', dict(mode='const_gain', gain=2.0)), ('neutral', dict(mode='const_gain', gain=0.2)),
                         ('revert', dict(mode='const_gain', gain=-1.0)), ('busy', dict(mode='const_gain', gain=0.2, busy=True)),
                         ('revert_pos', dict(mode='gains', gain=[16.3, 18.3, 13.7, 13.7, 13.8, 13.9])),
                         ('undecided', dict(mode='const_gain', gain=0.2, break_spread=True, busy=True))):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            fx[name] = V.fixture(d, head, raw, tags, arms['old'], arms['stock'], ab, tags['warmup-stock'], **kw)
        # the result files stand where the real ones do (record/results/fleet-r30-<device>.json): tools/table.py reads them from there by name
        plan = {}
        for dev, name in (('m5pro-a', 'kept'), ('m5pro-b', 'neutral'), ('m6b', 'revert'), ('m2air', 'busy'), ('m3ultra', 'revert_pos'),
                          ('m1ultra', 'undecided')):
            res_p = tmp + '/record/results/fleet-r30-%s.json' % dev
            shutil.copy(fx[name][0], res_p)
            plan[dev] = (res_p, fx[name][1])
        # the M1 Ultra case is the invalid RE-RUN of its first job: by the rule as written that is UNDECIDED (never a second re-run)
        V.jobs_for = lambda dev: ({'id': 'job_fix_' + dev, 'name': V.NAME % dev}, 'job_first_' + dev, dev == 'm1ultra')
        V.result_path = lambda j: plan[j['id'][len('job_fix_'):]][0]
        V.L = tmp + '/L/'
        os.makedirs(V.L)
        for dev, (res_p, log_p) in plan.items():
            shutil.copy(log_p, V.L + 'job_fix_%s.log' % dev)
        V.standing_number = lambda dev: 100.0
        print('the write path on six built cases (KEPT, NEUTRAL, REVERT, a busy node, a wide-standard-error REVERT on a positive mean, and an invalid re-run = UNDECIDED), in a temporary copy:')
        outs, pending, invalid_first, already = gather(list(plan))
        chk('six decisions gathered, none pending, none an invalid first job', len(outs) == 6 and not pending and not invalid_first and not already)
        chk('decisions KEPT / NEUTRAL / REVERT / NEUTRAL / REVERT / UNDECIDED',
            [decision_of(o) for o in outs] == ['KEPT', 'NEUTRAL', 'REVERT', 'NEUTRAL', 'REVERT', 'UNDECIDED'])
        und = outs[5]
        chk('the UNDECIDED case is an invalid re-run (V4 spread) labelled "lower bound (node busy)"',
            (not und['valid']) and und['is_rerun'] and und['invalid_because'] == ['V4 spread'] and und['label'] == 'lower bound (node busy)', und)
        h0 = lambda t: next(l for l in t.split('\n') if l.startswith('- *H0'))
        blank = lambda t: re.search(r':\* \. |is +- a |; \. |\. \.|\(\)|` `', t)
        tu = entry_text([und])
        hu = h0(tu)
        chk('an entry of UNDECIDED devices only: H0 says that no main reference is established, quotes the means for the record, reads no cross-pin difference',
            'none is established here - an invalid job establishes no main reference' in hu
            and 'For the record only, from the invalid re-run: the M1 Ultra reads `main` 101.922 and `main + ported` ' in hu
            and 'its re-run labelled "lower bound (node busy)"' in hu and 'the cross-pin difference is not read for an invalid job.' in hu, hu)
        chk('the all-UNDECIDED entry carries no blank fragment', not blank(tu), blank(tu) and blank(tu).group(0))
        text = entry_text(outs)
        hh = h0(text)
        chk('a mixed entry: H0 keeps the five valid references and differences, then the explicit sentence for the UNDECIDED device',
            hh.count(' - a cross-pin difference, never a lever.') == 1 and hh.count('+1.922 %') == 5 and hh.count('101.922') == 6
            and 'No main reference is established on the M1 Ultra: the job and its one re-run are both invalid.' in hh
            and 'For the record only, from the invalid re-run: the M1 Ultra reads' in hh, hh)
        chk('the mixed entry carries every number and the decisions', all(k in text for k in ('**KEPT**', '**NEUTRAL**', '**REVERT**', '**UNDECIDED**',
            'lower bound (node busy)', '+2.000 %', '-1.000 %', '(55/55)', '+14.950 %')) and not blank(text))
        chk('the standard-error note stands on the positive-mean REVERT only (once)', text.count('this REVERT rests on the standard-error clause alone') == 1)
        import copy
        o0 = copy.deepcopy(outs[0])
        o0['h0']['cross_pin_difference_pct'] = None
        hn = h0(entry_text([o0]))
        chk('a valid device without a standing number: no blank difference fragment',
            'is not read (no standing number with a result file).' in hn and not blank(hn), hn)
        n_ledger = len(open(LEDGER).read().splitlines())
        done_u = record([und], changes_for([und]))       # the case of the pass of 14:30Z: an entry of UNDECIDED devices only
        chk('the all-UNDECIDED entry is recorded in four steps (entry, ledger, verdicts, table)', len(done_u) == 4)
        done = record(outs[:5], changes_for(outs[:5]))   # an entry of valid devices only
        chk('four steps done (entry, ledger, verdicts, table)', len(done) == 4)
        rec = open(FLEET).read()
        import calendar

        def stamped(names):
            # the LAST heading of this name: the real record holds earlier entries of the same name with old timestamps (that of the M1
            # Ultra since 15:46:24Z), so the first match is not the entry written here - the one written here is the last in Part B
            ms = re.findall(re.escape('#### Round 30 - the sync bench: the verdict on %s (written ' % names) +
                            r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\)', rec)
            return bool(ms) and abs(time.time() - calendar.timegm(time.strptime(ms[-1], '%Y-%m-%dT%H:%M:%SZ'))) < 60
        names = ', '.join(json.load(open(VERDICTS))[d]['label'] for d in list(plan)[:5])   # the devices in the order they were asked for
        chk('both Part B entries are in the record with real timestamps, their devices in the asked order', stamped('M1 Ultra') and stamped(names), rec[-1800:])
        lines = [json.loads(x) for x in open(LEDGER).read().splitlines()[n_ledger:]]
        und_line = next((x for x in lines if x['device'] == 'm1ultra'), {})
        chk('six ledger lines, one per device, sorted keys, statuses right, the re-run named', len(lines) == 6 and sorted(x['status'] for x in lines) ==
            ['ROUND_30_KEPT', 'ROUND_30_NEUTRAL', 'ROUND_30_NEUTRAL', 'ROUND_30_REVERT', 'ROUND_30_REVERT', 'ROUND_30_UNDECIDED'] and all(x['id'] == 'fleet-r30' for x in lines)
            and 'job_fix_m1ultra is the jy rerun of job_first_m1ultra' in und_line.get('context', ''))
        mp = json.load(open(VERDICTS))['main_pin']
        chk('verdicts.json main_pin: reference_arm sync only for the KEPT device, none for the UNDECIDED device', mp['m5pro-a']['reference_arm'] == 'sync' and all(
            mp[d]['reference_arm'] == 'old' for d in ('m5pro-b', 'm6b', 'm2air', 'm3ultra')) and mp['m1ultra']['reference_arm'] is None
            and mp['m1ultra']['decision'] == 'UNDECIDED' and 'both invalid (V4 spread)' in mp['m1ultra']['note']
            and 'the re-run is labelled "lower bound (node busy)"' in mp['m1ultra']['note']
            and 'standard-error clause alone' in mp['m3ultra']['note'] and 'standard-error clause alone' not in mp['m6b']['note'])
        chk('the standing block of verdicts.json is untouched', all(mp[d] for d in plan) and '_main_pin' in json.load(open(VERDICTS)))
        tab = open(tmp + '/record/LAB-TABLE.md').read()
        chk('the lab table keeps its standing block and gains the main-pin block', '| M1 Ultra | 68.83 | 71.73 |' in tab and "Main's pin - the sync bench (round 30)" in tab and tab.count('| **') == 0 and all(
            k in tab for k in ('| KEPT |', '| NEUTRAL |', '| REVERT |', 'lower bound (node busy)')))
        rows = [l for l in tab.split('\n') if l.startswith('| ') and ' | UNDECIDED | ' in l]
        chk('the lab table gives the UNDECIDED device no main reference, and every decided device a numeric one', len(rows) == 1 and rows[0].startswith('| M1 Ultra | 101.922 | ')
            and ' | none (invalid job) | UNDECIDED | lower bound (node busy) |' in rows[0] and all(
                re.search(r'\| [0-9.]+ \| (?:KEPT|NEUTRAL|REVERT) \|', l) for l in tab.split('\n') if re.search(r'\| [0-9.]+ \| (?:KEPT|NEUTRAL|REVERT) \|', l) or
                re.search(r'\| (?:KEPT|NEUTRAL|REVERT) \|', l)), tab[-1500:])
        outs2, pending2, invalid2, already2 = gather(list(plan))
        chk('a second run finds all six recorded and writes nothing', already2 == list(plan) and not outs2 and not pending2 and not invalid2)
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
    outs, pending, invalid_first, already = gather(want)
    for o in pending:
        print('%-9s %s' % (o['dev'], o['state']))
    for dev in already:
        print('%-9s already recorded: %s' % (dev, verdicts()['main_pin'][dev]['decision']))
    for o in invalid_first:
        print('%-9s INVALID on the first job (%s): ONE `jy rerun %s` is allowed, never a second submit; nothing is recorded' % (
            o['dev'], '; '.join(o['invalid_because']), o['job']))
    if not outs:
        print('no device has a round-30 decision to record')
        return 0
    print()
    print(entry_text(outs).replace('<NOW>', '<write time>'))
    changes = changes_for(outs)
    print()
    for dev, c in sorted(changes.items()):
        print('verdicts.json main_pin[%s]: %s' % (dev, json.dumps(c, sort_keys=True)))
    if not write:
        print()
        print('dry run - nothing written; re-run with --write to record')
        return 0
    for d in record(outs, changes):
        print(d)
    return 0


if __name__ == '__main__':
    sys.exit(main())
