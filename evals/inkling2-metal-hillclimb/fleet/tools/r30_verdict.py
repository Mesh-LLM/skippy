#!/usr/bin/python3
"""r30_verdict.py - apply the round-30 pre-registered rule (the sync bench), AS WRITTEN, to each device.

usage: r30_verdict.py [<device> ...]       default: the six devices of round 30; prints the verdict; writes nothing
       r30_verdict.py --selftest           checks the computation against recorded numbers and on built r30-shaped cases

The rule is Part A '## Round 30' of record/FLEET.md (pre-registered 2026-12-10T10:53:45Z, before any submit). This tool
only computes and prints; the recording (Part B, ledger, verdicts.json, table.py, MLflow, gbrain) is done by the close-out
pass from its output. A device's job is the first job of recovery-src/r30-submit.json, or its `jy rerun` when one exists.

  proof  every `sync` run prints the tuning lines of the ported knobs (IQ2XXS_MV_TUNING and MUL_MV_ID_TUNING, the
         KNOBPROOF block); the `old` runs print none; a `sync` run without its proof line invalidates the job
  V1     `ab rc=0`; the candidate binaries differ from the old; one record per run; 12 timed records (6 per arm) besides
         the warm-ups
  V2     all runs of a job share ONE ids value, recorded (it need not equal 280359ac9279c7e0 on this pin; a different
         value is reported with draft_n / draft_n_accepted and is not a failure; two values -> invalid)
  V3     the settle record and the loads at both ends are part of the result; a settle that gave up -> the job is
         labelled 'lower bound (node busy)' (a label, not an invalidity)
  V4     each arm's spread at most 12 %, otherwise invalid for the decision
  H0     the `old` mean is the device's MAIN REFERENCE on the new pin, no threshold (`old / standing - 1` is a cross-pin
         difference, never a lever)
  H1     `sync` against `old`, pairs 1-6: paired mean >= +1.0 %, se <= 0.3 %, >= 5 of 6 pairs in favour, robust gain
         >= +1.0 %
  H2     paired mean > -0.5 % with se <= 0.3 %
  decision, on a valid job: KEPT (H1 and H2); NEUTRAL (H2 only); REVERT (H2 fails). An invalid job: ONE `jy rerun`,
         read by the same rules; invalid twice -> UNDECIDED.
"""
import json
import os
import re
import statistics
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
sys.path.insert(0, ROOT + '/tools')
import ablog  # noqa: E402

R = ROOT + '/record/results/'
L = ROOT + '/job-logs/'
OLD_IDS = '280359ac9279c7e0'
TUNING = ('IQ2XXS_MV_TUNING', 'MUL_MV_ID_TUNING')
BIN_DIFFER = 'candidate binaries differ from the fixed stack'
TIMED = {'old': ['old-d7'] + ['old-d7-r%d' % i for i in range(2, 7)],
         'sync': ['new-sync-d7'] + ['new-sync-d7-r%d' % i for i in range(2, 7)]}
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\)')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\)')
NODE_LINE = re.compile(r'\] node: (.*)  load: ([0-9. ]+)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9. ]+); thermal record: (.*)$')
PROOF = re.compile(r'KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
NAME = 'skippy-inkling2-ab15-fleet-r30-sync-%s-e2416e016c21'
DEVS = ['m5pro-a', 'm5pro-b', 'm1ultra', 'm2air', 'm3ultra', 'm6b']


def r3(x):
    return round(float(x), 3)


def paired_gains(arm_runs, ref_runs, arm_pre, ref_pre):
    """Paired per-run gains (%) of the arm against the reference, run rK against run rK, in run order."""
    gains = []
    for k in sorted(arm_runs):
        rk = ref_pre + k[len(arm_pre):]
        if rk in ref_runs:
            gains.append(100.0 * (arm_runs[k] / ref_runs[rk] - 1.0))
    return gains


def mean_se(gains):
    m = statistics.mean(gains)
    se = statistics.stdev(gains) / len(gains) ** 0.5 if len(gains) > 1 else None
    return m, se


def proof_tags(log_path):
    """KNOBPROOF tag -> the tuning lines of that run's server log ([] = the run printed none)."""
    tags = {}
    for line in open(log_path, errors='replace'):
        m = PROOF.search(line)
        if m:
            tags[m.group(1)] = [s.strip() for s in m.group(2).split(' ; ') if s.strip()]
    return tags


def jobs_for(dev):
    """(the job to read, its id, whether it is a re-run) for a device: the first job, or its `jy rerun` when one exists."""
    first = json.load(open(ROOT + '/recovery-src/r30-submit.json'))[dev]['job']
    jobs = json.load(open(ROOT + '/fleet-jobs-all.json'))
    reruns = [j for j in jobs if j.get('rerun_of') == first]
    jid = reruns[-1]['id'] if reruns else first
    return next((j for j in jobs if j['id'] == jid), {'id': jid, 'name': NAME % dev, 'rerun_of': first if reruns else None}), first, bool(reruns)


def result_path(j):
    import reduce
    return R + reduce.result_name(j)


def standing_number(dev):
    """The device's standing number: the arm named in record/verdicts.json, read from its result file."""
    v = json.load(open(ROOT + '/record/verdicts.json'))[dev]
    return json.load(open(R + v['file']))['ab']['arms'][v['arm']]['mean_tps'] if v.get('file') else None


def verdict_for(dev, jid, res_path=None, log_path=None, standing=None):
    out = {'dev': dev, 'job': jid}
    res_path = res_path or R + 'fleet-r30-%s.json' % dev
    log_path = log_path or L + '%s.log' % jid
    if not os.path.exists(res_path) or not os.path.exists(log_path):
        out['state'] = 'NOT REDUCED YET (jobs_status.py, save_logs.sh, then reduce.py --write %s)' % jid
        return out
    result = json.load(open(res_path))
    ab = result.get('ab')
    if not ab or 'arms' not in ab or 'old' not in ab['arms'] or 'sync' not in ab['arms']:
        out['state'] = 'INVALID (the log carries no A/B block with the arms old and sync)'
        out['kind'] = result.get('kind')
        out['valid'] = False
        return out
    arms = ab['arms']
    ls = ablog.lines(log_path)
    text = '\n'.join(ls)
    out['file'] = os.path.basename(res_path)
    out['machine'] = result.get('machine')

    # ---- proof: the ported knobs ran in every sync run, in no old run
    tags = proof_tags(log_path)
    sync_missing = [t for t in TIMED['sync'] if t not in tags or not all(any(k in ln for ln in tags[t]) for k in TUNING)]
    old_leak = [t for t in TIMED['old'] if t not in tags or any(k in ln for ln in tags[t])]
    out['proof'] = {'sync_runs_with_proof': 6 - len(sync_missing), 'sync_runs_without_proof': sync_missing,
                    'old_runs_without_tuning_lines': 6 - len(old_leak), 'old_runs_with_a_tuning_line_or_no_line': old_leak,
                    'example_sync_line': next((tags[t] for t in TIMED['sync'] if t in tags), None)}
    proof_ok = not sync_missing and not old_leak

    # ---- V1
    raw = {}
    for s in ls:
        m = RAW.match(s)
        if m:
            raw.setdefault(m.group(1), []).append(json.loads(m.group(2)))
    fails = [s[:80] for s in ls if s.startswith('FAILRESULT') or s.startswith('FAILTRACE')]
    warm = sorted(ab.get('warmup_tps', {}))
    one_each = bool(raw) and sorted(raw) == sorted(TIMED['old'] + TIMED['sync'] + warm) and all(len(v) == 1 for v in raw.values()) and not fails
    twelve = (set(arms) == {'old', 'sync'} and all(arms[a].get('n') == 6 and set(arms[a]['runs']) == set(TIMED[a]) for a in ('old', 'sync')))
    v1 = [('ab rc=0', ab.get('ab_rc') == 'ab rc=0'),
          ('the candidate binaries differ from the old', BIN_DIFFER in text),
          ('one record per run (%d records: 12 timed + %d warm-up)' % (len(raw), len(warm)), one_each),
          ('12 timed records, 6 per arm', twelve)]
    out['v1'] = v1
    out['done_line'] = ab.get('done_line')
    out['reps_per_run'] = sorted({r.get('reps') for v in raw.values() for r in v})
    v1_ok = all(ok for _, ok in v1)

    # ---- V2: one ids value over every run of the job
    vals = sorted({str(x) for v in raw.values() for r in v for x in (r.get('ids_sha') or ['None'])})
    ids_ok = bool(raw) and vals != ['None'] and len(vals) == 1
    acc = {}
    for t, v in sorted(raw.items()):
        acc[t] = [v[0].get('draft_n'), v[0].get('draft_n_accepted')]   # as in the harness summary: [draft_n, draft_n_accepted]
    out['v2'] = {'ids': vals, 'one_value': ids_ok, 'equals_the_old_base_reference': (vals == [OLD_IDS]) if ids_ok else None,
                 'ids_in_result_file': ab.get('ids'),
                 'draft_n_and_accepted_per_run': acc}
    if ids_ok:
        out['v2']['acceptance_uniform'] = len({tuple(x) for t, x in acc.items() if t in TIMED['old'] + TIMED['sync']}) == 1

    # ---- V3: the settle record and the loads at both ends (a label, not an invalidity)
    settle = [s for s in ls if re.search(r'\] settle: ', s)]
    gave_up = [SETTLE_GAVE_UP.search(s) for s in settle]
    gave_up = [m for m in gave_up if m]
    ok_m = [m for m in (SETTLE_OK.search(s) for s in settle) if m]
    out['v3'] = {'settle': settle[-1] if settle else None,
                 'settled_after_s': int(ok_m[-1].group(1)) if ok_m else None,
                 'load_at_start': ok_m[-1].group(3) if ok_m else (gave_up[-1].group(2) if gave_up else None),
                 'node': next((NODE_LINE.search(s).group(1) for s in ls if NODE_LINE.search(s)), None),
                 'loads_at_start': next((NODE_LINE.search(s).group(2) for s in ls if NODE_LINE.search(s)), None),
                 'loads_at_end': next((END_LINE.search(s).group(1) for s in ls if END_LINE.search(s)), None),
                 'gave_up': bool(gave_up)}
    label = 'lower bound (node busy)' if gave_up else None
    out['label'] = label

    # ---- V4
    spreads = {a: arms[a].get('spread_rel') for a in ('old', 'sync')}
    v4_ok = all(v is not None and v <= 0.12 for v in spreads.values())
    out['v4'] = {'spread_pct': {a: None if v is None else round(100.0 * v, 2) for a, v in spreads.items()}, 'ok': v4_ok}

    valid = v1_ok and proof_ok and ids_ok and v4_ok
    out['valid'] = valid
    out['invalid_because'] = [n for n, ok in v1 if not ok] + (['proof'] if not proof_ok else []) + (['V2 ids'] if not ids_ok else []) + (['V4 spread'] if not v4_ok else [])

    # ---- the arms
    out['means'] = {a: arms[a]['mean_tps'] for a in ('old', 'sync')}
    out['robust_means'] = {a: arms[a]['robust_mean_tps'] for a in ('old', 'sync')}
    out['runs'] = {a: {k: round(v, 3) for k, v in sorted(arms[a]['runs'].items())} for a in ('old', 'sync')}

    # ---- H0: the main reference on the new pin
    out['h0'] = {'main_reference': arms['old']['mean_tps'], 'standing_old_base': standing,
                 'cross_pin_difference_pct': None if not standing else r3(100.0 * (arms['old']['mean_tps'] / standing - 1.0))}

    # ---- H1 / H2: sync against old, pairs 1-6
    g = paired_gains(arms['sync']['runs'], arms['old']['runs'], 'new-sync-', 'old-')
    m, se = mean_se(g)
    robust = 100.0 * (arms['sync']['robust_mean_tps'] / arms['old']['robust_mean_tps'] - 1.0)
    rec = ab.get('pairs', {}).get('vs_old', {}).get('sync', {})
    for name, mine in (('mean_gain_pct', m), ('se_pct', se)):
        if rec.get(name) is not None and mine is not None:
            assert abs(rec[name] - mine) < 0.011, ('reduce.py mismatch', name, rec[name], round(mine, 3))
    pos = sum(1 for x in g if x > 0)
    h1 = (len(g) == 6 and m >= 1.0 and se is not None and se <= 0.3 and pos >= 5 and robust >= 1.0)
    h2 = (len(g) == 6 and m > -0.5 and se is not None and se <= 0.3)
    out['h1'] = {'pairs': [r3(x) for x in g], 'mean_gain_pct': r3(m), 'se_pct': None if se is None else r3(se), 'pairs_in_favour': pos,
                 'robust_gain_pct': r3(robust), 'holds': h1}
    out['h2'] = {'holds': h2}
    if not valid:
        out['decision'] = 'INVALID'
        out['state'] = 'INVALID for the decision (%s): ONE `jy rerun %s`, read by the same rules; invalid twice -> UNDECIDED' % ('; '.join(out['invalid_because']), jid)
    elif h1 and h2:
        out['decision'] = 'KEPT'
        out['state'] = 'VALID: KEPT on the new pin (H1 and H2 hold)'
    elif h2:
        out['decision'] = 'NEUTRAL'
        out['state'] = 'VALID: NEUTRAL (H2 holds, H1 is not met) - the entries are proposed as build inputs only'
    else:
        out['decision'] = 'REVERT'
        out['state'] = 'VALID: REVERT on this device (H2 fails) - the ported set is not proposed for this generation'
    if valid and label:
        out['state'] += '; read with the label "%s"' % label
    return out


def summary(outs):
    done = [o for o in outs if 'decision' in o]
    if not done:
        print('no round-30 result file yet')
        return
    print('DEV       VALID  DECISION  main (old)  main + ported (sync)   H1 mean/se/favour/robust      H2   label')
    for o in outs:
        if 'decision' not in o:
            print('%-9s  %s' % (o['dev'], o['state']))
            continue
        h = o['h1']
        print('%-9s  %-5s  %-8s  %9.3f  %19.3f   %+6.3f / %s / %d/6 / %+6.3f   %-4s  %s' % (
            o['dev'], o['valid'], o['decision'], o['means']['old'], o['means']['sync'], h['mean_gain_pct'],
            'n/a' if h['se_pct'] is None else '%.3f' % h['se_pct'], h['pairs_in_favour'], h['robust_gain_pct'],
            o['h2']['holds'], o['label'] or '-'))
    print()
    print('DECISION (the round-30 rule as written), the main-pin block for the lab table:')
    for o in done:
        print('| %s | %s | %s | %s |' % (o['dev'], o['decision'], r3(o['means']['old']), r3(o['means']['sync'])))
    print('(main = the old mean; main + ported = the sync mean; the standing numbers do not change this round)')


def fixture(tmp, head, raw, tags, old, stock, ab, warm_line, mode='as_is', gain=None, break_ids=False, break_proof=False,
            break_spread=False, busy=False):
    """An r30-shaped result file and log for the self-test, built from a recorded r27 job: the `stock` arm becomes `sync`.

    head = that log without its RAWRESULT / NLMARK / KNOBPROOF lines and without its JSON block; raw = tag -> RAWRESULT body;
    tags = its KNOBPROOF tags. mode 'const_gain' replaces the sync runs by the old runs times (1 + gain / 100)."""
    import copy
    new = copy.deepcopy(stock)
    if mode == 'const_gain':
        new['runs'] = {'new-sync-d7' + k[len('old-d7'):]: v * (1.0 + gain / 100.0) for k, v in old['runs'].items()}
    elif mode == 'gains':   # one gain per pair (six numbers), in the order of the old arm's sorted run keys
        new['runs'] = {'new-sync-d7' + k[len('old-d7'):]: old['runs'][k] * (1.0 + g / 100.0) for k, g in zip(sorted(old['runs']), gain)}
    else:
        new['runs'] = {k.replace('new-stock-', 'new-sync-'): v for k, v in new['runs'].items()}
    if break_spread:
        k0 = sorted(new['runs'])[0]
        new['runs'][k0] = new['runs'][k0] * 1.2
    vals = list(new['runs'].values())
    med = statistics.median(vals)
    rob = statistics.mean([v for v in vals if abs(v / med - 1.0) <= 0.10])
    g = paired_gains(new['runs'], old['runs'], 'new-sync-', 'old-')
    m, se = mean_se(g)
    sync_arm = {'depth': 'd7', 'n': 6, 'mean_tps': r3(statistics.mean(vals)), 'best_tps': r3(max(vals)), 'worst_tps': r3(min(vals)),
                'spread_rel': r3((max(vals) - min(vals)) / statistics.mean(vals)), 'runs': new['runs'],
                'robust_mean_tps': r3(rob), 'outlier_runs': []}
    res = {'ab': {'ab_rc': 'ab rc=0', 'done_line': '[10:33:40] done (failed arms: 0)', 'candidate': 'fixture', 'node': ab.get('node'),
                  'ids_identical': True, 'ids': {OLD_IDS: 13}, 'warmup_tps': {'warmup-sync': ab['warmup_tps']['warmup-stock']},
                  'markers': {}, 'arms': {'old': copy.deepcopy(old), 'sync': sync_arm},
                  'pairs': {'vs_old': {'sync': {'n': 6, 'gain_pct': [r3(x) for x in g], 'mean_gain_pct': r3(m), 'se_pct': r3(se),
                                                'pairs_positive': sum(1 for x in g if x > 0),
                                                'robust_gain_vs_ref_robust_pct': r3(100.0 * (rob / old['robust_mean_tps'] - 1.0))}}}}}
    lines = list(head)
    if busy:
        lines = [('[10:25:40] settle: stopped waiting after 2400s (1-min load 1.87, limit 1.5); thermal record: none;'
                  if 'settle:' in s else s) for s in lines]
    for t, body in sorted(raw.items()):
        if 'defaults' in t:
            continue
        d = json.loads(body)
        nt = t.replace('new-stock-', 'new-sync-').replace('warmup-stock', 'warmup-sync')
        d['tag'] = nt
        if nt in new['runs']:
            d['median_tps'] = new['runs'][nt]
        if break_ids and t == 'old-d7-r3':
            d['ids_sha'] = ['0000000000000000']
        lines.append('RAWRESULT result-%s INKLING2_RESULT %s' % (nt, json.dumps(d)))
    for t in TIMED['sync']:
        parts = tags[t.replace('new-sync-', 'new-stock-')]
        if break_proof and t == 'new-sync-d7-r4':
            parts = [x for x in parts if 'MUL_MV_ID_TUNING' not in x]
        lines.append('KNOBPROOF tag=%s %s ' % (t, ' ; '.join(parts)))
    for t in TIMED['old']:
        lines.append('KNOBPROOF tag=%s ' % t)   # on main's queue the old arm prints no tuning line
    lines.append('KNOBPROOF tag=warmup-sync %s ' % warm_line)
    res_p, log_p = os.path.join(tmp, 'res.json'), os.path.join(tmp, 'log.txt')
    open(res_p, 'w').write(json.dumps(res, indent=1, sort_keys=True) + '\n')
    open(log_p, 'w').write('\n'.join(lines) + '\n')
    return res_p, log_p


def selftest():
    import shutil
    import tempfile
    ok = True

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-86s %s' % (name, 'OK' if cond else 'FAIL'))
        if not cond and isinstance(detail, dict):
            for k in ('valid', 'invalid_because', 'decision', 'v1', 'proof', 'v2', 'v4', 'v3', 'h1', 'h2'):
                if k in detail:
                    print('      %s: %s' % (k, json.dumps(detail[k], sort_keys=True)[:400]))

    print('paired gains against the recorded r27 numbers (fleet-r27-m5pro-b.json, job_3yhjk7x41fa0a7r):')
    ab = json.load(open(R + 'fleet-r27-m5pro-b.json'))['ab']
    arms = ab['arms']
    m, se = mean_se(paired_gains(arms['defaults']['runs'], arms['stock']['runs'], 'new-defaults-', 'new-stock-'))
    chk('defaults vs stock +2.163 se 0.448 (recorded)', abs(m - 2.163) < 0.011 and abs(se - 0.448) < 0.011)
    m, se = mean_se(paired_gains(arms['stock']['runs'], arms['old']['runs'], 'new-stock-', 'old-'))
    chk('stock vs old +1.31 se 0.379 (recorded)', abs(m - 1.31) < 0.011 and abs(se - 0.379) < 0.011)

    print('the KNOBPROOF reader on the recorded r27 job log:')
    tags = proof_tags(L + 'job_3yhjk7x41fa0a7r.log')
    chk('20 tags (3 arms x 6 + 2 warm-ups)', len(tags) == 20)
    chk('every defaults run prints both tuning lines', all(all(any(k in ln for ln in tags[t]) for k in TUNING) for t in
                                                         ['new-defaults-d7'] + ['new-defaults-d7-r%d' % i for i in range(2, 7)]))
    chk('every stock run prints the reference iq4_nl line', all(any('kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2' in ln for ln in tags[t]) for t in
                                                             ['new-stock-d7'] + ['new-stock-d7-r%d' % i for i in range(2, 7)]))

    print('r30-shaped cases built from that job (stock becomes sync; the result file and the log are rebuilt):')
    src_log = ablog.lines(L + 'job_3yhjk7x41fa0a7r.log')
    _, j0, j1 = ablog.result_json(src_log)
    head = [s for i, s in enumerate(src_log) if not (j0 <= i <= j1) and not s.startswith('NLMARK ')
            and 'defaults' not in s and not RAW.match(s) and not PROOF.search(s)]
    raw = {}
    for s in src_log:
        mm = RAW.match(s)
        if mm:
            raw[mm.group(1)] = mm.group(2)
    chk('the built log keeps the harness lines (binaries differ, settle, done, ab rc)',
        all(any(k in s for s in head) for k in (BIN_DIFFER, 'settle:', 'done (failed arms: 0)', 'ab rc=0')))

    tmp = tempfile.mkdtemp(prefix='r30-selftest-')
    try:
        def run(name, **kw):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            res_p, log_p = fixture(d, head, raw, tags, arms['old'], arms['stock'], ab, tags['warmup-stock'], **kw)
            return verdict_for('m5pro-b', 'job_x', res_p, log_p, standing=105.45)

        o = run('asis')
        chk('as recorded: valid, REVERT (se 0.379 > 0.3 fails H1 and H2, the rule as written)',
            o['valid'] and o['decision'] == 'REVERT' and abs(o['h1']['mean_gain_pct'] - 1.31) < 0.011, o)
        chk('as recorded: H0 main reference 101.922, cross-pin difference vs 105.45 = -3.344 %',
            abs(o['means']['old'] - 101.922) < 0.001 and abs(o['h0']['cross_pin_difference_pct'] - (-3.344)) < 0.011, o)
        chk('as recorded: one ids value equal to the old-base reference, settled at 1513 s, no label',
            o['v2']['ids'] == [OLD_IDS] and o['v2']['equals_the_old_base_reference'] and not o['label'] and o['v3']['settled_after_s'] == 1513, o)
        chk('as recorded: proof 6/6 in sync, 6/6 clean in old',
            o['proof']['sync_runs_with_proof'] == 6 and o['proof']['old_runs_without_tuning_lines'] == 6, o)
        chk('as recorded: 13 records (12 timed + 1 warm-up), 3 reps per run, draft acceptance 55/55 reported',
            o['v1'][2][0].startswith('one record per run (13 records: 12 timed + 1 warm-up)') and o['reps_per_run'] == [3]
            and o['v2']['draft_n_and_accepted_per_run']['new-sync-d7'] == [55, 55], o)
        o = run('kept', mode='const_gain', gain=2.0)
        chk('every pair +2.0 %: KEPT', o['valid'] and o['decision'] == 'KEPT' and abs(o['h1']['mean_gain_pct'] - 2.0) < 0.01
            and o['h1']['se_pct'] == 0.0 and abs(o['h1']['robust_gain_pct'] - 2.0) < 0.01, o)
        o = run('neutral', mode='const_gain', gain=0.2)
        chk('every pair +0.2 %: NEUTRAL', o['valid'] and o['decision'] == 'NEUTRAL', o)
        o = run('revert', mode='const_gain', gain=-1.0)
        chk('every pair -1.0 %: REVERT', o['valid'] and o['decision'] == 'REVERT' and not o['h2']['holds'], o)
        o = run('big_gain_wide_se', mode='gains', gain=[16.3, 18.3, 13.7, 13.7, 13.8, 13.9])
        chk('pairs +13.7 ... +18.3 % (mean +14.95 %, se 0.79 %, 6 of 6): valid, REVERT by the standard-error clause alone - the rule as written',
            o['valid'] and o['decision'] == 'REVERT' and abs(o['h1']['mean_gain_pct'] - 14.95) < 0.01 and o['h1']['se_pct'] > 0.3
            and o['h1']['pairs_in_favour'] == 6 and not o['h1']['holds'] and not o['h2']['holds'], o)
        o = run('ids', mode='const_gain', gain=2.0, break_ids=True)
        chk('two ids values in one job: INVALID (V2)', (not o['valid']) and o['decision'] == 'INVALID'
            and 'V2 ids' in o['invalid_because'] and len(o['v2']['ids']) == 2, o)
        o = run('proof', mode='const_gain', gain=2.0, break_proof=True)
        chk('a sync run without its MUL_MV_ID tuning line: INVALID (proof)', (not o['valid']) and 'proof' in o['invalid_because']
            and o['proof']['sync_runs_without_proof'] == ['new-sync-d7-r4'], o)
        o = run('spread', mode='const_gain', gain=2.0, break_spread=True)
        chk('one arm spread above 12 %: INVALID (V4)', (not o['valid']) and 'V4 spread' in o['invalid_because'], o)
        o = run('busy', mode='const_gain', gain=2.0, busy=True)
        chk('settle gave up: still valid, labelled "lower bound (node busy)", load 1.87 recorded',
            o['valid'] and o['decision'] == 'KEPT' and o['label'] == 'lower bound (node busy)' and o['v3']['load_at_start'] == '1.87', o)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


def main():
    if '--selftest' in sys.argv:
        return selftest()
    want = [a for a in sys.argv[1:] if not a.startswith('-')] or DEVS
    outs = []
    for dev in want:
        j, first, is_rerun = jobs_for(dev)
        o = verdict_for(dev, j['id'], result_path(j), standing=standing_number(dev))
        o['first_job'] = first
        o['is_rerun'] = is_rerun
        outs.append(o)
    for o in outs:
        print(json.dumps(o, indent=1, sort_keys=True))
        print()
    summary(outs)
    return 0


if __name__ == '__main__':
    sys.exit(main())
