#!/usr/bin/python3
"""r31_verdict.py - apply the round-31 pre-registered rule (the remaining port), AS WRITTEN, to each device.

usage: r31_verdict.py [<device> ...]       default: the six devices of round 31; prints the verdict; writes nothing
       r31_verdict.py --selftest           checks the computation against recorded numbers and on built r31-shaped cases

The rule is Part A '## Round 31' of record/FLEET.md (pre-registered 2026-12-10T20:30:15Z, before any code). This tool only
computes and prints; the recording (Part B, ledger, verdicts.json, table.py, MLflow, gbrain) is done by the close-out pass.
A device's job is the first job of recovery-src/r31-submit.json, or its `jy rerun` when one exists.

  arms   `sync` = the round-30 stack (the harness's old-d7 runs); `full` = the same + the seven ported patches (new-full-d7 runs)
  proof  every `full` run prints the two proof lines of the port (`inkling2 widths:`, `spec draft-dspark: no-logits default
         active`), carried into the job log by the command's KNOBPROOF grep; no `sync` run prints either; anything else
         invalidates the job
  V1     `ab rc=0`; the candidate binaries differ; one record per run; 12 timed records (6 per arm) besides the warm-ups
  V2     the six runs of an arm share ONE ids value (recorded with draft_n / draft_n_accepted; it need not equal
         280359ac9279c7e0 on this pin); two values within one arm -> invalid
  V3     the settle record and the loads at both ends are part of the result; a settle that gave up -> 'lower bound (node busy)'
  V4     each arm's spread at most 12 %. ONE dipped run per job is tolerated and reported: a run more than 25 % below its arm's
         median when the arm's other five runs lie within 12 % of each other and the node's load and thermal records are clean
         (reading fixed before any submit, Part B: a settle that reached its load limit, a 1-min load at the end of the timed
         phase below that limit, and thermal records whose every clause starts with 'No '); it is excluded with its pair and the
         arm's spread is read on the five. A second dipped run -> invalid. With five pairs, '5 of 6' reads '4 of 5'.
  H0     the means of `sync` and `full` against the standing number (cross-pin differences, never levers)
  H1     `full` against `sync`: paired mean >= +1.0 %; se <= max(0.3 %, paired mean / 5); >= 5 of 6 pairs in favour (4 of 5);
         robust gain >= +1.0 %
  H2     paired mean > -0.5 %, or not distinguishable from zero (within three standard errors of it)
  decision, on a valid job: KEPT (H1 and H2 hold, one ids value); NEUTRAL (H2 only); REVERT (H2 fails, or the two arms give
         two ids values, whatever the speed). An invalid job: ONE `jy rerun`, read by the same rules; invalid twice -> UNDECIDED.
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
BIN_DIFFER = 'candidate binaries differ from the fixed stack'
TIMED = {'sync': ['old-d7'] + ['old-d7-r%d' % i for i in range(2, 7)],
         'full': ['new-full-d7'] + ['new-full-d7-r%d' % i for i in range(2, 7)]}
PRE = {'sync': 'old-', 'full': 'new-full-'}
ARM_KEY = {'sync': 'old', 'full': 'full'}       # the result file's arm names (tools/reduce.py)
PROOF_1 = 'inkling2 widths:'
PROOF_2 = 'spec draft-dspark: no-logits default active (SKIPPY_DSPARK_NO_LOGITS=0 restores the logits)'
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\); thermal record: (.*)$')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\); thermal record: (.*)$')
NODE_LINE = re.compile(r'\] node: (.*)  load: ([0-9. ]+)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')
PROOF = re.compile(r'^KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
DEVS = ['m1ultra', 'm2air', 'm3ultra', 'm5pro-a', 'm5pro-b', 'm6b']


class CrossCheck(AssertionError):
    """reduce.py's recorded pair statistics disagree with the recomputation from the same runs: the file is not read as written."""


def bid():
    import glob
    ms = [q for q in glob.glob(ROOT + '/recovery-src/bundles/*/MANIFEST.json') if json.load(open(q)).get('round') == 'r31-full']
    assert len(ms) == 1, 'expected exactly one round-31 manifest, found %d' % len(ms)
    return json.load(open(ms[0]))['bundle']


NAME = 'skippy-inkling2-ab15-fleet-r31-full-%s-' + bid()


def r3(x):
    return round(float(x), 3)


def paired_gains(arm_runs, ref_runs, skip=()):
    """Paired per-run gains (%) of `full` against `sync`, run rK against run rK, in run order; a skipped suffix drops its pair."""
    gains = []
    for k in sorted(arm_runs):
        suf = k[len(PRE['full']):]
        if suf in skip:
            continue
        rk = PRE['sync'] + suf
        if rk in ref_runs:
            gains.append(100.0 * (arm_runs[k] / ref_runs[rk] - 1.0))
    return gains


def mean_se(gains):
    m = statistics.mean(gains)
    se = statistics.stdev(gains) / len(gains) ** 0.5 if len(gains) > 1 else None
    return m, se


def robust(vals):
    med = statistics.median(vals)
    return statistics.mean([v for v in vals if abs(v / med - 1.0) <= 0.10])


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals)


RECORDED = {'m3ultra': ('fleet-r30-m3ultra.json', 'job_8zgegqrdxas5g8m', 152.987),
            'm5pro-a': ('fleet-r30-m5pro-a.json', 'job_n4n2yjk1ntsr73v', 105.94)}   # the self-tests' sources: a recorded round-30 device


def recorded(dev):
    """(the result's A/B block, the job log's lines, the standing number) of a recorded round-30 device."""
    f, j, st = RECORDED[dev]
    return json.load(open(R + f))['ab'], ablog.lines(L + j + '.log'), st


def proof_tags(log_path):
    """KNOBPROOF tag -> the proof lines of that run's server log ([] = the run printed none; a missing tag = no server log)."""
    tags = {}
    for line in ablog.lines(log_path):
        m = PROOF.match(line)
        if m:
            tags[m.group(1)] = [s.strip() for s in m.group(2).split(' ; ') if s.strip()]
    return tags


def thermal_clean(text):
    """The reading fixed before any submit: every clause of the record starts with 'No '."""
    clauses = [c.strip() for c in (text or '').split(';') if c.strip()]
    return bool(clauses) and all(c.startswith('No ') for c in clauses)


def jobs_for(dev):
    """(the job to read, its id, whether it is a re-run) for a device: the first job, or its `jy rerun` when one exists."""
    if not os.path.exists(ROOT + '/recovery-src/r31-submit.json'):
        return None, None, False
    first = json.load(open(ROOT + '/recovery-src/r31-submit.json'))[dev]['job']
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
    res_path = res_path or R + 'fleet-r31-%s.json' % dev
    log_path = log_path or L + '%s.log' % jid
    if not os.path.exists(res_path) or not os.path.exists(log_path):
        out['state'] = 'NOT REDUCED YET (jobs_status.py, save_logs.sh, then reduce.py --write %s)' % jid
        return out
    result = json.load(open(res_path))
    ab = result.get('ab')
    if not ab or 'arms' not in ab or 'old' not in ab['arms'] or 'full' not in ab['arms']:
        out['state'] = 'INVALID (the log carries no A/B block with the arms old and full)'
        out['kind'] = result.get('kind')
        out['valid'] = False
        return out
    arms = ab['arms']
    ls = ablog.lines(log_path)
    text = '\n'.join(ls)
    out['file'] = os.path.basename(res_path)
    out['machine'] = result.get('machine')

    # ---- proof: the two lines in every full run, in no sync run
    tags = proof_tags(log_path)

    def has(t, s):
        return t in tags and any(s in ln for ln in tags[t])
    full_missing = [t for t in TIMED['full'] if not (has(t, PROOF_1) and has(t, PROOF_2))]
    sync_leak = [t for t in TIMED['sync'] if t not in tags or has(t, PROOF_1) or has(t, PROOF_2)]
    out['proof'] = {'full_runs_with_proof': 6 - len(full_missing), 'full_runs_without_proof': full_missing,
                    'sync_runs_without_proof_lines': 6 - len(sync_leak), 'sync_runs_with_a_proof_line_or_no_line': sync_leak,
                    'example_full_lines': next((tags[t] for t in TIMED['full'] if t in tags), None)}
    proof_ok = not full_missing and not sync_leak

    # ---- V1
    raw = {}
    for s in ls:
        m = RAW.match(s)
        if m:
            raw.setdefault(m.group(1), []).append(json.loads(m.group(2)))
    fails = [s[:80] for s in ls if s.startswith('FAILRESULT') or s.startswith('FAILTRACE')]
    warm = sorted(ab.get('warmup_tps', {}))
    one_each = bool(raw) and sorted(raw) == sorted(TIMED['sync'] + TIMED['full'] + warm) and all(len(v) == 1 for v in raw.values()) and not fails
    twelve = (set(arms) == {'old', 'full'} and all(arms[ARM_KEY[a]].get('n') == 6 and set(arms[ARM_KEY[a]]['runs']) == set(TIMED[a]) for a in ('sync', 'full')))
    v1 = [('ab rc=0', ab.get('ab_rc') == 'ab rc=0'),
          ('the candidate binaries differ from the reference', BIN_DIFFER in text),
          ('one record per run (%d records: 12 timed + %d warm-up)' % (len(raw), len(warm)), one_each),
          ('12 timed records, 6 per arm', twelve)]
    out['v1'] = v1
    out['done_line'] = ab.get('done_line')
    out['reps_per_run'] = sorted({r.get('reps') for v in raw.values() for r in v})
    v1_ok = all(ok for _, ok in v1)

    # ---- V2: one ids value within each arm; the same value in both arms is part of the decision
    def ids_of(ts):
        if not raw or not all(t in raw for t in ts):
            return None
        return sorted({str(x) for t in ts for x in (raw[t][0].get('ids_sha') or ['None'])})
    ids_sync, ids_full = ids_of(TIMED['sync']), ids_of(TIMED['full'])
    ids_warm = ids_of(warm)
    okv = lambda v: bool(v) and v != ['None'] and len(v) == 1   # noqa: E731
    ids_ok = okv(ids_sync) and okv(ids_full)
    same = (ids_sync == ids_full) if ids_ok else None
    acc = {}
    for t, v in sorted(raw.items()):
        acc[t] = [v[0].get('draft_n'), v[0].get('draft_n_accepted')]   # as in the harness summary: [draft_n, draft_n_accepted]
    out['v2'] = {'ids': {'sync': ids_sync, 'full': ids_full}, 'warmup_ids': ids_warm, 'one_value_per_arm': ids_ok, 'same_in_both_arms': same,
                 'equals_the_old_base_reference': (ids_sync == [OLD_IDS] and ids_full == [OLD_IDS]) if ids_ok else None,
                 'ids_in_result_file': ab.get('ids'),
                 'draft_n_and_accepted_per_run': acc}

    # ---- V3: the settle record and the loads at both ends (a label, not an invalidity); the cleanliness of the records
    settle = [s for s in ls if re.search(r'\] settle: ', s)]
    gave_up = [m for m in (SETTLE_GAVE_UP.search(s) for s in settle) if m]
    ok_m = [m for m in (SETTLE_OK.search(s) for s in settle) if m]
    ends = [m for m in (END_LINE.search(s) for s in ls) if m]
    end = ends[-1] if ends else None
    limit = float(ok_m[-1].group(4)) if ok_m else (float(gave_up[-1].group(3)) if gave_up else None)
    th_start = (ok_m[-1].group(5) if ok_m else gave_up[-1].group(4) if gave_up else '') or ''
    th_end = (end.group(4) if end else '') or ''
    load_end = float(end.group(1)) if end else None
    clean = bool(ok_m) and not gave_up and load_end is not None and limit is not None and load_end < limit \
        and thermal_clean(th_start) and thermal_clean(th_end)
    out['v3'] = {'settle': settle[-1] if settle else None,
                 'settled_after_s': int(ok_m[-1].group(1)) if ok_m else None,
                 'load_limit': limit,
                 'load_at_start': ok_m[-1].group(3) if ok_m else (gave_up[-1].group(2) if gave_up else None),
                 'node': next((NODE_LINE.search(s).group(1) for s in ls if NODE_LINE.search(s)), None),
                 'loads_at_start': next((NODE_LINE.search(s).group(2) for s in ls if NODE_LINE.search(s)), None),
                 'loads_at_end': ('%s %s %s' % end.group(1, 2, 3)) if end else None,
                 'thermal_at_start': th_start[:300], 'thermal_at_end': th_end[:300],
                 'gave_up': bool(gave_up), 'records_clean': clean}
    label = 'lower bound (node busy)' if gave_up else None
    out['label'] = label

    # ---- V4: spreads, with ONE tolerated dipped run
    dipped = {}
    for a in ('sync', 'full'):
        runs = arms[ARM_KEY[a]]['runs']
        med = statistics.median(runs.values())
        d = []
        for k, v in runs.items():
            others = [runs[x] for x in runs if x != k]
            if v < 0.75 * med and len(others) == 5 and spread(others) <= 0.12:
                d.append(k)
        dipped[a] = d
    n_d = sum(len(v) for v in dipped.values())
    spreads = {a: arms[ARM_KEY[a]].get('spread_rel') for a in ('sync', 'full')}
    excl = None
    after = None
    if n_d == 0:
        v4_ok = all(v is not None and v <= 0.12 for v in spreads.values())
    elif n_d == 1 and clean:
        a = next(x for x in dipped if dipped[x])
        k = dipped[a][0]
        runs = arms[ARM_KEY[a]]['runs']
        after = r3(spread([runs[x] for x in runs if x != k]))
        other = 'full' if a == 'sync' else 'sync'
        v4_ok = after <= 0.12 and spreads[other] is not None and spreads[other] <= 0.12
        if v4_ok:
            excl = (a, k[len(PRE[a]):])
    else:
        v4_ok = False
    out['v4'] = {'spread_pct': {a: None if v is None else round(100.0 * v, 2) for a, v in spreads.items()}, 'dipped_runs': dipped,
                 'records_clean': clean, 'excluded_run_and_pair': None if excl is None else {'arm': excl[0], 'suffix': excl[1]},
                 'arm_spread_after_exclusion_pct': None if after is None else round(100.0 * after, 2), 'ok': v4_ok}

    valid = v1_ok and proof_ok and ids_ok and v4_ok
    out['valid'] = valid
    out['invalid_because'] = [n for n, ok in v1 if not ok] + (['proof'] if not proof_ok else []) + (['V2 ids within an arm'] if not ids_ok else []) \
        + (['V4 spread'] if not v4_ok else [])

    # ---- the arms
    out['means'] = {a: arms[ARM_KEY[a]]['mean_tps'] for a in ('sync', 'full')}
    out['robust_means'] = {a: arms[ARM_KEY[a]]['robust_mean_tps'] for a in ('sync', 'full')}
    out['runs'] = {a: {k: round(v, 3) for k, v in sorted(arms[ARM_KEY[a]]['runs'].items())} for a in ('sync', 'full')}

    # ---- H0: where the ported stack stands (cross-pin differences, never levers)
    out['h0'] = {'standing_old_base': standing, 'sync_mean': out['means']['sync'], 'full_mean': out['means']['full'],
                 'cross_pin_difference_pct': None if not standing else {a: r3(100.0 * (out['means'][a] / standing - 1.0)) for a in ('sync', 'full')}}

    # ---- H1 / H2: full against sync
    skip = () if excl is None else (excl[1],)
    g = paired_gains(arms['full']['runs'], arms['old']['runs'], skip)
    m, se = mean_se(g)
    if excl is None:
        rob = {a: out['robust_means'][a] for a in ('sync', 'full')}
    else:
        rob = {a: robust([v for k, v in arms[ARM_KEY[a]]['runs'].items() if k[len(PRE[a]):] != excl[1]]) for a in ('sync', 'full')}
    robust_gain = 100.0 * (rob['full'] / rob['sync'] - 1.0)
    rec = ab.get('pairs', {}).get('vs_old', {}).get('full', {})
    # reduce.py's pair statistics are recomputed here from the same runs: they must agree, or the file is not read as written
    out['reduce_cross_check'] = 'not applicable (a run was excluded)' if excl else None
    if excl is None and rec:
        for name, mine in (('mean_gain_pct', m), ('se_pct', se), ('robust_gain_vs_ref_robust_pct', robust_gain)):
            if rec.get(name) is not None and mine is not None and abs(rec[name] - mine) >= 0.011:
                raise CrossCheck('reduce.py mismatch on %s: the result file says %s, the same runs give %s (%s)' % (
                    name, rec[name], r3(mine), res_path))
        if rec.get('mean_gain_pct') is not None:
            out['reduce_cross_check'] = 'agrees with reduce.py (paired mean, se, robust gain)'
    pos = sum(1 for x in g if x > 0)
    n = len(g)
    need = 5 if n == 6 else 4
    se_limit = None if (n not in (5, 6) or m <= 0) else max(0.3, m / 5.0)
    h1 = (n in (5, 6) and m >= 1.0 and se is not None and se <= max(0.3, m / 5.0) and pos >= need and robust_gain >= 1.0)
    h2 = (n in (5, 6) and (m > -0.5 or (se is not None and abs(m) <= 3.0 * se)))
    out['h1'] = {'pair_gains': [r3(x) for x in g], 'mean_gain_pct': r3(m), 'se_pct': None if se is None else r3(se),
                 'se_limit_pct': None if se_limit is None else r3(se_limit), 'pairs_in_favour': pos, 'pairs': n,
                 'robust_gain_pct': r3(robust_gain), 'robust_means': {a: r3(rob[a]) for a in rob}, 'holds': h1}
    out['h2'] = {'holds': h2, 'within_three_standard_errors_of_zero': bool(se is not None and abs(m) <= 3.0 * se)}
    if not valid:
        out['decision'] = 'INVALID'
        out['state'] = 'INVALID for the decision (%s): ONE `jy rerun %s`, read by the same rules; invalid twice -> UNDECIDED' % ('; '.join(out['invalid_because']), jid)
    elif not same:
        out['decision'] = 'REVERT'
        out['decision_because'] = 'the two arms give two ids values (%s in sync, %s in full)' % (', '.join(ids_sync), ', '.join(ids_full))
        out['state'] = 'VALID: REVERT on this device - the two arms give two ids values, whatever the speed (%s against %s)' % (', '.join(ids_sync), ', '.join(ids_full))
    elif h1 and h2:
        out['decision'] = 'KEPT'
        out['state'] = 'VALID: KEPT (H1 and H2 hold)'
    elif h2:
        out['decision'] = 'NEUTRAL'
        out['state'] = 'VALID: NEUTRAL (H2 holds, H1 is not met) - the ported patches are proposed as build inputs only'
    else:
        out['decision'] = 'REVERT'
        out['decision_because'] = 'H2 fails on a valid job'
        out['state'] = 'VALID: REVERT on this device (H2 fails) - the ported patches are not proposed for this generation'
    if valid and excl:
        out['state'] += '; one dipped run excluded with its pair (%s %s), %d pairs read' % (excl[0], excl[1], n)
    if valid and label:
        out['state'] += '; read with the label "%s"' % label
    return out


def summary(outs):
    done = [o for o in outs if 'decision' in o]
    if not done:
        print('no round-31 result file yet')
        return
    print('DEV       VALID  DECISION  sync (old-d7)  full (new-full-d7)   H1 mean/se/limit/favour/robust     H2   ids same  label')
    for o in outs:
        if 'decision' not in o:
            print('%-9s  %s' % (o['dev'], o['state']))
            continue
        h = o['h1']
        print('%-9s  %-5s  %-8s  %13.3f  %18.3f   %+6.3f / %s / %s / %d/%d / %+6.3f   %-4s  %s  %s' % (
            o['dev'], o['valid'], o['decision'], o['means']['sync'], o['means']['full'], h['mean_gain_pct'],
            'n/a' if h['se_pct'] is None else '%.3f' % h['se_pct'], 'n/a' if h['se_limit_pct'] is None else '%.3f' % h['se_limit_pct'],
            h['pairs_in_favour'], h['pairs'], h['robust_gain_pct'], o['h2']['holds'], o['v2']['same_in_both_arms'], o['label'] or '-'))
    print()
    print('DECISION (the round-31 rule as written), the third block for the lab table:')
    for o in done:
        print('| %s | %s | %s | %s |' % (o['dev'], o['decision'], r3(o['means']['sync']), r3(o['means']['full'])))
    print('(the standing numbers do not change this round)')


def fixture(tmp, ab, src_log, mode='asis', gain=None, dip=None, busy=False, ids=None, proof=None):
    """An r31-shaped result file and log for the self-test, built from a recorded round-30 job: its `old` arm is the arm `sync`
    (the harness's old-d7 runs, unchanged), its `sync` arm becomes `full` (new-full-d7 runs).
    mode 'const_gain': the full runs = the sync runs times (1 + gain / 100); 'gains': one gain per pair, in sorted sync-run order;
    'asis': the recorded sync runs. dip = (run index 1..6 of the full arm, factor). ids = 'arm' (two values within full) or
    'between' (one other value in all full runs). proof = 'missing' (a full run without its second line) or 'leak' (a sync run
    printing the first)."""
    import copy
    old, rec_full = copy.deepcopy(ab['arms']['old']), ab['arms']['sync']
    if mode == 'const_gain':
        new = {'new-full-d7' + k[len('old-d7'):]: v * (1.0 + gain / 100.0) for k, v in old['runs'].items()}
    elif mode == 'gains':
        new = {'new-full-d7' + k[len('old-d7'):]: old['runs'][k] * (1.0 + g / 100.0) for k, g in zip(sorted(old['runs']), gain)}
    else:
        new = {k.replace('new-sync-', 'new-full-'): v for k, v in rec_full['runs'].items()}
    assert sorted(new) == sorted(TIMED['full']), sorted(new)
    if dip:
        new[TIMED['full'][dip[0] - 1]] *= dip[1]
    vals = list(new.values())
    med = statistics.median(vals)
    g = paired_gains(new, old['runs'])
    m, se = mean_se(g)
    rob_new, rob_old = robust(vals), robust(old['runs'].values())
    full_arm = {'depth': 'd7', 'n': 6, 'mean_tps': r3(statistics.mean(vals)), 'best_tps': r3(max(vals)), 'worst_tps': r3(min(vals)),
                'spread_rel': r3(spread(vals)), 'runs': new,
                'robust_mean_tps': r3(rob_new), 'outlier_runs': [k for k in sorted(new) if abs(new[k] / med - 1.0) > 0.10]}
    res = {'ab': {'ab_rc': 'ab rc=0', 'done_line': '[10:33:40] done (failed arms: 0)', 'candidate': 'fixture', 'node': ab.get('node'),
                  'ids_identical': True, 'ids': {OLD_IDS: 13}, 'warmup_tps': {'warmup-full': ab['warmup_tps']['warmup-sync']},
                  'markers': {}, 'arms': {'old': old, 'full': full_arm},
                  'pairs': {'vs_old': {'full': {'n': len(g), 'gain_pct': [r3(x) for x in g], 'mean_gain_pct': r3(m), 'se_pct': r3(se),
                                                'pairs_positive': sum(1 for x in g if x > 0),
                                                'robust_gain_vs_ref_robust_pct': r3(100.0 * (rob_new / rob_old - 1.0))}}}}}
    _, j0, j1 = ablog.result_json(src_log)
    lines = [s for i, s in enumerate(src_log) if not (j0 <= i <= j1) and not RAW.match(s) and not PROOF.match(s)]
    if busy:
        lines = [('[10:25:40] settle: stopped waiting after 2400s (1-min load 1.87, limit 1.5); thermal record: none;' if 'settle:' in s else s) for s in lines]
    for s in src_log:
        mm = RAW.match(s)
        if not mm:
            continue
        t, d = mm.group(1), json.loads(mm.group(2))
        nt = t.replace('new-sync-', 'new-full-').replace('warmup-sync', 'warmup-full')
        d['tag'] = nt
        if nt in new:
            d['median_tps'] = new[nt]
        if ids == 'arm' and nt == 'new-full-d7-r3':
            d['ids_sha'] = ['0000000000000000']
        if ids == 'between' and nt.startswith('new-full-'):
            d['ids_sha'] = ['1111111111111111']
        lines.append('RAWRESULT result-%s INKLING2_RESULT %s' % (nt, json.dumps(d)))
    for t in TIMED['full']:
        parts = [PROOF_1 + ' dec=2304 tgt=2304 enc=9216 nlayer_ids=4 block=8', PROOF_2]
        if proof == 'missing' and t == 'new-full-d7-r4':
            parts = parts[:1]
        lines.append('KNOBPROOF tag=%s %s ' % (t, ' ; '.join(parts)))
    for t in TIMED['sync']:
        lines.append('KNOBPROOF tag=%s %s ' % (t, PROOF_1 + ' dec=2304' if (proof == 'leak' and t == 'old-d7-r2') else ''))
    lines.append('KNOBPROOF tag=warmup-full %s ; %s ' % (PROOF_1, PROOF_2))
    assert all(any(k in s for s in lines) for k in (BIN_DIFFER, 'settle:', 'done (failed arms: 0)', 'ab rc=0', 'end of the timed phase'))
    res_p, log_p = os.path.join(tmp, 'res.json'), os.path.join(tmp, 'log.txt')
    open(res_p, 'w').write(json.dumps(res, indent=1, sort_keys=True) + '\n')
    open(log_p, 'w').write('\n'.join(lines) + '\n')
    return res_p, log_p


def resync_full_pairs(r):
    """After a hand edit of the full arm's runs in a built case: write what reduce.py writes for that arm (its formulas), so that the
    cross-check against reduce.py reads a consistent file (the self-tests of the verdict and of the close-out use it)."""
    full, old = r['ab']['arms']['full'], r['ab']['arms']['old']
    vals = list(full['runs'].values())
    med = statistics.median(vals)
    g = paired_gains(full['runs'], old['runs'])
    m, se = mean_se(g)
    full.update({'mean_tps': r3(statistics.mean(vals)), 'best_tps': r3(max(vals)), 'worst_tps': r3(min(vals)), 'spread_rel': r3(spread(vals)),
                 'robust_mean_tps': r3(robust(vals)),
                 'outlier_runs': [k for k in sorted(full['runs']) if abs(full['runs'][k] / med - 1.0) > 0.10]})
    r['ab']['pairs']['vs_old']['full'].update({
        'n': len(g), 'gain_pct': [r3(x) for x in g], 'mean_gain_pct': r3(m), 'se_pct': r3(se),
        'pairs_positive': sum(1 for x in g if x > 0),
        'mean_gain_vs_ref_mean_pct': r3(100.0 * (full['mean_tps'] / old['mean_tps'] - 1.0)),
        'robust_gain_vs_ref_robust_pct': r3(100.0 * (full['robust_mean_tps'] / old['robust_mean_tps'] - 1.0))})


def selftest():
    import shutil
    import tempfile
    ok = True

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-100s %s' % (name, 'OK' if cond else 'FAIL'))
        if not cond and isinstance(detail, dict):
            for k in ('valid', 'invalid_because', 'decision', 'v1', 'proof', 'v2', 'v4', 'v3', 'h1', 'h2'):
                if k in detail:
                    print('      %s: %s' % (k, json.dumps(detail[k], sort_keys=True)[:420]))

    print('paired gains against the recorded round-30 numbers (the sync arm against the old arm):')
    srcs = RECORDED
    rec = {}
    for dev, (f, j, st) in srcs.items():
        ab = json.load(open(R + f))['ab']
        m, se = mean_se(paired_gains(ab['arms']['sync']['runs'], ab['arms']['old']['runs'], ()))
        p = ab['pairs']['vs_old']['sync']
        chk('%s: mean %+.3f se %.3f reproduce the result file (%+.3f, %.3f)' % (dev, m, se, p['mean_gain_pct'], p['se_pct']),
            abs(m - p['mean_gain_pct']) < 0.011 and abs(se - p['se_pct']) < 0.011)
        rec[dev] = recorded(dev)
    tags = proof_tags(L + 'job_8zgegqrdxas5g8m.log')
    chk('the KNOBPROOF reader on the recorded M3 Ultra round-30 log: 13 tags (12 timed + 1 warm-up), none carrying this port\'s lines',
        len(tags) == 13 and not any(PROOF_1 in ln or PROOF_2 in ln for v in tags.values() for ln in v))

    tmp = tempfile.mkdtemp(prefix='r31-selftest-')
    try:
        ab3, log3, st3 = rec['m3ultra']

        def run(name, src='m3ultra', **kw):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            a, l, st = rec[src]
            res_p, log_p = fixture(d, a, l, **kw)
            return verdict_for('m3ultra' if src == 'm3ultra' else 'm5pro-a', 'job_x', res_p, log_p, standing=st)
        o = run('asis')
        chk('as recorded (M3 Ultra): valid, KEPT - full against sync +23.721 %, se 0.139 <= max(0.3, 4.744), 6 of 6, robust +23.720',
            o['valid'] and o['decision'] == 'KEPT' and o['h1']['holds'] and o['h2']['holds'] and abs(o['h1']['mean_gain_pct'] - 23.721) < 0.011
            and abs(o['h1']['se_pct'] - 0.139) < 0.011 and abs(o['h1']['se_limit_pct'] - 4.744) < 0.001 and o['h1']['pairs_in_favour'] == 6
            and abs(o['h1']['robust_gain_pct'] - 23.72) < 0.011, o)
        chk('as recorded: means sync 106.904, full 132.262; H0 cross-pin -30.122 % and -13.555 % against the standing 152.987',
            abs(o['means']['sync'] - 106.904) < 0.001 and abs(o['means']['full'] - 132.262) < 0.001
            and abs(o['h0']['cross_pin_difference_pct']['sync'] - (-30.122)) < 0.011 and abs(o['h0']['cross_pin_difference_pct']['full'] - (-13.555)) < 0.011, o)
        chk('as recorded: one ids value per arm, the same in both, equal to the old-base reference; clean records; settled after 2154 s; no label',
            o['v2']['one_value_per_arm'] and o['v2']['same_in_both_arms'] and o['v2']['equals_the_old_base_reference'] and o['v3']['records_clean']
            and o['v3']['settled_after_s'] == 2154 and not o['label'], o)
        chk('as recorded: proof 6/6 in full, 6/6 clean in sync; 13 records, 3 reps per run, draft acceptance 55/55',
            o['proof']['full_runs_with_proof'] == 6 and o['proof']['sync_runs_without_proof_lines'] == 6
            and o['v1'][2][0].startswith('one record per run (13 records: 12 timed + 1 warm-up)') and o['reps_per_run'] == [3]
            and o['v2']['draft_n_and_accepted_per_run']['new-full-d7'] == [55, 55], o)
        o = run('m5pro-a-asis', src='m5pro-a')
        chk('as recorded (M5 Pro A): +14.945 %, se 0.788 <= 2.989: KEPT - round 30\'s fixed 0.3 % clause labelled this REVERT; the round-31 clause scales',
            o['valid'] and o['decision'] == 'KEPT' and abs(o['h1']['mean_gain_pct'] - 14.945) < 0.011 and abs(o['h1']['se_limit_pct'] - 2.989) < 0.001, o)
        o = run('kept', mode='const_gain', gain=2.0)
        chk('every pair +2.0 %: KEPT', o['valid'] and o['decision'] == 'KEPT' and o['h1']['se_limit_pct'] == 0.4, o)
        o = run('neutral', mode='const_gain', gain=0.2)
        chk('every pair +0.2 %: NEUTRAL', o['valid'] and o['decision'] == 'NEUTRAL', o)
        o = run('revert', mode='const_gain', gain=-1.0)
        chk('every pair -1.0 %: REVERT (H2 fails)', o['valid'] and o['decision'] == 'REVERT' and not o['h2']['holds'], o)
        o = run('small_effect_wide_se', mode='gains', gain=[3.0, 6.0, 1.0, 7.0, 0.0, 2.0])
        chk('pairs +0 ... +7 % (mean +3.167 %, se 1.138 % > max(0.3, 0.633)): NEUTRAL (H2 holds)', o['valid'] and o['decision'] == 'NEUTRAL'
            and abs(o['h1']['mean_gain_pct'] - 3.167) < 0.011 and o['h1']['se_pct'] > 0.633 and not o['h1']['holds'] and o['h2']['holds'], o)
        o = run('noise_near_zero', mode='gains', gain=[-2.0, 0.3, -1.6, 0.1, -0.9, -0.5])
        chk('pairs -2.0 ... +0.3 % (mean -0.767 %, se 0.374 %): NEUTRAL - within three standard errors of zero',
            o['valid'] and o['decision'] == 'NEUTRAL' and abs(o['h1']['mean_gain_pct'] + 0.767) < 0.011 and o['h2']['within_three_standard_errors_of_zero'], o)
        o = run('ids_arm', mode='const_gain', gain=2.0, ids='arm')
        chk('two ids values within one arm: INVALID (V2)', (not o['valid']) and o['decision'] == 'INVALID' and 'V2 ids within an arm' in o['invalid_because'], o)
        o = run('ids_between', mode='const_gain', gain=2.0, ids='between')
        chk('one ids value in each arm, two between the arms: valid, REVERT whatever the speed (+2.0 % on 6 of 6)',
            o['valid'] and o['decision'] == 'REVERT' and o['v2']['same_in_both_arms'] is False and o['h1']['holds'] and 'two ids values' in o['decision_because'], o)
        o = run('proof_missing', mode='const_gain', gain=2.0, proof='missing')
        chk('a full run without its drafter line: INVALID (proof)', (not o['valid']) and 'proof' in o['invalid_because']
            and o['proof']['full_runs_without_proof'] == ['new-full-d7-r4'], o)
        o = run('proof_leak', mode='const_gain', gain=2.0, proof='leak')
        chk('a sync run printing a proof line: INVALID (proof)', (not o['valid']) and 'proof' in o['invalid_because']
            and o['proof']['sync_runs_with_a_proof_line_or_no_line'] == ['old-d7-r2'], o)
        o = run('dip', mode='const_gain', gain=2.0, dip=(3, 0.70))
        chk('one run 30 % below on clean records: tolerated - excluded with its pair, valid, KEPT, 4 of 5 needed, 5 pairs read',
            o['valid'] and o['decision'] == 'KEPT' and o['v4']['excluded_run_and_pair'] == {'arm': 'full', 'suffix': 'd7-r3'} and o['h1']['pairs'] == 5
            and o['v4']['arm_spread_after_exclusion_pct'] <= 12.0 and o['h1']['pairs_in_favour'] == 5, o)
        o = run('dip_busy', mode='const_gain', gain=2.0, dip=(3, 0.70), busy=True)
        chk('the same dipped run on a node whose settle gave up: NOT tolerated - INVALID (V4), labelled "lower bound (node busy)"',
            (not o['valid']) and 'V4 spread' in o['invalid_because'] and o['label'] == 'lower bound (node busy)' and not o['v3']['records_clean'], o)
        o = run('two_dips', mode='const_gain', gain=2.0, dip=(3, 0.70))
        import json as _j
        p = os.path.join(tmp, 'two_dips', 'res.json')
        r = _j.load(open(p))
        r['ab']['arms']['full']['runs']['new-full-d7-r5'] *= 0.70
        resync_full_pairs(r)     # what reduce.py would have written for the edited runs
        open(p, 'w').write(_j.dumps(r, indent=1, sort_keys=True) + '\n')
        o = verdict_for('m3ultra', 'job_x', p, os.path.join(tmp, 'two_dips', 'log.txt'), standing=st3)
        chk('a second dipped run: INVALID (V4)', (not o['valid']) and 'V4 spread' in o['invalid_because'], o)
        p = os.path.join(tmp, 'kept', 'res.json')
        r = _j.load(open(p))
        assert r['ab']['pairs']['vs_old']['full']['mean_gain_pct'] == 2.0, r['ab']['pairs']['vs_old']['full']
        r['ab']['pairs']['vs_old']['full']['mean_gain_pct'] = 2.5      # a pairs block that does not match its own runs
        open(p, 'w').write(_j.dumps(r, indent=1, sort_keys=True) + '\n')
        raised = None
        try:
            verdict_for('m3ultra', 'job_x', p, os.path.join(tmp, 'kept', 'log.txt'), standing=st3)
        except CrossCheck as e:
            raised = str(e)
        chk('a pairs block that disagrees with its own runs: the cross-check against reduce.py stops the reading (no verdict)',
            raised is not None and 'reduce.py mismatch on mean_gain_pct: the result file says 2.5' in raised, {'raised': raised})
        o = run('wide', mode='const_gain', gain=2.0, dip=(1, 1.2))
        chk('a run 20 % ABOVE its arm (spread above 12 %, no dipped run): INVALID (V4)',
            (not o['valid']) and 'V4 spread' in o['invalid_because'] and o['v4']['dipped_runs'] == {'sync': [], 'full': []}, o)
        o = run('busy', mode='const_gain', gain=2.0, busy=True)
        chk('settle gave up, no dipped run: still valid, labelled "lower bound (node busy)", load 1.87 recorded, records not clean',
            o['valid'] and o['decision'] == 'KEPT' and o['label'] == 'lower bound (node busy)' and o['v3']['load_at_start'] == '1.87'
            and not o['v3']['records_clean'], o)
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
        if j is None:
            print('%-9s  no round-31 job recorded yet (tools/submit_r31.py --write writes recovery-src/r31-submit.json)' % dev)
            continue
        try:
            o = verdict_for(dev, j['id'], result_path(j), standing=standing_number(dev))
        except CrossCheck as e:
            print('%s: CROSS-CHECK FAILED - %s\nnothing is decided on this device until the file and this reader agree' % (dev, e))
            return 2
        o['first_job'] = first
        o['is_rerun'] = is_rerun
        outs.append(o)
    if not outs:
        return 0
    for o in outs:
        print(json.dumps(o, indent=1, sort_keys=True))
        print()
    summary(outs)
    return 0


if __name__ == '__main__':
    sys.exit(main())
