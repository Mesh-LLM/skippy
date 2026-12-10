#!/usr/bin/python3
"""r29_verdict.py - apply the round-29 step-2 pre-registered rule, AS WRITTEN, to each device.

usage: r29_verdict.py [<device> ...]       default: m5pro-a m5pro-b m6b; prints the verdict; writes nothing
       r29_verdict.py --selftest           checks the computation against recorded numbers and on built r29-shaped cases

The rule is Part A '## Round 29' of record/FLEET.md (registered 2026-12-10T01:40:18Z) with its step-2 entry
'#### Round 29 - step 2' (registered 2026-12-10T12:29:41Z, before any code, spec or job of the step). This tool
only computes and prints; the recording (Part B, ledger, verdicts.json, table.py, MLflow, gbrain) is the close-out's.
A device's job is the first job of recovery-src/r29-favec-submit.json, or its `jy rerun` when one exists.

  proof  from the job's KNOBPROOF lines: `FA_VEC_CFG q=<Q> ne=<NE>` with the registered configuration in every
         `table` and `alt` run; no `FA_VEC_CFG` line in any `defaults` run; in every `defaults` run the
         `FA_VEC_PICK` line of the fleet point's key (q4_0, 128, 128, kvb 2, qb 4) reads `q=2 ne=4 src=row`
  V1     `ab rc=0`; the binaries differ; one record per run; 24 timed records (6 per arm); the ids in every record
  V2     reference pair `table` against `old` over 6 pairs: paired mean within 2.5 % of the device's reference value
         (M5 Pro A +1.848 %, M5 Pro B +1.310 %, M6 b +1.79 %) and se <= 1.5 %. The registered sentence names
         `defaults`; the literal pair is reported and never decides (fixed before measurement, flagged).
  H1     `defaults` against `table`: paired mean >= +1.0 %, robust gain >= +1.0 %, >= 5 of 6 pairs positive, the
         paired mean >= 3 x its se, identical ids 280359ac9279c7e0, the proof lines
  H2     `alt` against `table` ranks as in the sweep cell (`alt` faster): recorded only
  decision  first job invalid -> ONE `jy rerun`. Re-run valid: H1 -> KEPT; candidate not +1.0 % faster than
         `table` -> REJECTED; +1.0 % or more with another H1 condition missed -> UNDECIDED. Re-run invalid by V2
         alone after a first job invalid by V2 alone -> a clean decision pair (every pair >= +1.0 %, mean >= 3 x se,
         both spreads <= 12 %) is KEPT with the label "kept with the reference arm disturbed in both jobs", else
         UNDECIDED. A re-run invalid by V1 or the proof -> UNDECIDED.
"""
import hashlib
import json
import os
import re
import statistics
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
sys.path.insert(0, ROOT + '/tools')
import ablog  # noqa: E402
import reduce  # noqa: E402

R = ROOT + '/record/results/'
L = ROOT + '/job-logs/'
OLD_IDS = '280359ac9279c7e0'
BIN_DIFFER = 'candidate binaries differ from the fixed stack'
NAME = 'skippy-inkling2-ab15-fleet-r29-favec-%s-b4c2f1b83a40'
ARMS = ('old', 'defaults', 'table', 'alt')
TIMED = {'old': ['old-d7'] + ['old-d7-r%d' % i for i in range(2, 7)]}
for a in ('defaults', 'table', 'alt'):
    TIMED[a] = ['new-%s-d7' % a] + ['new-%s-d7-r%d' % (a, i) for i in range(2, 7)]
WARM = ['warmup-defaults', 'warmup-table', 'warmup-alt']
CFG = {   # device: the registered configurations and the V2 reference value (Part A, step-2 entry)
    'm5pro-a': {'table': (1, 4), 'alt': (4, 4), 'cand': (2, 4), 'fam': 10, 'ref': 1.848, 'ref_se': 0.241, 'node': 'macmini-g2hg9f'},
    'm5pro-b': {'table': (1, 4), 'alt': (4, 4), 'cand': (2, 4), 'fam': 10, 'ref': 1.310, 'ref_se': 0.379, 'node': 'macmini-hk732f'},
    'm6b': {'table': (1, 1), 'alt': (4, 4), 'cand': (2, 4), 'fam': 11, 'ref': 1.79, 'ref_se': None, 'node': 'macmini-2x4jx1'},
}
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\)')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\)')
NODE_LINE = re.compile(r'\] node: (.*)  load: ([0-9. ]+)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9. ]+); thermal record: (.*)$')
PROOF = re.compile(r'KNOBPROOF tag=(\S+)\s*(.*?)\s*$')
RECORD_FILES = ('record/FLEET.md', 'record/ledger-fleet.jsonl', 'record/verdicts.json', 'record/LAB-TABLE.md')


def r3(x):
    return round(float(x), 3)


def cfg_line(c):
    return 'FA_VEC_CFG q=%d ne=%d' % c


def pick_row_re(fam):
    return re.compile(r'^FA_VEC_PICK fam=%d type=q4_0 dk=128 dv=128 kvb=2 qb=4 q=(\d+) ne=(\d+) src=(\w+)$' % fam)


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
    """KNOBPROOF tag -> the proof lines of that run's server log ([] = the run printed none)."""
    tags = {}
    for line in open(log_path, errors='replace'):
        m = PROOF.search(line)
        if m:
            tags[m.group(1)] = [s.strip() for s in m.group(2).split(' ; ') if s.strip()]
    return tags


def jobs_for(dev):
    """(the job to read, the first job, whether it is a re-run); None when the device has no job yet."""
    p = ROOT + '/recovery-src/r29-favec-submit.json'
    if not os.path.exists(p):
        return None
    first = json.load(open(p)).get(dev, {}).get('job')
    if not first:
        return None
    jobs = json.load(open(ROOT + '/fleet-jobs-all.json'))
    reruns = [j for j in jobs if j.get('rerun_of') == first]
    jid = reruns[-1]['id'] if reruns else first
    j = next((x for x in jobs if x['id'] == jid), {'id': jid, 'name': NAME % dev, 'rerun_of': first if reruns else None})
    return j, first, bool(reruns)


def analyse(dev, jid, res_path, log_path):
    """Everything the rule needs for one job; `decision` is left to decide()."""
    out = {'dev': dev, 'job': jid}
    if not os.path.exists(res_path) or not os.path.exists(log_path):
        out['state'] = 'NOT REDUCED YET (jobs_status.py, save_logs.sh, then reduce.py --write %s)' % jid
        return out
    result = json.load(open(res_path))
    ab = result.get('ab')
    if not ab or 'arms' not in ab or any(a not in ab['arms'] for a in ARMS):
        out.update(state='INVALID (the log carries no A/B block with the arms old, defaults, table and alt)', kind=result.get('kind'),
                   valid=False, v1_ok=False, proof_ok=False, v2_ok=False, invalid_because=['no A/B block with the four arms'])
        return out
    arms = ab['arms']
    c = CFG[dev]
    ls = ablog.lines(log_path)
    text = '\n'.join(ls)
    out.update(file=os.path.basename(res_path), machine=result.get('machine'))

    # ---- proof (KNOBPROOF lines of the job log)
    tags = proof_tags(log_path)
    row = pick_row_re(c['fam'])
    table_missing = [t for t in TIMED['table'] if cfg_line(c['table']) not in tags.get(t, [])]
    alt_missing = [t for t in TIMED['alt'] if cfg_line(c['alt']) not in tags.get(t, [])]
    defaults_leak = [t for t in TIMED['defaults'] if any('FA_VEC_CFG' in x or 'FA_VEC_SWITCH_INVALID' in x for x in tags.get(t, []))]
    defaults_row = {}
    for t in TIMED['defaults']:
        got = [row.match(x).groups() for x in tags.get(t, []) if row.match(x)]
        defaults_row[t] = list(got[0]) if got else None
    defaults_row_bad = [t for t in TIMED['defaults'] if defaults_row[t] != ['2', '4', 'row']]
    old_with_fa = [t for t in TIMED['old'] if any('FA_VEC' in x for x in tags.get(t, []))]
    out['proof'] = {'table_runs_with_their_line': 6 - len(table_missing), 'table_runs_without': table_missing,
                    'alt_runs_with_their_line': 6 - len(alt_missing), 'alt_runs_without': alt_missing,
                    'defaults_runs_with_a_switch_line': defaults_leak,
                    'defaults_runs_where_the_row_did_not_act': defaults_row_bad,
                    'fleet_point_pick_in_defaults_runs': {t: defaults_row[t] for t in TIMED['defaults']},
                    'old_runs_printing_a_FA_VEC_line': old_with_fa,
                    'example_table_lines': tags.get('new-table-d7'), 'example_defaults_lines': tags.get('new-defaults-d7')}
    proof_ok = not table_missing and not alt_missing and not defaults_leak and not defaults_row_bad
    out['proof_ok'] = proof_ok

    # ---- V1
    raw = {}
    for s in ls:
        m = RAW.match(s)
        if m:
            raw.setdefault(m.group(1), []).append(json.loads(m.group(2)))
    fails = [s[:80] for s in ls if s.startswith('FAILRESULT') or s.startswith('FAILTRACE')]
    all_timed = [t for a in ARMS for t in TIMED[a]]
    one_each = bool(raw) and sorted(raw) == sorted(all_timed + WARM) and all(len(v) == 1 for v in raw.values()) and not fails
    six_each = set(arms) == set(ARMS) and all(arms[a].get('n') == 6 and set(arms[a]['runs']) == set(TIMED[a]) for a in ARMS)
    ids_of = {t: (v[0].get('ids_sha') or []) for t, v in raw.items()}
    ids_present = bool(raw) and all(len(ids_of[t]) == 1 and ids_of[t][0] not in (None, 'None') for t in raw)
    v1 = [('ab rc=0', ab.get('ab_rc') == 'ab rc=0'),
          ('the candidate binaries differ from the old', BIN_DIFFER in text),
          ('one record per run (%d records: 24 timed + %d warm-up)' % (len(raw), len(WARM)), one_each),
          ('24 timed records, 6 per arm', six_each),
          ('the ids in every record', ids_present)]
    out['v1'] = v1
    out['done_line'] = ab.get('done_line')
    out['reps_per_run'] = sorted({r.get('reps') for v in raw.values() for r in v})
    v1_ok = all(ok for _, ok in v1)
    out['v1_ok'] = v1_ok
    vals = sorted({x for t in all_timed + WARM if t in ids_of for x in ids_of[t]})
    out['ids'] = {'values': vals, 'all_runs_equal_the_reference': vals == [OLD_IDS],
                  'runs_not_equal_the_reference': sorted(t for t in raw if ids_of[t] != [OLD_IDS])}

    # ---- V2: the reference pair, `table` against `old`, 6 pairs
    g2 = paired_gains(arms['table']['runs'], arms['old']['runs'], 'new-table-', 'old-')
    m2, se2 = mean_se(g2) if g2 else (None, None)
    within = m2 is not None and abs(m2 - c['ref']) <= 2.5
    se_ok = se2 is not None and se2 <= 1.5
    v2_ok = len(g2) == 6 and within and se_ok
    out['v2'] = {'pair': 'table against old', 'pairs': [r3(x) for x in g2], 'mean_gain_pct': None if m2 is None else r3(m2),
                 'se_pct': None if se2 is None else r3(se2), 'reference': c['ref'], 'within_2.5_of_the_reference': within,
                 'se_le_1.5': se_ok, 'ok': v2_ok}
    out['v2_ok'] = v2_ok
    gl = paired_gains(arms['defaults']['runs'], arms['old']['runs'], 'new-defaults-', 'old-')
    ml, sel = mean_se(gl) if gl else (None, None)
    out['v2_literal_pair'] = {'pair': 'defaults against old (the sentence as written; reported, never deciding)',
                              'mean_gain_pct': None if ml is None else r3(ml), 'se_pct': None if sel is None else r3(sel),
                              'within_2.5_of_the_reference': ml is not None and abs(ml - c['ref']) <= 2.5}

    # ---- the settle record (reported; a settle that gave up labels the job, as the fleet's rounds do)
    settle = [s for s in ls if re.search(r'\] settle: ', s)]
    ok_m = [m for m in (SETTLE_OK.search(s) for s in settle) if m]
    gave_up = [m for m in (SETTLE_GAVE_UP.search(s) for s in settle) if m]
    out['settle'] = {'line': settle[-1] if settle else None, 'settled_after_s': int(ok_m[-1].group(1)) if ok_m else None,
                     'gave_up': bool(gave_up),
                     'node': next((NODE_LINE.search(s).group(1) for s in ls if NODE_LINE.search(s)), None),
                     'loads_at_start': next((NODE_LINE.search(s).group(2) for s in ls if NODE_LINE.search(s)), None),
                     'loads_at_end': next((END_LINE.search(s).group(1) for s in ls if END_LINE.search(s)), None)}
    out['label'] = 'lower bound (node busy)' if gave_up else None

    out['means'] = {a: arms[a]['mean_tps'] for a in ARMS}
    out['robust_means'] = {a: arms[a]['robust_mean_tps'] for a in ARMS}
    out['spread_pct'] = {a: None if arms[a].get('spread_rel') is None else r3(100.0 * arms[a]['spread_rel']) for a in ARMS}
    out['runs'] = {a: {k: r3(v) for k, v in sorted(arms[a]['runs'].items())} for a in ARMS}

    valid = v1_ok and proof_ok and v2_ok
    out['valid'] = valid
    out['v2_only'] = (v1_ok and proof_ok and not v2_ok)
    out['invalid_because'] = ([n for n, ok in v1 if not ok] + (['proof lines'] if not proof_ok else []) +
                              (['V2 reference pair'] if not v2_ok else []))

    # ---- H1: defaults against table; H2: alt against table
    g = paired_gains(arms['defaults']['runs'], arms['table']['runs'], 'new-defaults-', 'new-table-')
    m, se = mean_se(g) if g else (None, None)
    robust = 100.0 * (arms['defaults']['robust_mean_tps'] / arms['table']['robust_mean_tps'] - 1.0)
    rec = ab.get('pairs', {}).get('vs_table', {})
    for name, mine in (('mean_gain_pct', m), ('se_pct', se)):
        if rec.get('defaults', {}).get(name) is not None and mine is not None:
            assert abs(rec['defaults'][name] - mine) < 0.011, ('reduce.py mismatch', name, rec['defaults'][name], round(mine, 3))
    pos = sum(1 for x in g if x > 0)
    ids_ok = out['ids']['all_runs_equal_the_reference']
    cond = {'6 pairs': len(g) == 6, 'paired mean >= +1.0 %': m is not None and m >= 1.0, 'robust gain >= +1.0 %': robust >= 1.0,
            '>= 5 of 6 pairs positive': pos >= 5, 'paired mean >= 3 x se': se is not None and m >= 3.0 * se,
            'identical ids 280359ac9279c7e0 in every run': ids_ok, 'the proof lines': proof_ok}
    out['h1'] = {'pairs': [r3(x) for x in g], 'mean_gain_pct': None if m is None else r3(m), 'se_pct': None if se is None else r3(se),
                 'pairs_positive': pos, 'robust_gain_pct': r3(robust), 'conditions': cond, 'holds': all(cond.values())}
    ga = paired_gains(arms['alt']['runs'], arms['table']['runs'], 'new-alt-', 'new-table-')
    ma, sea = mean_se(ga) if ga else (None, None)
    if rec.get('alt', {}).get('mean_gain_pct') is not None and ma is not None:
        assert abs(rec['alt']['mean_gain_pct'] - ma) < 0.011, ('reduce.py mismatch', 'alt', rec['alt']['mean_gain_pct'], round(ma, 3))
    out['h2'] = {'pairs': [r3(x) for x in ga], 'mean_gain_pct': None if ma is None else r3(ma), 'se_pct': None if sea is None else r3(sea),
                 'holds': ma is not None and ma > 0.0, 'note': 'alt against table ranks as in the sweep cell (alt faster); recorded only'}
    return out


def decide(a, first=None):
    """The decision rule on one analysed job; `first` = the analysed first job when `a` is its re-run."""
    if 'valid' not in a:
        return a
    if not a['valid']:
        if first is None:
            a['decision'] = 'INVALID'
            a['state'] = ('INVALID for the decision (%s): ONE `jy rerun %s`, read by the same rules; a re-run that fails V2 the same way '
                          'is read on a clean decision pair, a re-run that fails otherwise is UNDECIDED' % ('; '.join(a['invalid_because']), a['job']))
        elif a['v2_only'] and first.get('valid') is False and first.get('v2_only'):
            h = a['h1']
            clean = {k: v for k, v in h['conditions'].items() if k in ('6 pairs', '>= 5 of 6 pairs positive', 'paired mean >= 3 x se',
                                                                     'identical ids 280359ac9279c7e0 in every run', 'the proof lines')}
            clean['every defaults-table pair >= +1.0 %'] = all(x >= 1.0 for x in h['pairs'])
            clean['spread of defaults <= 12 %'] = a['spread_pct']['defaults'] is not None and a['spread_pct']['defaults'] <= 12.0
            clean['spread of table <= 12 %'] = a['spread_pct']['table'] is not None and a['spread_pct']['table'] <= 12.0
            a['fallback'] = clean
            if all(clean.values()):
                a['decision'] = 'KEPT'
                a['label'] = 'kept with the reference arm disturbed in both jobs'
                a['state'] = 'KEPT on the clean decision pair of the re-run, labelled "%s" (both jobs fail V2 alone: %s)' % (
                    a['label'], '; '.join(a['invalid_because']))
            else:
                a['decision'] = 'UNDECIDED'
                a['state'] = 'UNDECIDED: the re-run fails V2 alone and the decision pair is not clean (%s)' % ', '.join(k for k, v in clean.items() if not v)
        else:
            a['decision'] = 'UNDECIDED'
            a['state'] = 'UNDECIDED: the re-run is invalid (%s); no keep, no revert - a new job is an operator decision' % '; '.join(a['invalid_because'])
        return a
    h = a['h1']
    if h['holds']:
        a['decision'] = 'KEPT'
        a['state'] = 'VALID: KEPT (H1 holds: %+.3f %% against the table configuration, se %s, %d of 6 pairs)' % (
            h['mean_gain_pct'], 'n/a' if h['se_pct'] is None else '%.3f %%' % h['se_pct'], h['pairs_positive'])
    elif not h['conditions']['paired mean >= +1.0 %']:
        a['decision'] = 'REJECTED'
        a['state'] = 'VALID: REJECTED for this generation (the candidate is not +1.0 %% faster than table: %+.3f %%); the lever is closed here' % h['mean_gain_pct']
    else:
        a['decision'] = 'UNDECIDED'
        a['state'] = 'VALID: UNDECIDED (at +1.0 %% or more, missed: %s); no keep, no revert - a new job is an operator decision' % ', '.join(
            k for k, v in h['conditions'].items() if not v)
    if a.get('label'):
        a['state'] += '; read with the label "%s"' % a['label']
    return a


def verdict_for(dev):
    j = jobs_for(dev)
    if j is None:
        return {'dev': dev, 'state': 'NOT SUBMITTED (no job of round 29 step 2 for this device yet)'}
    job, first, is_rerun = j
    out = analyse(dev, job['id'], R + reduce.result_name(job), L + '%s.log' % job['id'])
    if is_rerun and 'valid' in out:
        fj = next((x for x in json.load(open(ROOT + '/fleet-jobs-all.json')) if x['id'] == first), {'id': first, 'name': NAME % dev})
        out['first_job'] = decide(analyse(dev, first, R + reduce.result_name(fj), L + '%s.log' % first))
    return decide(out, out.pop('first_job', None) if is_rerun else None)


def summary(outs):
    print('DEV       VALID  DECISION   old     defaults  table    alt    | defaults vs table: mean / se / favour / robust | V2 table vs old | H2   label')
    for o in outs:
        if 'decision' not in o:
            print('%-9s  %s' % (o['dev'], o['state']))
            continue
        h, v2 = o['h1'], o['v2']
        print('%-9s  %-5s  %-9s  %6.2f  %8.2f  %6.2f  %6.2f  | %+6.3f / %s / %d/6 / %+6.3f  | %+6.3f (se %s; ref %s) | %-4s  %s' % (
            o['dev'], o['valid'], o['decision'], o['means']['old'], o['means']['defaults'], o['means']['table'], o['means']['alt'],
            h['mean_gain_pct'], 'n/a' if h['se_pct'] is None else '%.3f' % h['se_pct'], h['pairs_positive'], h['robust_gain_pct'],
            v2['mean_gain_pct'], 'n/a' if v2['se_pct'] is None else '%.3f' % v2['se_pct'], v2['reference'],
            o['h2']['holds'], (o.get('label') or '-')))
        print('          %s' % o['state'])
        print('          V2 as the sentence names it (defaults against old): %+.3f %% (se %s) - reported only' % (
            o['v2_literal_pair']['mean_gain_pct'], 'n/a' if o['v2_literal_pair']['se_pct'] is None else '%.3f' % o['v2_literal_pair']['se_pct']))


def fixture_factory():
    """A builder of r29-shaped (result file, log) pairs for ONE job, moulded on the recorded round-27 log of node A (never the
    real record). For self-tests only: tools/r29_closeout.py builds its cases with it. Returns build(tmp, name, gains, ...)."""
    arms = json.load(open(R + 'fleet-r27-m5pro-a.json'))['ab']['arms']
    # the recorded r27 log of node A is the mould: old and stock are measured arms there
    src = L + 'job_j76qky2q7ktmtj6.log'
    ls = ablog.lines(src)
    obj, i0, i1 = ablog.result_json(ls)
    assert obj is not None and 'stats' in obj, 'the mould log has no summary block'
    head = [s for k, s in enumerate(ls) if not (i0 <= k <= i1) and not s.startswith(('RAWRESULT ', 'KNOBPROOF ', 'NLMARK ', 'FAILRESULT', 'FAILTRACE'))]
    raw = {}
    for s in ls:
        mm = RAW.match(s)
        if mm:
            raw[mm.group(1)] = mm.group(2)
    old = arms['old']['runs']
    stock = arms['stock']['runs']

    def build(tmp, name, gains, alt_gain=1.5, table_gains=None, bad_proof=None, bad_ids=None, dev='m5pro-a'):
        """An r29-shaped result file and log for one job. `table` = the recorded stock arm (times (1 + table_gains/100) when given)."""
        table = {('new-table-' + k[len('new-stock-'):]): stock[k] * (1.0 + tg / 100.0) for k, tg in zip(sorted(stock), table_gains or [0.0] * 6)}
        dflt = {('new-defaults-' + k[len('new-stock-'):]): table['new-table-' + k[len('new-stock-'):]] * (1.0 + g / 100.0) for k, g in zip(sorted(stock), gains)}
        alt = {('new-alt-' + k[len('new-stock-'):]): table['new-table-' + k[len('new-stock-'):]] * (1.0 + alt_gain / 100.0) for k in sorted(stock)}
        runs = {'old': dict(old), 'defaults': dflt, 'table': table, 'alt': alt}

        def stat(v):
            mean = sum(v) / len(v)
            return {'n': len(v), 'mean': round(mean, 3), 'best': round(max(v), 3), 'worst': round(min(v), 3), 'spread_rel': round((max(v) - min(v)) / mean, 4)}
        samples = {a: {'old': old, 'defaults': dflt, 'table': table, 'alt': alt}[a] for a in ARMS}
        keys = {'old': 'old_d7', 'defaults': 'new_defaults_d7', 'table': 'new_table_d7', 'alt': 'new_alt_d7'}
        summary_obj = {'candidate': 'fixture', 'node': obj.get('node'),
                       'samples': {keys[a]: samples[a] for a in ARMS}, 'stats': {keys[a]: stat(list(samples[a].values())) for a in ARMS},
                       'compare_new_minus_old': {}, 'ids_sha': {}, 'ids_identical': True, 'reps_per_run': {}, 'accepted': {}, 'ttft': {},
                       'warmup_tps': {'warmup-defaults': 140.0, 'warmup-table': 138.0, 'warmup-alt': 139.0},
                       'markers': {}}
        lines = list(head)
        fam, tcfg, acfg = CFG[dev]['fam'], CFG[dev]['table'], CFG[dev]['alt']
        pick = 'FA_VEC_PICK fam=%d type=q4_0 dk=128 dv=128 kvb=2 qb=4 %%s' % fam
        for t in all_tags() + WARM:
            a = 'old' if t.startswith('old-') else t.split('-')[1]
            d = json.loads(raw['old-d7' if a == 'old' else 'new-stock-d7'])
            d['tag'] = t
            d['median_tps'] = 140.0 if t in WARM else runs[a][t]
            if bad_ids and t == bad_ids:
                d['ids_sha'] = ['0000000000000000']
            summary_obj['ids_sha'][t] = d['ids_sha']
            lines.append('RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps(d)))
        lines.append('[10:33:40] settle: 1502s after the build (>= 1500s, 1-min load 1.21 < 1.5); thermal record: none')
        lines.append('[10:33:40] node: Mac17,16 Apple M5 Pro 48 GB  load: 1.21 1.30 1.35')
        lines.append('[11:12:10] end of the timed phase: load: 1.30 1.28 1.31; thermal record: none')
        base = tags_of(src)
        for t in all_tags():
            a = 'old' if t.startswith('old-') else t.split('-')[1]
            parts = list(base.get('old-d7' if a == 'old' else 'new-stock-d7', []))
            if a == 'table':
                parts.append(cfg_line(tcfg))
                parts.append(pick % ('q=%d ne=%d src=switch' % tcfg))
            if a == 'alt':
                parts.append(cfg_line(acfg))
                parts.append(pick % ('q=%d ne=%d src=switch' % acfg))
            if a == 'defaults':
                parts.append(pick % 'q=2 ne=4 src=row')
                parts.append('FA_VEC_PICK fam=%d type=q8_0 dk=64 dv=64 kvb=2 qb=0 q=1 ne=2 src=row' % fam)
                if bad_proof == 'no_row_line' and t == 'new-defaults-d7-r4':
                    parts = [x for x in parts if ' src=row' not in x or 'q4_0' not in x]
                if bad_proof == 'other_config' and t == 'new-defaults-d7-r2':
                    parts = [x for x in parts if 'q4_0' not in x] + [pick % 'q=1 ne=4 src=row']
                if bad_proof == 'switch_leak' and t == 'new-defaults-d7-r3':
                    parts.append(cfg_line((2, 4)))
            if a == 'table' and bad_proof == 'table_without_line' and t == 'new-table-d7-r5':
                parts = [x for x in parts if not x.startswith('FA_VEC_CFG')]
            lines.append('KNOBPROOF tag=%s %s ' % (t, ' ; '.join(parts)))
        for w in WARM:
            lines.append('KNOBPROOF tag=%s IQ2XXS_MV_TUNING variant=cg_oh smem=2176 selected=1 ' % w)
        lines.append('[11:12:10] candidate binaries differ from the fixed stack')
        lines.append('ab rc=0')
        res = {'job': 'job_fixture', 'ab': reduce.reduce_ab(summary_obj, lines)}
        d = os.path.join(tmp, name)
        os.makedirs(d, exist_ok=True)
        rp, lp = os.path.join(d, 'res.json'), os.path.join(d, 'log.txt')
        open(rp, 'w').write(json.dumps(res, indent=1, sort_keys=True) + '\n')
        open(lp, 'w').write('\n'.join(lines) + '\n')
        return rp, lp

    def all_tags():
        return [t for a in ARMS for t in TIMED[a]]

    def tags_of(path):
        return proof_tags(path)
    return build


def selftest():
    import copy
    import tempfile
    ok = True
    hashes = {f: hashlib.sha256(open(os.path.join(ROOT, f), 'rb').read()).hexdigest() for f in RECORD_FILES}

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-92s %s' % (name, 'OK' if cond else 'FAIL'))
        if not cond and isinstance(detail, dict):
            for k in ('valid', 'v1_ok', 'proof_ok', 'v2_ok', 'invalid_because', 'decision', 'proof', 'v1', 'v2', 'h1', 'ids'):
                if k in detail:
                    print('      %s: %s' % (k, json.dumps(detail[k], sort_keys=True)[:500]))

    print('paired gains against the recorded r27 numbers (fleet-r27-m5pro-a.json, job_j76qky2q7ktmtj6):')
    arms = json.load(open(R + 'fleet-r27-m5pro-a.json'))['ab']['arms']
    m, se = mean_se(paired_gains(arms['defaults']['runs'], arms['stock']['runs'], 'new-defaults-', 'new-stock-'))
    chk('defaults vs stock +1.952 se 0.113 (recorded)', abs(m - 1.952) < 0.011 and abs(se - 0.113) < 0.011)
    m, se = mean_se(paired_gains(arms['stock']['runs'], arms['old']['runs'], 'new-stock-', 'old-'))
    chk('stock vs old +1.848 se 0.241 (the registered V2 reference of M5 Pro A)', abs(m - 1.848) < 0.011 and abs(se - 0.241) < 0.011)

    build = fixture_factory()

    print('built r29-shaped cases (from the recorded r27 job; never the real record):')
    with tempfile.TemporaryDirectory() as tmp:
        keep = [2.1, 2.4, 1.9, 2.3, 2.0, 2.2]
        o = decide(analyse('m5pro-a', 'job_fixture', *build(tmp, 'kept', keep)))
        chk('KEPT: defaults +2.15 % (se 0.08), table vs old +1.848 = the reference', o.get('decision') == 'KEPT' and o['valid'] and o['h2']['holds'], o)
        rp = json.load(open(os.path.join(tmp, 'kept', 'res.json')))['ab']['pairs']['vs_table']
        chk('   the result file carries the pairs against table (reduce.py): %+.3f / %s and alt %+.3f' % (
            rp['defaults']['mean_gain_pct'], rp['defaults']['se_pct'], rp['alt']['mean_gain_pct']),
            abs(rp['defaults']['mean_gain_pct'] - o['h1']['mean_gain_pct']) < 0.011 and abs(rp['defaults']['se_pct'] - o['h1']['se_pct']) < 0.011
            and abs(rp['alt']['mean_gain_pct'] - o['h2']['mean_gain_pct']) < 0.011)
        o = decide(analyse('m5pro-a', 'job_fixture', *build(tmp, 'rejected', [0.4, 0.2, 0.5, 0.3, 0.1, 0.3])))
        chk('REJECTED: candidate +0.30 % (valid, not +1.0 %)', o.get('decision') == 'REJECTED', o)
        o = decide(analyse('m5pro-a', 'job_fixture', *build(tmp, 'undecided_se', [4.0, -0.5, 3.5, 0.0, 3.0, 2.0])))
        chk('UNDECIDED: +2.0 % but the mean is under 3 x its se', o.get('decision') == 'UNDECIDED' and o['valid'] and not o['h1']['conditions']['paired mean >= 3 x se'], o)
        o = decide(analyse('m5pro-a', 'job_fixture', *build(tmp, 'undecided_ids', keep, bad_ids='new-defaults-d7-r3')))
        chk('UNDECIDED: +2.15 % but one run has other ids (never kept; V1 holds: ids present)', o.get('decision') == 'UNDECIDED' and o['valid'] and not o['h1']['conditions']['identical ids 280359ac9279c7e0 in every run'], o)
        o = decide(analyse('m5pro-a', 'job_fixture', *build(tmp, 'undecided_pairs', [5.0, 5.0, 5.0, 5.0, -4.0, 5.0])))
        chk('UNDECIDED: +3.5 % with 5 of 6 pairs positive but the mean under 3 x its se', o.get('decision') == 'UNDECIDED' and o['h1']['conditions']['>= 5 of 6 pairs positive']
            and not o['h1']['conditions']['paired mean >= 3 x se'], o)
        for mode in ('no_row_line', 'other_config', 'switch_leak', 'table_without_line'):
            o = decide(analyse('m5pro-a', 'job_fixture', *build(tmp, 'inv_' + mode, keep, bad_proof=mode)))
            chk('INVALID first job (%s): one jy rerun' % mode, o.get('decision') == 'INVALID' and 'jy rerun job_fixture' in o['state'] and not o['proof_ok'] and o['v1_ok'] and o['v2_ok'], o)
        far = [5.0, 5.2, 4.8, 5.1, 4.9, 5.0]
        f = decide(analyse('m5pro-a', 'job_first', *build(tmp, 'first_v2', keep, table_gains=far)))
        r = analyse('m5pro-a', 'job_rerun', *build(tmp, 'rerun_v2', keep, table_gains=far))
        o = decide(r, f)
        chk('re-run failing V2 the same way, clean decision pair -> KEPT with the label', o.get('decision') == 'KEPT' and o.get('label') == 'kept with the reference arm disturbed in both jobs' and f.get('decision') == 'INVALID', o)
        chk('   V2 read: table vs old %+.3f %% is outside 2.5 %% of +1.848 (se %.3f <= 1.5)' % (o['v2']['mean_gain_pct'], o['v2']['se_pct']), not o['v2_ok'] and not o['v2']['within_2.5_of_the_reference'] and o['v2']['se_le_1.5'], o['v2'])
        r = analyse('m5pro-a', 'job_rerun', *build(tmp, 'rerun_v2_dirty', [1.2, 2.4, 1.9, 0.4, 2.0, 2.2], table_gains=far))
        o = decide(r, f)
        chk('re-run failing V2 the same way, one pair at +0.4 % -> UNDECIDED', o.get('decision') == 'UNDECIDED' and not o['fallback']['every defaults-table pair >= +1.0 %'], o)
        r = analyse('m5pro-a', 'job_rerun', *build(tmp, 'rerun_v1', keep, bad_proof='no_row_line'))
        o = decide(r, f)
        chk('re-run failing the proof (V1) -> UNDECIDED, no fallback', o.get('decision') == 'UNDECIDED' and 'fallback' not in o, o)
        o = decide(analyse('m5pro-a', 'job_fixture', *build(tmp, 'near_ref', keep, table_gains=[0.5, 0.6, 0.4, 0.5, 0.55, 0.45])))
        chk('V2 holds 2.3 % from the reference (|2.348 - 1.848| = 0.5 <= 2.5)', o['valid'] and o['v2_ok'], o['v2'])
    for f, h in hashes.items():
        chk('the real %s is unchanged by the self-test' % f, hashlib.sha256(open(os.path.join(ROOT, f), 'rb').read()).hexdigest() == h)
    print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return ok


def main():
    if '--selftest' in sys.argv:
        sys.exit(0 if selftest() else 1)
    devs = [a for a in sys.argv[1:] if a in CFG] or list(CFG)
    outs = [verdict_for(d) for d in devs]
    summary(outs)
    print()
    print(json.dumps(outs, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
