#!/usr/bin/python3
"""m3uns_report.py - read one job of the M3 Ultra no-speculation climb (fleet record: Round 34, climb M3U-NS).

usage: m3uns_report.py <climb round>       the job 'skippy-inkling2-m3uns-c<round>-m3ultra-<bundle>' (its re-run when one exists)
       m3uns_report.py --selftest          built cases only; the real record is not read
The rule is Part A "Round 34" of record/FLEET.md, applied as written. The tool prints; it writes nothing.
Arms (the round-30 harness run_ab_sync.sh with INKLING2_AB_D0=1), six interleaved repetitions:
    old-d7 | new-<label>-d7 | new-<label>-d0 | old-d0.
The climb's metric is depth 0 (no speculation): the candidate against the baseline arm, paired repetition by repetition.
The depth-7 gain is reported with it and never decided on.
"""
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog    # noqa: E402
import reduce   # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R, L = ROOT + '/record/results/', ROOT + '/job-logs/'
REF_ID = '280359ac9279c7e0'
LIMIT = 0.12
SUFFIXES = ['', '-r2', '-r3', '-r4', '-r5', '-r6']
NAME = 'skippy-inkling2-m3uns-c%d-m3ultra-'
BIN_DIFFER = 'candidate binaries differ from the fixed stack'
BENCH = re.compile(r'\] bench (\S+) \((\S+) depth (\d+)')
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\); thermal record: (.*)$')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\); thermal record: (.*)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')


def r3(x):
    return round(float(x), 3)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals)


def robust(vals):
    """The record's robust mean: runs more than 10 % from the median run excluded."""
    med = statistics.median(vals)
    return statistics.mean([v for v in vals if abs(v / med - 1.0) <= 0.10])


def thermal_clean(text):
    """The reading fixed before any submit: every clause of the record starts with 'No '."""
    clauses = [c.strip() for c in (text or '').split(';') if c.strip()]
    return bool(clauses) and all(c.startswith('No ') for c in clauses)


def report_for(n, ab, ls, jid=None, is_rerun=False, node=None):
    """The reading of one job: (the result file's `ab` block, the job log's lines)."""
    out = {'round': n, 'node': node, 'job': jid, 'is_rerun': is_rerun, 'label_note': None}
    cands = sorted(k for k in (ab.get('arms_d0') or {}) if k != 'old')
    out['candidate'] = cands[0] if len(cands) == 1 else None
    cand = out['candidate'] or 'none'
    CELLS = ('old_d7', '%s_d7' % cand, '%s_d0' % cand, 'old_d0')
    PRE = {'old_d7': 'old-d7', 'old_d0': 'old-d0', '%s_d7' % cand: 'new-%s-d7' % cand, '%s_d0' % cand: 'new-%s-d0' % cand}
    BIN = {c: ('bin-old' if c.startswith('old') else 'bin-new') for c in CELLS}
    DEPTH = {c: c[-1] for c in CELLS}
    arms = {}
    for c in CELLS:
        src = (ab.get('arms') or {}) if c.endswith('d7') else (ab.get('arms_d0') or {})
        name = 'old' if c.startswith('old') else cand
        arms[c] = {}
        for tag, v in ((src.get(name) or {}).get('runs') or {}).items():
            if tag.startswith(PRE[c]) and not tag.endswith('r%d' % 0):
                arms[c][tag[len(PRE[c]):]] = v
    obj, _, _ = ablog.result_json(ls)
    obj = obj or {}
    ids = obj.get('ids_sha', {}) or {}
    reps = obj.get('reps_per_run', {}) or {}
    bench, fatal = {}, []
    for s in ls:
        m = BENCH.search(s)
        if m:
            bench.setdefault(m.group(1), []).append((m.group(2), m.group(3)))
        if 'FATAL' in s:
            fatal.append(s)
    # ---- V1
    v1 = [('ab rc=0', ab.get('ab_rc') == 'ab rc=0'),
          ('done (failed arms: 0)', bool(ab.get('done_line')) and ab['done_line'].endswith('done (failed arms: 0)')),
          ('no FATAL line', not fatal),
          ('the candidate binaries differ from the baseline', any(s.endswith(BIN_DIFFER) for s in ls)),
          ('24 timed records, 6 per arm', all(sorted(arms[c]) == SUFFIXES for c in CELLS)),
          ('3 repetitions per run', bool(reps) and set(reps.values()) == {3}),
          ('every run was served by its binary at its depth',
           all(bench.get(PRE[c] + s) == [(BIN[c], DEPTH[c])] for c in CELLS for s in arms[c]))]
    out['v1'] = v1
    # ---- V2 (tokens)
    per_arm = {c: sorted({x for s in arms[c] for x in ids.get(PRE[c] + s, [])}) for c in CELLS}
    ids_ok = all(per_arm[c] == [REF_ID] for c in CELLS)
    out['v2'] = {'ids_per_arm': per_arm, 'reference_in_all_four_arms': ids_ok,
                 'accepted': {c: (obj.get('accepted') or {}).get(PRE[c]) for c in ('old_d7', '%s_d7' % cand)}}
    # ---- V3 (load)
    settle = [s for s in ls if re.search(r'\] settle: ', s)]
    gave_up = [m for m in (SETTLE_GAVE_UP.search(s) for s in settle) if m]
    ok_m = [m for m in (SETTLE_OK.search(s) for s in settle) if m]
    end_m = [m for m in (END_LINE.search(s) for s in ls) if m]
    limit = float(ok_m[-1].group(4)) if ok_m else (float(gave_up[-1].group(3)) if gave_up else None)
    load_end = float(end_m[-1].group(1)) if end_m else None
    th_start = (ok_m[-1].group(5) if ok_m else (gave_up[-1].group(4) if gave_up else ''))
    th_end = end_m[-1].group(4) if end_m else ''
    clean = bool(ok_m) and not gave_up and load_end is not None and limit is not None and load_end < limit \
        and thermal_clean(th_start) and thermal_clean(th_end)
    out['v3'] = {'settle': settle[-1] if settle else None, 'settled_after_s': int(ok_m[-1].group(1)) if ok_m else None,
                 'gave_up': bool(gave_up), 'load_limit': limit, 'load_at_end': load_end,
                 'loads_at_end': end_m[-1].groups()[:3] if end_m else None, 'records_clean': clean,
                 'thermal_at_start': th_start[:300], 'thermal_at_end': th_end[:300]}
    # ---- V4: spreads, with ONE tolerated dipped run (excluded with its whole repetition, on clean records only)
    dipped = {}
    for c in CELLS:
        vals = arms[c]
        d = []
        if len(vals) == 6:
            med = statistics.median(vals.values())
            for s, v in vals.items():
                others = [x for t, x in vals.items() if t != s]
                if v < 0.75 * med and len(others) == 5 and spread(others) <= LIMIT:
                    d.append(s)
        dipped[c] = d
    n_d = sum(len(v) for v in dipped.values())
    spreads = {c: (r3(spread(list(arms[c].values()))) if len(arms[c]) >= 2 else None) for c in CELLS}
    excl, after = None, None
    if all(v is not None and v <= LIMIT for v in spreads.values()):
        v4_ok = True
    elif n_d == 1 and clean:
        c = next(x for x in dipped if dipped[x])
        excl = (c, dipped[c][0])
        keep = {c2: {s: v for s, v in arms[c2].items() if s != excl[1]} for c2 in CELLS}
        after = {c2: r3(spread(list(keep[c2].values()))) for c2 in CELLS}
        v4_ok = all(v is not None and v <= LIMIT for v in after.values())
    else:
        v4_ok = False
    out['v4'] = {'spread_pct': {c: (None if v is None else r3(100.0 * v)) for c, v in spreads.items()}, 'dipped_runs': dipped,
                 'spread_after_exclusion_pct': None if after is None else {c: r3(100.0 * v) for c, v in after.items()},
                 'excluded_repetition': None if excl is None else {'arm': excl[0], 'suffix': excl[1]}, 'ok': v4_ok}
    v1_ok = all(ok for _, ok in v1)
    out['valid'] = v1_ok and ids_ok and v4_ok
    out['invalid_because'] = [k for k, ok in v1 if not ok] + ([] if v4_ok else ['V4 spread'])
    out['label_note'] = 'lower bound (node busy)' if gave_up else None       # the label follows the settle record
    # ---- the cells and the paired gains (the kept runs)
    skip = {excl[1]} if excl else set()
    kept = {c: {s: v for s, v in arms[c].items() if s not in skip} for c in CELLS}
    out['means'] = {c: (r3(statistics.mean(kept[c].values())) if kept[c] else None) for c in CELLS}
    out['runs'] = arms
    out['kept'] = kept
    out['n_kept'] = {c: len(kept[c]) for c in CELLS}
    for dep in ('0', '7'):
        a, b = kept['%s_d%s' % (cand, dep)], kept['old_d%s' % dep]
        gains = [100.0 * (a[s] / b[s] - 1.0) for s in sorted(a) if s in b]
        g = {'n': len(gains), 'mean_pct': r3(statistics.mean(gains)) if gains else None,
             'se_pct': r3(statistics.stdev(gains) / len(gains) ** 0.5) if len(gains) > 1 else None,
             'pairs_in_favour': sum(1 for x in gains if x > 0), 'pair_gains_pct': [r3(x) for x in gains]}
        g['robust_gain_pct'] = (r3(100.0 * (robust(list(a.values())) / robust(list(b.values())) - 1.0))
                                if a and b else None)
        g['se_limit_pct'] = None if g['mean_pct'] is None else r3(max(0.3, abs(g['mean_pct']) / 5.0))
        out['gain_d' + dep] = g
    # ---- the decision of the round: depth 0 only
    g = out['gain_d0']
    m, se, fav, nn = g['mean_pct'], g['se_pct'], g['pairs_in_favour'], g['n']
    if not v1_ok or not v4_ok:
        out['decision'], out['why'] = 'INVALID', None
    elif not ids_ok:
        out['decision'], out['why'] = 'REJECT', 'tokens differ'
    elif m >= 1.0 and se is not None and se <= g['se_limit_pct'] and fav >= nn - 1 and g['robust_gain_pct'] >= 1.0:
        out['decision'], out['why'] = 'KEPT', None
    elif m <= -1.0 and se is not None and se <= g['se_limit_pct'] and fav <= 1:
        out['decision'], out['why'] = 'REVERT', 'a measured loss at depth 0'
    else:
        out['decision'], out['why'] = 'NEUTRAL', ('the gain does not reach +1.0 %' if m is not None and m >= 0 else
                                                  'the loss does not resolve, or is below 1.0 %')
    return out


def state(o):
    tail = (' - ' + o['label_note']) if o['label_note'] else ''
    if o['decision'] == 'INVALID':
        s = 'INVALID (%s)%s' % (', '.join(o['invalid_because']), tail)
        if o['job']:
            s += (' - the ONE allowed re-run: `jy rerun %s`' % o['job']) if not o['is_rerun'] else ' - NOT MEASURED (invalid twice)'
        return s
    s = o['decision'] + (' (%s)' % o['why'] if o.get('why') else '') + tail
    if o['v4']['excluded_repetition']:
        s += '; one dipped run excluded with its repetition (%s %s), %d runs per arm' % (
            o['v4']['excluded_repetition']['arm'], o['v4']['excluded_repetition']['suffix'] or 'r1', o['n_kept']['old_d0'])
    return s


def md_row(o):
    cand = o['candidate'] or 'none'
    g0, g7 = o['gain_d0'], o['gain_d7']
    f = lambda x: '-' if x is None else '%.3f' % x      # noqa: E731
    return '| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
        o['job'], f(o['means']['old_d0']), f(o['means']['%s_d0' % cand]), f(g0['mean_pct']),
        ('%s / %d of %d' % (f(g0['se_pct']), g0['pairs_in_favour'], g0['n'])), f(o['means']['old_d7']),
        f(o['means']['%s_d7' % cand]), f(g7['mean_pct']), state(o))


def read(n):
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(NAME % n)]
    reruns = [j for j in js if j.get('rerun_of')]
    j, is_rerun = (reruns[-1], True) if reruns else ((js[0], False) if js else (None, False))
    if j is None:
        return None
    ab = json.load(open(R + reduce.result_name(j)))['ab']
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    return report_for(n, ab, ls, jid=j['id'], is_rerun=is_rerun, node=j.get('node') or j.get('machine'))


def render(o):
    cand = o['candidate'] or 'none'
    print('climb round %d - job %s%s - node %s - candidate arm %r' % (o['round'], o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node'], cand))
    print('STATE: ' + state(o))
    for dep in ('0', '7'):
        g = o['gain_d' + dep]
        print('depth %s: baseline %s | candidate %s | paired gain %s %% (se %s, limit %s; %d of %d pairs in favour; robust %s %%)' % (
            dep, o['means']['old_d%s' % dep], o['means']['%s_d%s' % (cand, dep)], g['mean_pct'], g['se_pct'], g['se_limit_pct'],
            g['pairs_in_favour'], g['n'], g['robust_gain_pct']))
    print('spreads %s %% | dipped %s | excluded %s' % (o['v4']['spread_pct'], {c: v for c, v in o['v4']['dipped_runs'].items() if v},
                                                  o['v4']['excluded_repetition']))
    print('settle: %s' % (o['v3']['settle'] or 'none')[:200])
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V2: reference in all four arms = %s (%s)' % (o['v2']['reference_in_all_four_arms'], o['v2']['ids_per_arm']))
    print(md_row(o))


# ---------------------------------------------------------------- self-test (built cases only)
def fixture(gain=20.0, gain7=20.0, cand='metal', busy=False, dips=(), ramp=0.0, noise=None, ids=None, failed=0, rc=0, base=36.7):
    """A built job: (the result file's `ab` block as tools/reduce.py writes it, the job log's lines)."""
    offs = [1.0 + ramp * (i - 2.5) for i in range(6)]        # the same shape in every arm
    fac = (lambda i: (noise or [1.0] * 6)[i])
    keys = ['old-d7', 'new-%s-d7' % cand, 'old-d0', 'new-%s-d0' % cand]
    vals = {'old-d7': [106.5 * o for o in offs], 'old-d0': [base * o for o in offs],
            'new-%s-d7' % cand: [106.5 * (1 + gain7 / 100.0) * o * fac(i) for i, o in enumerate(offs)],
            'new-%s-d0' % cand: [base * (1 + gain / 100.0) * o * fac(i) for i, o in enumerate(offs)]}
    for pre, sfx in dips:
        vals[pre][SUFFIXES.index(sfx)] *= 0.70
    runs = {k: {(k + s): v for s, v in zip(SUFFIXES, vals[k])} for k in vals}

    def arm(k):
        v = vals[k]
        return {'depth': k[-2:], 'n': 6, 'mean_tps': r3(statistics.mean(v)), 'runs': runs[k], 'robust_mean_tps': r3(robust(v))}
    ab = {'ab_rc': 'ab rc=%d' % rc, 'done_line': '[01:00:00] done (failed arms: %d)' % failed,
          'arms': {'old': arm('old-d7'), cand: arm('new-%s-d7' % cand)},
          'arms_d0': {'old': arm('old-d0'), cand: arm('new-%s-d0' % cand)}}
    th = 'No thermal warning level has been recorded;No performance warning level has been recorded;No CPU power status has been recorded;'
    ls = ['[01:00:00] ' + BIN_DIFFER]
    ls.append('[01:00:00] settle: stopped waiting after 2400s (1-min load 1.97, limit 1.5); thermal record: ' + th if busy
              else '[01:00:00] settle: 1500s after the build (>= 1500s, 1-min load 1.10 < 1.5); thermal record: ' + th)
    ls.append('[01:00:00] node: Mac15,14 Apple M3 Ultra 256 GB  load: 1.10 1.20 1.30')
    for k in keys:
        b = 'bin-old' if k.startswith('old') else 'bin-new'
        for s in SUFFIXES:
            ls.append('[01:00:00] bench %s%s (%s depth %s) load: 1.1 1.2 1.3' % (k, s, b, k[-1]))
    ls.append('[01:00:00] end of the timed phase: load: %s; thermal record: %s' % (('1.90 1.80 1.70' if busy else '0.99 1.10 1.20'), th))
    obj = {'ids_sha': {k + s: [(ids or {}).get(k, REF_ID)] for k in keys for s in SUFFIXES},
           'reps_per_run': {k + s: 3 for k in keys for s in SUFFIXES}}
    ls += json.dumps(obj, indent=1).split('\n') + [ab['done_line'], ab['ab_rc']]      # the JSON block: one top-level { ... }
    return ab, ls


def selftest():
    rd = lambda **k: report_for(1, *fixture(**k), jid='job_x', node='macstudio-4f19n3')      # noqa: E731
    n = 0

    def ok(cond, what):
        nonlocal n
        assert cond, what
        n += 1
    o = rd()
    ok(o['valid'] and o['decision'] == 'KEPT', 'clean +20 % is VALID and KEPT')
    ok(abs(o['gain_d0']['mean_pct'] - 20.0) < 1e-6 and o['gain_d0']['pairs_in_favour'] == 6, 'the paired gain is 20.0 % on 6 of 6')
    ok(o['label_note'] is None and o['means']['old_d0'] == 36.7 and o['means']['metal_d0'] == r3(36.7 * 1.2), 'the means')
    o = rd(busy=True)
    ok(o['valid'] and o['label_note'] == 'lower bound (node busy)' and 'lower bound' in state(o), 'a busy node labels a valid job')
    o = rd(dips=[('old-d0', '-r3')])
    ok(o['valid'] and o['decision'] == 'KEPT' and o['n_kept'] == {c: 5 for c in o['n_kept']}, 'one dipped run on clean records is excluded with its repetition')
    ok(o['v4']['excluded_repetition'] == {'arm': 'old_d0', 'suffix': '-r3'}, 'the excluded repetition is named')
    o = rd(busy=True, dips=[('old-d0', '')])
    ok(not o['valid'] and 'V4 spread' in o['invalid_because'] and o['decision'] == 'INVALID', 'a dipped run on unclean records is invalid')
    o = rd(dips=[('old-d0', ''), ('new-metal-d0', '-r2')])
    ok(not o['valid'] and o['decision'] == 'INVALID', 'two dipped runs are invalid')
    o = rd(ramp=0.05)
    ok(not o['valid'] and all(v > 12 for v in o['v4']['spread_pct'].values()), 'a 25 % spread without a single dipped run is invalid')
    o = rd(ids={'new-metal-d0': 'deadbeef00000000'})
    ok(not o['valid'] and o['decision'] == 'REJECT' and o['why'] == 'tokens differ', 'different tokens reject the candidate')
    o = rd(gain=-5.0, gain7=-5.0)
    ok(o['valid'] and o['decision'] == 'REVERT', 'a resolving 5 % loss is REVERT')
    o = rd(gain=0.5, gain7=0.5)
    ok(o['valid'] and o['decision'] == 'NEUTRAL', 'a +0.5 % gain is NEUTRAL')
    o = rd(gain=5.0, noise=[0.95, 1.05, 0.95, 1.05, 0.95, 1.05])
    ok(o['valid'] and o['decision'] == 'NEUTRAL' and o['gain_d0']['se_pct'] > o['gain_d0']['se_limit_pct'], 'a +5 % gain with a large standard error is NEUTRAL')
    o = rd(gain=4.0, noise=[1.06, 0.94, 1.06, 0.94, 1.06, 0.94])
    ok(o['valid'] and o['decision'] == 'NEUTRAL' and o['gain_d0']['pairs_in_favour'] == 3, 'a gain with three pairs against is NEUTRAL')
    o = rd(failed=1)
    ok(not o['valid'] and 'done (failed arms: 0)' in o['invalid_because'] and o['decision'] == 'INVALID', 'a failed arm is invalid')
    ok('jy rerun job_x' in state(o), 'the first invalid job names the one allowed re-run')
    ok('NOT MEASURED' in state(report_for(1, *fixture(failed=1), jid='job_x', is_rerun=True)), 'an invalid re-run is NOT MEASURED')
    ab, ls = fixture(gain=7.0)
    ok(rd(gain=1000.0)['decision'] == 'KEPT', 'a large gain is kept')
    o = report_for(1, {'ab_rc': None}, [], jid=None)
    ok(o['candidate'] is None and o['decision'] == 'INVALID' and o['means']['old_d0'] is None, 'an empty input reads as INVALID without raising')
    print('m3uns_report selftest: %d checks OK' % n)


def main():
    if '--selftest' in sys.argv:
        return selftest()
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    assert len(pos) == 1 and pos[0].isdigit(), __doc__
    o = read(int(pos[0]))
    if o is None:
        print('climb round %s: no job in fleet-jobs-all.json' % pos[0])
        return 1
    render(o)
    return 0


if __name__ == '__main__':
    sys.exit(main())
