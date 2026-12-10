#!/usr/bin/python3
"""r33_report.py - round 33, the PR table bench: validity as registered (Part A 'Round 33' of record/FLEET.md), then the four cells.

usage: r33_report.py [<device> ...] | --selftest        default: every device whose job exists; prints; WRITES NOTHING
  arm `old-d7`  = main, with speculation        arm `old-d0`        = main, no speculation (target only)
  arm `new-change-d7` = this change, with speculation     arm `new-change-d0` = this change, no speculation
A device's job is VALID when
  V1  `ab rc=0`; `done (failed arms: 0)`; no FATAL line; the job log holds the two tree lines once each (this change: prepared tip
      41900c97..., tree 30f38176...; main: prepared tip 9c7bb40d..., tree 24461fae...) and 'the binaries differ'; 24 timed records,
      6 per arm, 3 repetitions per run; every run of an arm was served by its binary at its depth (the harness's `bench` lines);
  V2  one ids value within each arm; both depth-7 arms carry the reference 280359ac9279c7e0; the depth-0 values are recorded and the
      two binaries' depth-0 values are compared (a difference is reported with the row: 'tokens differ at depth 0'; it does not
      invalidate the speed measurement, whose token counts are the same);
  V3  the settle record and the loads at both ends are part of the result; a settle that gave up -> the label 'lower bound (node busy)';
      the records are clean when the settle reached its load limit, the end-of-phase 1-min load is below it and every thermal clause
      starts with 'No ' (the reading fixed before the round-31 submits);
  V4  each of the four arms' spread is at most 12 %. ONE dipped run per job is tolerated on clean records: a run more than 25 % below
      its arm's median when the arm's other five runs lie within 12 % of each other; it is excluded with its whole repetition (all four
      arms) and the spreads are read on the five. A second dipped run -> invalid. A dipped run on unclean records -> invalid.
INVALID -> the ONE allowed `jy rerun <job id>` (printed by this tool, issued by hand); invalid twice -> NOT MEASURED: the row's cells
stay empty with the reason. Round 33 is a measurement: no keep/revert decision is taken here.
Prints per device: the validity, the four means (the mean of the kept runs), this change's paired gain against main at depth 7 and at
depth 0 (mean, standard error, pairs in favour), and the markdown row of the PR table. Every number is read from the device's own job
log (through its result file and the log's JSON block).
"""
import hashlib
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog  # noqa: E402
import make_prbench as M  # noqa: E402

ROOT = M.ROOT
R, L = ROOT + '/record/results/', ROOT + '/job-logs/'
DEVS = [d for d, _ in M.DEVS]
LABEL = {'m1ultra': 'M1 Ultra', 'm2air': 'M2 Air', 'm3ultra': 'M3 Ultra', 'm5pro-a': 'M5 Pro A', 'm5pro-b': 'M5 Pro B', 'm6b': 'M6 b'}
CELLS = ('main_d0', 'main_d7', 'change_d0', 'change_d7')          # the PR table's column order
PRE = {'main_d0': 'old-d0', 'main_d7': 'old-d7', 'change_d0': 'new-change-d0', 'change_d7': 'new-change-d7'}
BIN = {'main_d0': 'bin-old', 'main_d7': 'bin-old', 'change_d0': 'bin-new', 'change_d7': 'bin-new'}
DEPTH = {'main_d0': '0', 'main_d7': '7', 'change_d0': '0', 'change_d7': '7'}
SUFFIXES = ['', '-r2', '-r3', '-r4', '-r5', '-r6']
REF_ID = M.REF_ID
LIMIT = 0.12
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\); thermal record: (.*)$')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\); thermal record: (.*)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')
R30 = {'m3ultra': 'fleet-r30-m3ultra.json', 'm5pro-a': 'fleet-r30-m5pro-a.json', 'm5pro-b': 'fleet-r30-m5pro-b.json', 'm6b': 'fleet-r30-m6b.json'}


def r3(x):
    return round(float(x), 3)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals)


def thermal_clean(text):
    """The reading fixed before any submit: every clause of the record starts with 'No '."""
    clauses = [c.strip() for c in (text or '').split(';') if c.strip()]
    return bool(clauses) and all(c.startswith('No ') for c in clauses)


def jobs_for(dev):
    """The round-33 job of a device: the re-run when one exists, else the first job; None when the device has none."""
    p = ROOT + '/fleet-jobs-all.json'
    if not os.path.exists(p):
        return None
    js = [j for j in json.load(open(p)) if j['name'].startswith('skippy-inkling2-ab15-fleet-%s-%s-' % (M.ROUND, dev))]
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def report_for(dev, ab, ls, jid=None, is_rerun=False, node=None):
    """The reading of one device: (result file's `ab` block, the job log's lines)."""
    out = {'dev': dev, 'label': LABEL[dev], 'node': node, 'job': jid, 'is_rerun': is_rerun, 'label_note': None}
    g = M.gate_facts('\n'.join(ls))
    out['checkout'] = [s.split('skippy checkout: ', 1)[1].strip() for s in ls if '] skippy checkout: ' in s]
    obj, _, _ = ablog.result_json(ls)
    # ---- the four arms: {cell: {suffix: tps}}
    arms = {}
    for cell in CELLS:
        name = 'old' if cell.startswith('main') else 'change'
        src = ab['arms'] if cell.endswith('d7') else ab.get('arms_d0', {})
        arms[cell] = {}
        for tag, v in (src.get(name, {}).get('runs', {}) or {}).items():
            if tag.startswith(PRE[cell]):
                arms[cell][tag[len(PRE[cell]):]] = v
    ids = (obj or {}).get('ids_sha', {})
    reps = (obj or {}).get('reps_per_run', {})
    # ---- V1
    v1 = [('ab rc=0', ab.get('ab_rc') == 'ab rc=0'),
          ('done (failed arms: 0)', bool(ab.get('done_line')) and ab['done_line'].endswith('done (failed arms: 0)')),
          ('no FATAL line', not g['fatal']),
          ("this change's prepared tree is the recorded one", g['tree_new'] == [(M.NEW_TIP, M.NEW_TREE, '215')]),
          ("main's prepared tree is the recorded one", g['tree_old'] == [(M.OLD_TIP, M.OLD_TREE, '201')]),
          ('the binaries differ', g['binaries_differ']),
          ('24 timed records, 6 per arm', all(sorted(arms[c]) == SUFFIXES for c in CELLS)),
          ('3 repetitions per run', bool(reps) and set(reps.values()) == {3}),
          ('every run was served by its binary at its depth',
           all(g['bench'].get(PRE[c] + s) == [(BIN[c], DEPTH[c])] for c in CELLS for s in SUFFIXES if s in arms[c]))]
    out['v1'] = v1
    # ---- V2
    per_arm = {c: sorted({x for s in arms[c] for x in ids.get(PRE[c] + s, [])}) for c in CELLS}
    one_each = all(len(v) == 1 for v in per_arm.values())
    ref_d7 = per_arm['main_d7'] == [REF_ID] and per_arm['change_d7'] == [REF_ID]
    same_d0 = bool(one_each) and per_arm['main_d0'] == per_arm['change_d0']
    ids_ok = one_each and ref_d7
    out['v2'] = {'ids_per_arm': per_arm, 'one_value_per_arm': one_each, 'depth7_reference_in_both_arms': ref_d7, 'depth0_same_in_both_binaries': same_d0,
                 'accepted': {c: (obj or {}).get('accepted', {}).get(PRE[c]) for c in ('main_d7', 'change_d7')}}
    # ---- V3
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
                 'gave_up': bool(gave_up), 'load_limit': limit, 'load_at_end': load_end, 'loads_at_end': end_m[-1].groups()[:3] if end_m else None,
                 'records_clean': clean, 'thermal_at_start': th_start[:300], 'thermal_at_end': th_end[:300]}
    # ---- V4: spreads, with ONE tolerated dipped run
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
        v4_ok = all(v <= LIMIT for v in after.values())
    else:
        v4_ok = False
    out['v4'] = {'spread_pct': {c: None if v is None else r3(100.0 * v) for c, v in spreads.items()}, 'dipped_runs': dipped,
                 'spread_after_exclusion_pct': None if after is None else {c: r3(100.0 * v) for c, v in after.items()},
                 'excluded_repetition': None if excl is None else {'arm': excl[0], 'suffix': excl[1]}, 'ok': v4_ok}
    out['valid'] = all(ok for _, ok in v1) and ids_ok and v4_ok
    out['invalid_because'] = [n for n, ok in v1 if not ok] + ([] if ids_ok else ['V2 ids']) + ([] if v4_ok else ['V4 spread'])
    out['label_note'] = 'lower bound (node busy)' if gave_up else None       # the round-31 reading: the label follows the settle record
    out['tokens_note'] = None if same_d0 else 'tokens differ at depth 0'
    # ---- the cells and the paired gains (the kept runs)
    skip = {excl[1]} if excl else set()
    kept = {c: {s: v for s, v in arms[c].items() if s not in skip} for c in CELLS}
    out['means'] = {c: r3(statistics.mean(kept[c].values())) for c in CELLS if kept[c]}
    out['runs'] = arms
    out['kept'] = kept
    out['n_kept'] = {c: len(kept[c]) for c in CELLS}
    for dep in ('7', '0'):
        a, b = kept['change_d' + dep], kept['main_d' + dep]
        gains = [100.0 * (a[s] / b[s] - 1.0) for s in sorted(a) if s in b]
        out['gain_d' + dep] = {'n': len(gains), 'mean_pct': r3(statistics.mean(gains)) if gains else None,
                               'se_pct': r3(statistics.stdev(gains) / len(gains) ** 0.5) if len(gains) > 1 else None,
                               'pairs_in_favour': sum(1 for x in gains if x > 0), 'pair_gains_pct': [r3(x) for x in gains]}
    # the earlier measurement of 'main, with speculation' (round 30's `old` arm on the same pin), for reference
    p = R + R30.get(dev, '')
    out['round30_main_with_speculation'] = json.load(open(p))['ab']['arms']['old']['mean_tps'] if dev in R30 and os.path.exists(p) else None
    return out


def state(o):
    if o['valid']:
        s = 'VALID' + (' - ' + o['label_note'] if o['label_note'] else '') + (' - ' + o['tokens_note'] if o['tokens_note'] else '')
        if o['v4']['excluded_repetition']:
            s += '; one dipped run excluded with its repetition (%s %s), %d runs per arm' % (
                o['v4']['excluded_repetition']['arm'], o['v4']['excluded_repetition']['suffix'] or 'r1', o['n_kept']['main_d7'])
        return s
    return 'INVALID (' + ', '.join(o['invalid_because']) + ')' + (' - ' + o['label_note'] if o['label_note'] else '') + \
        (' - the ONE allowed re-run: `jy rerun %s`' % o['job'] if not o['is_rerun'] else ' - NOT MEASURED (invalid twice)')


def md_row(o):
    cells = ['%.3f' % o['means'][c] if o['valid'] else '-' for c in CELLS]
    return '| %s (%s) | %s |' % (o['label'], o['node'], ' | '.join(cells))


def read(dev):
    j, is_rerun = jobs_for(dev)
    if j is None:
        return None
    name = 'fleet-r33-%s%s.json' % (dev, '-rerun' if is_rerun else '')
    p = R + name
    if not os.path.exists(p):
        return {'dev': dev, 'label': LABEL[dev], 'node': j.get('machine'), 'job': j['id'], 'is_rerun': is_rerun, 'not_reduced': True,
                'status': j.get('status'), 'ended_at': j.get('ended_at')}
    ab = json.load(open(p))['ab']
    ls = ablog.lines('%s%s.log' % (L, j['id']))
    return report_for(dev, ab, ls, j['id'], is_rerun, j.get('machine'))


def main():
    want = [a for a in sys.argv[1:] if not a.startswith('--')] or DEVS
    outs = [read(d) for d in want]
    for d, o in zip(want, outs):
        if o is None:
            print('%-8s no job' % d)
        elif o.get('not_reduced'):
            print('%-8s %s %s, ended %s - reduce the log to a result file first' % (d, o['job'], o['status'], o['ended_at']))
        else:
            m = o['means']
            print('%-8s %s %s' % (d, o['job'], state(o)))
            print('         main %.3f / %.3f (no / with speculation), this change %.3f / %.3f | gain d7 %+.3f %% (se %s, %d/%d), d0 %+.3f %% (se %s, %d/%d) | spreads %s | round 30 main-with-speculation %s' % (
                m['main_d0'], m['main_d7'], m['change_d0'], m['change_d7'],
                o['gain_d7']['mean_pct'], o['gain_d7']['se_pct'], o['gain_d7']['pairs_in_favour'], o['gain_d7']['n'],
                o['gain_d0']['mean_pct'], o['gain_d0']['se_pct'], o['gain_d0']['pairs_in_favour'], o['gain_d0']['n'],
                o['v4']['spread_pct'], o['round30_main_with_speculation']))
            if not o['v3']['records_clean']:
                print('         records: %s' % o['v3']['settle'])
                print('         end of the timed phase: load %s; thermal record: %s' % (o['v3']['loads_at_end'], o['v3']['thermal_at_end']))
    rows = [md_row(o) for o in outs if o and not o.get('not_reduced')]
    if rows:
        print('\n| Device (node) | main, no speculation | main, with speculation | this change, no speculation | this change, with speculation |')
        print('|---|---:|---:|---:|---:|')
        for r in rows:
            print(r)


# ---------------------------------------------------------------- self-test
def render(obj):
    return json.dumps(obj, indent=1).split('\n')


def rejson(ls, fn):
    """A reading (the job log's lines) with its JSON block re-rendered after `fn(obj)`."""
    obj, i0, i1 = ablog.result_json(ls)
    fn(obj)
    return ls[:i0] + render(obj) + ls[i1 + 1:]


def fixture(dev='m5pro-a'):
    """A four-arm reading built from the recorded round-31 job of a device: its result file's `ab` block and its log. The depth-0
    arms are the depth-7 values times 0.45 with a per-run jitter under 2 %; the harness lines and the JSON block are rebuilt as the
    round-33 harness writes them (four warm-ups, then old-d7, new-change-d7, new-change-d0, old-d0 per repetition)."""
    src = {'m5pro-a': ('fleet-r31-m5pro-a.json', 'job_cm1jbc7zzh222rk')}[dev]
    ab0 = json.load(open(R + src[0]))['ab']
    ls = [s for s in ablog.lines(L + src[1] + '.log')]
    chg = dict(ab0['arms']['full'], runs={k.replace('new-full-', 'new-change-'): v for k, v in ab0['arms']['full']['runs'].items()})
    ab = {'arms': {'old': ab0['arms']['old'], 'change': chg}, 'arms_d0': {}, 'ab_rc': ab0['ab_rc'], 'done_line': ab0['done_line']}
    for name, a, j in (('old', ab0['arms']['old'], 0.0), ('change', chg, 0.5)):
        ab['arms_d0'][name] = dict(a, depth='d0', runs={k.replace('d7', 'd0'): r3(v * 0.45 * (1 + 0.01 * (i + j)))
                                                        for i, (k, v) in enumerate(a['runs'].items())})
    samples, ids_sha, reps, accepted, warm = {}, {}, {}, {}, {}
    for c in CELLS:
        runs = (ab['arms'] if c.endswith('d7') else ab['arms_d0'])['old' if c.startswith('main') else 'change']['runs']
        samples[M.ARM_KEYS[c]] = {PRE[c] + s: v for s, v in runs.items()}
        for s in runs:                      # the keys are the full tags (old-d7, new-change-d0-r2, ...)
            ids_sha[s], reps[s] = [REF_ID], 3
            if c.endswith('d7'):
                accepted[s] = [55, 55]
    for w in ('warmup-change', 'warmup-change-d0', 'warmup-old', 'warmup-old-d0'):
        samples[w.replace('-', '_')] = {w: 100.0}
        ids_sha[w], reps[w], warm[w] = [REF_ID], 3, 100.0
    obj = {'candidate': 'fleet-r33-%s' % dev, 'node': ab0['node'], 'samples': samples,
           'stats': {g: {'n': len(r), 'mean': r3(statistics.mean(r.values())), 'best': r3(max(r.values())), 'worst': r3(min(r.values())),
                         'spread_rel': r3(spread(list(r.values())))} for g, r in samples.items() if not g.startswith('warmup')},
           'ids_sha': ids_sha, 'ids_identical': True, 'reps_per_run': reps, 'accepted': accepted, 'warmup_tps': warm}
    i0, i1 = ls.index('{'), len(ls) - 1 - ls[::-1].index('}')
    after = [x for x in ls[i1 + 1:] if not x.startswith('KNOBPROOF')]     # the lines after the JSON block: done, ab rc=0
    clock = [22 * 3600 + 28 * 60]

    def line(fmt, *a):
        clock[0] += 12
        return '[%02d:%02d:%02d] %s' % (clock[0] // 3600, clock[0] % 3600 // 60, clock[0] % 60, fmt % a)

    out = []
    for s in ls[:i0]:
        if 'source tree (base - the OLD build (arm sync))' in s:
            out.append(line('this change: prepared tip %s, source tree %s, 215 entries on the pin', M.NEW_TIP, M.NEW_TREE))
            out.append(line('main: prepared tip %s, source tree %s, 201 entries on the pin', M.OLD_TIP, M.OLD_TREE))
        elif 'source tree (base + candidate - the NEW build (arm full))' in s:
            continue
        elif 'candidate binaries differ from the fixed stack' in s:
            out.append(line('%s', M.BIN_DIFFER))
        elif s.startswith('KNOBPROOF') or '] bench ' in s:
            continue
        else:
            out.append(s)
    k = next(i for i, s in enumerate(out) if '] node: ' in s)
    bench = [line('bench %s (%s depth %s) load: 1.0', w, b, d) for w, b, d in
             (('warmup-change', 'bin-new', '7'), ('warmup-change-d0', 'bin-new', '0'), ('warmup-old', 'bin-old', '7'), ('warmup-old-d0', 'bin-old', '0'))]
    for rep in range(1, 7):
        r = '' if rep == 1 else '-r%d' % rep
        for c in ('main_d7', 'change_d7', 'change_d0', 'main_d0'):
            bench.append(line('bench %s%s (%s depth %s) load: 1.0', PRE[c], r, BIN[c], DEPTH[c]))
    out = out[:k + 1] + bench + out[k + 1:]
    return ab, out + render(obj) + after


def selftest():
    ok = True

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-112s %s' % (name, 'OK' if cond else 'FAIL'))
        if not cond and detail is not None:
            print('    %s' % (detail,))

    real = sorted(os.listdir(R))
    digest = lambda: ''.join(hashlib.sha256(open(R + f, 'rb').read()).hexdigest() for f in sorted(os.listdir(R)))   # noqa: E731
    h0 = digest()
    ab, ls = fixture()
    chk('the fixture is a complete four-arm reading: 24 timed bench lines, 4 warm-ups, one JSON block', sum('] bench ' in s for s in ls) == 28
        and sum(s.strip() == '{' for s in ls) == 1 and ls[-1] == 'ab rc=0')
    o = report_for('m5pro-a', ab, ls, 'job_x1')
    chk('as built: VALID, four cells, 6 runs per arm, both gains positive, clean records, no label',
        o['valid'] and sorted(o['means']) == sorted(CELLS) and o['n_kept'] == {c: 6 for c in CELLS} and o['gain_d7']['pairs_in_favour'] == 6
        and o['gain_d0']['pairs_in_favour'] == 6 and o['v3']['records_clean'] and not o['label_note'] and not o['tokens_note'], (o['invalid_because'], o['v1']))
    chk('the depth-7 means are the recorded round-31 ones (main 97.125, this change 102.405) and depth 0 is about 45 % of them',
        o['means']['main_d7'] == 97.125 and o['means']['change_d7'] == 102.405 and 0.44 < o['means']['main_d0'] / 97.125 < 0.47 and 0.44 < o['means']['change_d0'] / 102.405 < 0.47, o['means'])
    chk('the depth-7 gain is the recorded +5.435 %', o['gain_d7']['mean_pct'] == 5.435, o['gain_d7'])
    chk('the markdown row carries the four cells in the table\'s column order',
        md_row(o) == '| M5 Pro A (None) | %.3f | 97.125 | %.3f | 102.405 |' % (o['means']['main_d0'], o['means']['change_d0']), md_row(o))
    copy = lambda a: json.loads(json.dumps(a))   # noqa: E731
    o2 = report_for('m5pro-a', ab, [s for s in ls if not ('main:' in s and s.endswith('entries on the pin'))], 'job_x1')
    chk("main's tree line missing: INVALID (V1); the tool names the ONE allowed re-run",
        (not o2['valid']) and "main's prepared tree is the recorded one" in o2['invalid_because'] and 'jy rerun job_x1' in state(o2), o2['invalid_because'])
    o3 = report_for('m5pro-a', ab, [s.replace('(bin-new depth 0)', '(bin-old depth 0)') for s in ls], 'job_x1')
    chk("a depth-0 run of this change served by main's binary: INVALID (V1)",
        (not o3['valid']) and 'every run was served by its binary at its depth' in o3['invalid_because'], o3['invalid_because'])
    o4 = report_for('m5pro-a', ab, rejson(ls, lambda x: x['ids_sha'].__setitem__('old-d0-r3', ['0000000000000000'])), 'job_x1')
    chk('two ids values within an arm: INVALID (V2)', (not o4['valid']) and 'V2 ids' in o4['invalid_because'], o4['invalid_because'])

    def d0_differs(x):
        for t in x['ids_sha']:
            if t.startswith('new-change-d0'):
                x['ids_sha'][t] = ['0000000000000000']
        x['ids_identical'] = False

    o6 = report_for('m5pro-a', ab, rejson(ls, d0_differs), 'job_x1')
    chk('the depth-0 tokens differ between the two binaries: still VALID, reported "tokens differ at depth 0"',
        o6['valid'] and o6['tokens_note'] == 'tokens differ at depth 0' and o6['v2']['depth7_reference_in_both_arms'] and 'tokens differ at depth 0' in state(o6),
        (o6['invalid_because'], o6['tokens_note']))

    def d7_no_ref(x):
        for t in x['ids_sha']:
            if t.startswith('old-d7'):
                x['ids_sha'][t] = ['1111111111111111']

    o7 = report_for('m5pro-a', ab, rejson(ls, d7_no_ref), 'job_x1')
    chk('a depth-7 arm without the reference ids: INVALID (V2)', (not o7['valid']) and 'V2 ids' in o7['invalid_because'], o7['invalid_because'])
    o5 = report_for('m5pro-a', copy(ab), rejson(ls, lambda x: x['reps_per_run'].__setitem__('old-d0-r2', 2)), 'job_x1')
    chk('a run with 2 repetitions instead of 3: INVALID (V1)', (not o5['valid']) and '3 repetitions per run' in o5['invalid_because'], o5['invalid_because'])
    ab5 = copy(ab)
    ab5['arms_d0']['change']['runs'].pop('new-change-d0-r6')
    o5b = report_for('m5pro-a', ab5, ls, 'job_x1')
    chk('five runs in one arm: INVALID (V1)', (not o5b['valid']) and '24 timed records, 6 per arm' in o5b['invalid_because'], o5b['invalid_because'])
    for name, cond, why in (('a FATAL line', [s + ' FATAL: x' if '] node: ' in s else s for s in ls], 'no FATAL line'),
                            ('done (failed arms: 1)', [s.replace('done (failed arms: 0)', 'done (failed arms: 1)') for s in ls], 'done (failed arms: 0)')):
        abx = copy(ab)
        abx['done_line'] = 'done (failed arms: 1)' if 'failed arms' in name else abx['done_line']
        ox = report_for('m5pro-a', abx, cond, 'job_x1')
        chk('%s: INVALID (V1)' % name, (not ox['valid']) and why in ox['invalid_because'], ox['invalid_because'])
    abx = copy(ab)
    abx['ab_rc'] = 'ab rc=1'
    chk('ab rc=1: INVALID (V1)', (not report_for('m5pro-a', abx, ls, 'job_x1')['valid']))
    # a dipped run: one run of this change's depth-0 arm 30 % below its value
    k = 'new-change-d0-r4'
    low = r3(ab['arms_d0']['change']['runs'][k] * 0.70)
    ab8 = copy(ab)
    ab8['arms_d0']['change']['runs'][k] = low
    ls8 = rejson(ls, lambda x: x['samples']['new_change_d0'].__setitem__(k, low))
    o8 = report_for('m5pro-a', ab8, ls8, 'job_x1')
    chk('one dipped run on clean records: tolerated - excluded with its repetition (all four arms), VALID, 5 runs per arm, spread after exclusion <= 12 %',
        o8['valid'] and o8['v4']['excluded_repetition'] == {'arm': 'change_d0', 'suffix': '-r4'} and o8['n_kept'] == {c: 5 for c in CELLS}
        and max(o8['v4']['spread_after_exclusion_pct'].values()) <= 12.0 and 'one dipped run excluded' in state(o8), (o8['invalid_because'], o8['v4']))
    chk('the excluded repetition is gone from every cell: the kept suffixes are the same five in the four arms',
        all(sorted(o8['kept'][c]) == SUFFIXES[:3] + SUFFIXES[4:] for c in CELLS) and o8['gain_d0']['n'] == 5, {c: sorted(o8['kept'][c]) for c in CELLS})
    k2 = 'old-d7-r5'
    low2 = r3(ab['arms']['old']['runs'][k2] * 0.70)
    ab9 = copy(ab8)
    ab9['arms']['old']['runs'][k2] = low2
    ls9 = rejson(ls8, lambda x: x['samples']['old_d7'].__setitem__(k2, low2))
    o9 = report_for('m5pro-a', ab9, ls9, 'job_x1')
    chk('a second dipped run: INVALID (V4)', (not o9['valid']) and 'V4 spread' in o9['invalid_because'], o9['invalid_because'])
    busy = lambda l: [s.replace('settle: 1512s after the build (>= 1500s, 1-min load 1.12 < 1.5)', 'settle: stopped waiting after 2400s (1-min load 1.87, limit 1.5)') for s in l]   # noqa: E731
    o10 = report_for('m5pro-a', ab8, busy(ls8), 'job_x1')
    chk('the same dipped run on a node whose settle gave up: NOT tolerated - INVALID (V4), labelled "lower bound (node busy)", records not clean',
        (not o10['valid']) and 'V4 spread' in o10['invalid_because'] and o10['label_note'] == 'lower bound (node busy)'
        and 'lower bound (node busy)' in state(o10) and not o10['v3']['records_clean'], (o10['invalid_because'], o10['v3']))
    o11 = report_for('m5pro-a', ab, busy(ls), 'job_x1')
    chk('settle gave up, no dipped run: VALID, labelled "lower bound (node busy)"', o11['valid'] and o11['label_note'] == 'lower bound (node busy)'
        and not o11['v3']['records_clean'] and 'lower bound (node busy)' in state(o11), (o11['invalid_because'], o11['v3']))
    o11b = report_for('m5pro-a', ab, [s.replace('thermal record: No thermal warning level', 'thermal record: thermal pressure;No thermal warning level') for s in ls], 'job_x1')
    chk('a thermal clause that is not "No ..." (the settle reached its limit): VALID, records not clean, no label (the record is printed with the row)',
        o11b['valid'] and not o11b['v3']['records_clean'] and o11b['label_note'] is None, (o11b['v3']['records_clean'], o11b['label_note']))
    chk('an invalid re-run is NOT MEASURED (never a second re-run); a valid re-run is VALID',
        'NOT MEASURED (invalid twice)' in state(report_for('m5pro-a', ab9, ls9, 'job_x2', True)) and report_for('m5pro-a', ab8, ls8, 'job_x2', True)['valid'])
    chk('the real result files are untouched (the reading writes nothing)', digest() == h0)
    print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv[1:]:
        sys.exit(selftest())
    main()
