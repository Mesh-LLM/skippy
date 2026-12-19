#!/usr/bin/python3
"""m1uns_report.py - read the round-zero job of the M1 Ultra no-speculation climb (fleet record: Round 36, climb M1U-NS).

usage: m1uns_report.py 0 [--write]       the job 'skippy-inkling2-m1uns-r0-m1ultra-<bundle>' (its re-run when one exists)
       m1uns_report.py --selftest        built cases only (and a format check of the local gate log); the real record is not read
       m1uns_report.py --gate            the LOCAL gate log (r36-local/gate/correctness.log), one repetition: a format check of this
                                        reader only - the local tokens/s never count
The rule is Part A "Round 36" of record/FLEET.md, applied as written. The tool prints; it writes only with --write, and then the
result file ONCE (it refuses to overwrite it): record/results/m1uns-r0-m1ultra-<bundle>.json.
The round-zero job is a NULL A/B: one binary (the log's `new server` IS its `old server`), no patch, twelve interleaved repetitions
    old-d7 | new-null-d7 | new-null-d0 | old-d0
after the settle, the warm-up and a sustained phase (INKLING2_WARMUP_MIN); a `state` line precedes and follows every run.
Every per-pair "gain" is measurement, never code. Nothing is kept or reverted by this job.
The rule that adopts or refuses the procedure (written before the job): (a) VALID and the depth-0 null mean within +-1.0 % with a
standard error <= 2.0 % -> this procedure is the baseline command of every M1U-NS round from c1 on; (b) anything else -> not a
measurement procedure for this node (the dipped runs' state lines are read for the cause; never relax the check).
"""
import hashlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog    # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R, L = ROOT + '/record/results/', ROOT + '/job-logs/'
GATE_LOG = ROOT + '/r36-local/gate/correctness.log'
REF_ID = '280359ac9279c7e0'
LIMIT = 0.12
NAME = 'skippy-inkling2-m1uns-r%d-m1ultra-'
ARMS = ['old-d7', 'new-null-d7', 'new-null-d0', 'old-d0']
BIN_DIFFER = 'candidate binaries differ from the fixed stack'
TS = r'\[(?:\d\d:\d\d:\d\d)\] '     # the log's time prefix, not captured
BENCH = re.compile(r'\[(\d\d:\d\d:\d\d)\] bench (\S+) \((\S+) depth (\d+)(?: env ([^)]*))?\) load: ([0-9. ]+)$')
STATE_B = re.compile(TS + r'state before (\S+): (.*)$')
STATE_A = re.compile(TS + r'state after (\S+): (\d+) s; (.*)$')
RAW = re.compile(r'RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')
SETTLE_OK = re.compile(r'\] settle: (\d+)s after the build \(>= (\d+)s, 1-min load ([0-9.]+) < ([0-9.]+)\); thermal record: (.*)$')
SETTLE_GAVE_UP = re.compile(r'\] settle: stopped waiting after (\d+)s \(1-min load ([0-9.]+), limit ([0-9.]+)\); thermal record: (.*)$')
END_LINE = re.compile(r'\] end of the timed phase: load: ([0-9.]+) ([0-9.]+) ([0-9.]+); thermal record: (.*)$')
NODE = re.compile(TS + r'node: (\S+) (.+?) (\d+) GB\s+load: ([0-9. ]+)$')
SUSTAIN = re.compile(TS + r'sustained warm-up: (\d+) s over (\d+) rounds')
DONE = re.compile(r'\] done \(failed arms: (\d+)\)\s*$')
SFX_R = re.compile(r'-r\d+$')


def r3(x):
    return round(float(x), 3)


def spread(vals):
    return (max(vals) - min(vals)) / statistics.mean(vals)


def thermal_clean(text):
    """The reading fixed before any submit: every clause of the record starts with 'No '."""
    clauses = [c.strip() for c in (text or '').split(';') if c.strip()]
    return bool(clauses) and all(c.startswith('No ') for c in clauses)


def same_binary(x):
    """The log's `new server` line names the `old server` path; both lines were read (never None == None)."""
    return bool(x.get('old_server')) and x.get('old_server') == x.get('new_server')


def split_state(text):
    """'load a b c | therm X | top p1 n1; p2 n2; p3 n3; ' -> (loads, therm, [(name, pct)])."""
    loads, therm, top = None, '', []
    for part in (text or '').split(' | '):
        if part.startswith('load '):
            loads = part[5:].strip()
        elif part.startswith('therm '):
            therm = part[6:].strip()
        elif part.startswith('top '):
            for item in part[4:].split(';'):
                item = item.strip()
                if item:
                    pct, _, name = item.partition(' ')
                    top.append((name, pct))
    return loads, therm, top


def arm_of(tag):
    return SFX_R.sub('', tag)


def parse(ls, reps):
    """Everything this reader takes from the job log's lines (prefixes already stripped)."""
    p = {'reps': reps, 'bench': {}, 'order': [], 'state_b': {}, 'state_a': {}, 'raw': {}, 'fatal': [], 'rc': None,
         'old_server': None, 'new_server': None, 'differ': False, 'settle': None, 'gave_up': None, 'end': None, 'node': None,
         'sustain': None, 'done': None, 'n_lines': len(ls)}
    for s in ls:
        m = BENCH.search(s)
        if m:
            p['bench'].setdefault(m.group(2), {'start': m.group(1), 'bin': m.group(3), 'depth': m.group(4), 'env': m.group(5),
                                               'load': m.group(6).strip()})
            p['order'].append(m.group(2))
        m = STATE_B.search(s)
        if m and m.group(1) not in p['state_b']:
            p['state_b'][m.group(1)] = {'start': m.group(1), 'text': m.group(2)}
        m = STATE_A.search(s)
        if m and m.group(1) not in p['state_a']:
            p['state_a'][m.group(1)] = {'wall_s': int(m.group(2)), 'text': m.group(3)}
        m = RAW.search(s)
        if m:
            try:
                p['raw'][m.group(1)] = json.loads(m.group(2))
            except ValueError:
                p['raw'][m.group(1)] = {'bad_json': True}
        if 'FATAL' in s:
            p['fatal'].append(s[:200])
        if s.endswith(BIN_DIFFER):
            p['differ'] = True
        m = re.search(r'ab rc=(\d+)\s*$', s)
        if m and s.strip() == m.group(0):
            p['rc'] = int(m.group(1))
        m = re.search(r'\] old server: (.+?)\s*$', s)        # a path may contain spaces (the lab node: 'Application Support')
        if m:
            p['old_server'] = m.group(1)
        m = re.search(r'\] new server: (.+?)(?: \(env: (.*)\))?\s*$', s)
        if m:
            p['new_server'], p['new_env'] = m.group(1), m.group(2)
        m = SETTLE_OK.search(s)
        if m:
            p['settle'] = {'line': s, 'after_s': int(m.group(1)), 'min_s': int(m.group(2)), 'load': float(m.group(3)),
                           'limit': float(m.group(4)), 'thermal': m.group(5)}
        m = SETTLE_GAVE_UP.search(s)
        if m:
            p['gave_up'] = {'line': s, 'after_s': int(m.group(1)), 'load': float(m.group(2)), 'limit': float(m.group(3)),
                            'thermal': m.group(4)}
        m = END_LINE.search(s)
        if m:
            p['end'] = {'load_1min': float(m.group(1)), 'loads': m.groups()[:3], 'thermal': m.group(4)}
        m = NODE.search(s)
        if m:
            p['node'] = {'model': m.group(1), 'brand': m.group(2), 'mem_gb': int(m.group(3)), 'load': m.group(4).strip()}
        m = SUSTAIN.search(s)
        if m:
            p['sustain'] = {'seconds': int(m.group(1)), 'rounds': int(m.group(2)), 'line': s}
        m = DONE.search(s)
        if m:
            p['done'] = int(m.group(1))
    return p


def suffixes(reps):
    return [''] + ['-r%d' % i for i in range(2, reps + 1)]


def report_for(p, jid=None, is_rerun=False, node_name=None):
    """The reading of one job log (the result file's content, without its header)."""
    reps = p['reps']
    sfx = suffixes(reps)
    tags = [a + s for s in sfx for a in ARMS]
    out = {'reps': reps, 'job': jid, 'is_rerun': is_rerun, 'node_name': node_name, 'old_server': p['old_server'],
           'new_server': p['new_server'], 'sustained_warmup': p['sustain'], 'runs': {}, 'warmup_runs': {}, 'node': p['node']}
    for t in p['order']:
        b, raw, sb, sa = p['bench'].get(t) or {}, p['raw'].get(t) or {}, p['state_b'].get(t), p['state_a'].get(t)
        rec = {'start': b.get('start'), 'bin': b.get('bin'), 'depth': b.get('depth'), 'env': b.get('env'), 'load_at_start': b.get('load'),
               'reps': raw.get('reps'), 'median_tps': raw.get('median_tps'), 'min_tps': raw.get('min_tps'), 'max_tps': raw.get('max_tps'),
               'ttft_s': raw.get('median_ttft'), 'ids_sha': raw.get('ids_sha'), 'bad_json': bool(raw.get('bad_json')),
               'has_raw': t in p['raw'], 'has_bench': t in p['bench'], 'wall_s': sa['wall_s'] if sa else None,
               'state_before': sb['text'] if sb else None, 'state_after': sa['text'] if sa else None}
        (out['runs'] if t in tags else out['warmup_runs'])[t] = rec
    runs = out['runs']
    vals = {a: {s: runs[a + s]['median_tps'] for s in sfx if a + s in runs and runs[a + s]['median_tps'] is not None} for a in ARMS}
    timed = [t for t in p['order'] if t in tags]
    # ---- V1
    v1 = [('ab rc=0', p['rc'] == 0),
          ('done (failed arms: 0)', p['done'] == 0),
          ('no FATAL line', not p['fatal']),
          ('no "candidate binaries differ" line', not p['differ']),
          ('the new server IS the old server (one binary)', same_binary(p)),
          ('%d timed records, %d per arm' % (4 * reps, reps), sorted(runs) == sorted(tags) and all(runs[t]['has_raw'] for t in tags)),
          ('3 repetitions per run', all(runs[t]['reps'] == 3 for t in tags if t in runs)),
          ('every run was served by its binary at its depth, in the registered order',
           timed == tags and all(runs[t]['bin'] == 'bin-old' and runs[t]['depth'] == a[-1] for t in tags for a in [arm_of(t)] if t in runs)),
          ('the reference ids in every timed run', all(runs[t]['ids_sha'] == [REF_ID] for t in tags if t in runs)),
          ('a state line before and after every timed run',
           all(runs[t]['state_before'] is not None and runs[t]['state_after'] is not None for t in tags if t in runs))]
    out['v1'] = v1
    v1_ok = all(ok for _, ok in v1)
    # ---- V3 (load)
    settle, gave, end = p['settle'], p['gave_up'], p['end']
    limit = (settle or {}).get('limit', (gave or {}).get('limit'))
    load_end = (end or {}).get('load_1min')
    clean = bool(settle) and not gave and load_end is not None and limit is not None and load_end < limit \
        and thermal_clean((settle or {}).get('thermal', '')) and thermal_clean((end or {}).get('thermal', ''))
    out['v3'] = {'settle': (settle or gave or {}).get('line'), 'settled_after_s': (settle or {}).get('after_s'),
                 'gave_up': bool(gave), 'load_limit': limit, 'load_at_end': load_end, 'records_clean': clean,
                 'label_note': 'lower bound (node busy)' if gave else None}
    # ---- V4: spreads, with ONE tolerated dipped run (excluded with its whole repetition, on clean records only)
    dipped, below = {}, {}
    for a in ARMS:
        v = vals[a]
        d = []
        if len(v) == reps:
            med = statistics.median(v.values())
            for s, x in v.items():
                others = [y for t, y in v.items() if t != s]
                if x < 0.75 * med and len(others) == reps - 1 and spread(others) <= LIMIT:
                    d.append(s)
        dipped[a] = d
    # a single run per arm (the local gate, one repetition) has no spread: it counts as 0 for the format check
    spreads = {a: (r3(spread(list(vals[a].values()))) if len(vals[a]) >= 2 else (0.0 if reps == 1 and len(vals[a]) == 1 else None))
               for a in ARMS}
    excl, after = None, None
    if all(v is not None and v <= LIMIT for v in spreads.values()):
        v4_ok = True
    elif sum(len(v) for v in dipped.values()) == 1 and clean:
        a = next(x for x in dipped if dipped[x])
        excl = (a, dipped[a][0])
        keep = {a2: {s: x for s, x in vals[a2].items() if s != excl[1]} for a2 in ARMS}
        after = {a2: r3(spread(list(keep[a2].values()))) for a2 in ARMS}
        v4_ok = all(v is not None and v <= LIMIT for v in after.values())
    else:
        v4_ok = False
    out['v4'] = {'spread_pct': {a: (None if v is None else r3(100.0 * v)) for a, v in spreads.items()}, 'dipped_runs': dipped,
                 'spread_after_exclusion_pct': None if after is None else {a: r3(100.0 * v) for a, v in after.items()},
                 'excluded_repetition': None if excl is None else {'arm': excl[0], 'suffix': excl[1]}, 'ok': v4_ok}
    out['valid'] = v1_ok and v4_ok
    out['invalid_because'] = [k for k, ok in v1 if not ok] + ([] if v4_ok else ['V4 spread'])
    for a in ARMS:
        if vals[a]:
            ma = statistics.mean(vals[a].values())
            below[a] = [{'suffix': s, 'median_tps': r3(x), 'pct_below_mean': r3(100.0 * (1.0 - x / ma))}
                        for s, x in vals[a].items() if x < 0.88 * ma]
        else:
            below[a] = []
    # ---- the arms and the null pairs (the kept runs)
    skip = {excl[1]} if excl else set()
    kept = {a: {s: x for s, x in vals[a].items() if s not in skip} for a in ARMS}
    means = {a: (r3(statistics.mean(kept[a].values())) if kept[a] else None) for a in ARMS}
    out.update({'means': means, 'kept': kept, 'n_kept': {a: len(kept[a]) for a in ARMS}, 'values': vals, 'below_mean_gt12': below})
    for dep, new, old in (('0', 'new-null-d0', 'old-d0'), ('7', 'new-null-d7', 'old-d7')):
        gains = [100.0 * (kept[new][s] / kept[old][s] - 1.0) for s in sfx if s in kept[new] and s in kept[old]]
        out['null_d' + dep] = {'n': len(gains), 'mean_pct': r3(statistics.mean(gains)) if gains else None,
                               'se_pct': r3(statistics.stdev(gains) / len(gains) ** 0.5) if len(gains) > 1 else None,
                               'min_pct': r3(min(gains)) if gains else None, 'max_pct': r3(max(gains)) if gains else None,
                               'pairs_positive': sum(1 for x in gains if x > 0), 'pair_gains_pct': [r3(x) for x in gains]}
    # ---- the rule that adopts or refuses the procedure (never applied to the local gate log)
    if reps < 2:
        out['rule'] = None
    else:
        g = out['null_d0']
        m, se = g['mean_pct'], g['se_pct']
        within = m is not None and abs(m) <= 1.0
        small = se is not None and se <= 2.0
        out['rule'] = {'null_mean_pct': m, 'null_se_pct': se, 'within_1pct': within, 'se_le_2pct': small,
                       'outcome': 'a' if (out['valid'] and within and small) else 'b'}
    return out


FAILED_JOB = ('ab rc=0', 'done (failed arms: 0)', 'no FATAL line')


def failed_job(o):
    """A job that failed V1/V2 as registered (a failed arm, a FATAL, a missing record): the ONE case that gets a `jy rerun`.
    Never a spread (that is rule (b)) and never a harness mismatch (two binaries, ids, order, state lines)."""
    bad = [n for n, k in o['v1'] if not k]
    return any(n in FAILED_JOB or n.endswith(' per arm') for n in bad)


def state(o):
    if o['rule'] is None:
        return 'FORMAT CHECK ONLY (the local gate log, %d repetition: local tokens/s never count)' % o['reps']
    if not o['valid']:
        s = 'INVALID (%s)' % ', '.join(o['invalid_because'])
        if o['v3']['label_note']:
            s += ' - ' + o['v3']['label_note']
        if o['job'] and failed_job(o):
            s += (' - a failed job gets ONE re-run: `jy rerun %s`' % o['job']) if not o['is_rerun'] else ' - NOT MEASURED (failed twice): tell the operator, STOP'
        elif all(k for _, k in o['v1']):
            s += (' - the job itself did not fail: RULE (b) - NOT a measurement procedure for this node under the rule as written; the state lines '
                  'of the low runs are read for the cause (a cause a procedure can avoid -> a NEW round zero registered first; none -> the M1 Ultra '
                  'is reported NOT MEASURABLE)')
        elif o['job']:
            s += ' - a harness mismatch, not a failed job: no re-run - tell the operator'
        return s
    s = 'VALID'
    if o['v4']['excluded_repetition']:
        s += '; one dipped run excluded with its repetition (%s %s), %d runs per arm' % (
            o['v4']['excluded_repetition']['arm'], o['v4']['excluded_repetition']['suffix'] or 'r1', o['n_kept']['old-d0'])
    if o['v3']['label_note']:
        s += ' - ' + o['v3']['label_note']
    g = o['rule']
    if g['outcome'] == 'a':
        s += '; RULE (a): the procedure IS ADOPTED as the baseline command of every M1U-NS round from c1 on (depth-0 null mean %s %%, se %s %%)' % (
            g['null_mean_pct'], g['null_se_pct'])
    else:
        why = [] if g['within_1pct'] else ['the depth-0 null mean %s %% is outside +-1.0 %%' % g['null_mean_pct']]
        if not g['se_le_2pct']:
            why.append('the standard error %s %% is above 2.0 %%' % g['null_se_pct'])
        s += '; RULE (b): NOT a measurement procedure for this node under the rule as written (%s) - read the dipped runs\' state lines; never relax the check' % (
            '; '.join(why))
    return s


def render(o):
    f = lambda x: '-' if x is None else '%.3f' % x      # noqa: E731
    print('M1U-NS round zero - job %s%s - node %s - a NULL A/B: the new server IS the old server (%s)' % (
        o['job'], ' (the re-run)' if o['is_rerun'] else '', o['node_name'], 'yes' if same_binary(o) else 'NO'))
    print('sustained warm-up: %s' % ((o['sustained_warmup'] or {}).get('line') or 'none'))
    print('STATE: ' + state(o))
    print('%-16s %-9s %6s %9s %-19s %-15s %s' % ('run', 'start', 'wall s', 'tok/s', 'min / max', 'load 1-min', 'top CPU before -> after'))
    for t, r in o['runs'].items():
        lb, tb, topb = split_state(r['state_before'])
        la, ta, topa = split_state(r['state_after'])
        print('%-16s %-9s %6s %9s %-19s %-15s %s | %s' % (
            t, r['start'] or '-', r['wall_s'] if r['wall_s'] is not None else '-', f(r['median_tps']),
            '%s / %s' % (f(r['min_tps']), f(r['max_tps'])),
            '%s > %s' % ((lb or '-').split(' ')[0], (la or '-').split(' ')[0]),
            '; '.join('%s %s' % (n, p) for n, p in topb[:3]) or '-', '; '.join('%s %s' % (n, p) for n, p in topa[:3]) or '-'))
    print('warm-up runs (never arms): %s' % ', '.join('%s %s' % (t, '-' if (r['median_tps'] is None) else '%.1f' % r['median_tps'])
                                                    for t, r in o['warmup_runs'].items()))
    for a in ARMS:
        v = [x for x in o['values'][a].values() if x is not None]
        print('arm %-12s n %2d | mean %s | runs %s | spread %s %% | more than 12 %% below the arm mean: %s' % (
            a, len(v), o['means'][a], ' / '.join('%.3f' % x for x in v), o['v4']['spread_pct'][a],
            ', '.join('%s %s' % (d['suffix'] or 'r1', d['median_tps']) for d in o['below_mean_gt12'][a]) or 'none'))
    for dep in ('0', '7'):
        g = o['null_d' + dep]
        print('depth %s null pairs (new / old - 1): mean %s %% (se %s %%), smallest %s %%, largest %s %%, %d of %d above zero | %s' % (
            dep, g['mean_pct'], g['se_pct'], g['min_pct'], g['max_pct'], g['pairs_positive'], g['n'],
            'reported only' if dep == '7' else 'the rule reads this'))
    for a in ARMS:
        for s in o['v4']['dipped_runs'][a]:
            r = o['runs'][a + s]
            print('DIPPED (V4) %s%s: %s tok/s, %s s | before: %s | after: %s' % (
                a, s or ' (r1)', f(r['median_tps']), r['wall_s'], r['state_before'], r['state_after']))
    for a in ARMS:
        for d in o['below_mean_gt12'][a]:
            if d['suffix'] not in o['v4']['dipped_runs'][a]:
                r = o['runs'][a + d['suffix']]
                print('LOW (not a V4 dip) %s%s: %s tok/s (%s %% below the arm mean), %s s | before: %s | after: %s' % (
                    a, d['suffix'] or ' (r1)', d['median_tps'], d['pct_below_mean'], r['wall_s'], r['state_before'], r['state_after']))
    print('spreads %s %% | V4 dips %s | excluded %s | spread after exclusion %s %%' % (
        o['v4']['spread_pct'], {a: v for a, v in o['v4']['dipped_runs'].items() if v}, o['v4']['excluded_repetition'],
        o['v4']['spread_after_exclusion_pct']))
    print('settle: %s' % (o['v3']['settle'] or 'none'))
    print('V1: ' + '; '.join('%s=%s' % (k, 'ok' if ok else 'FAIL') for k, ok in o['v1']))
    print('V3: clean records = %s (load limit %s, load at end %s)' % (o['v3']['records_clean'], o['v3']['load_limit'], o['v3']['load_at_end']))


def find_job(n):
    p = ROOT + '/fleet-jobs-all.json'
    js = json.load(open(p)) if os.path.exists(p) else []
    js = [j for j in js if j['name'].startswith(NAME % n)]
    reruns = [j for j in js if j.get('rerun_of')]
    j, is_rerun = (reruns[-1], True) if reruns else ((js[0], False) if js else (None, False))
    return (js[0] if js else None), j, is_rerun


def read(n):
    first, j, is_rerun = find_job(n)
    if j is None:
        return first, None, None, None
    lp = '%s%s.log' % (L, j['id'])
    if not os.path.exists(lp):
        return first, j, None, lp
    o = report_for(parse(ablog.lines(lp), 12), jid=j['id'], is_rerun=is_rerun, node_name=j.get('machine') or j.get('node'))
    return first, j, o, lp


def write_result(first, j, o, lp):
    name = first['name'].replace('skippy-inkling2-', '') + '.json'
    path = R + name
    assert not os.path.exists(path), 'the result file exists - this tool never overwrites it: %s' % name
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    raw = open(lp, 'rb').read()
    res = {'kind': 'm1u-null', 'climb': 'M1U-NS', 'round': 'r0', 'job': j['id'], 'job_name': j['name'],
           'rerun_of': j.get('rerun_of'), 'result_file': name, 'source_log': 'job-logs/%s.log' % j['id'],
           'machine': j.get('machine'), 'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'),
           'created_at': now, 'log_bytes': len(raw), 'log_sha256': hashlib.sha256(raw).hexdigest(),
           'rebuilt': 'from the job log copied from the lab control plane; written %s' % now,
           'node': ({'model': o['node']['model'], 'brand': o['node']['brand'], 'mem_gb': o['node']['mem_gb']} if o.get('node') else None),
           'candidate': 'null A/B (one binary, no patch)', 'null_ab': True, 'reps': o['reps'], 'state': state(o)}
    for k in ('valid', 'invalid_because', 'v1', 'v3', 'v4', 'means', 'n_kept', 'kept', 'values', 'below_mean_gt12', 'null_d0', 'null_d7',
              'rule', 'runs', 'warmup_runs', 'sustained_warmup', 'old_server', 'new_server'):
        res[k] = o[k]
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write('\n')
    back = json.load(open(path))
    assert back['job'] == j['id'] and back['log_sha256'] == res['log_sha256'] and back['valid'] == o['valid']
    return path


# ---------------------------------------------------------------- self-test (built cases only)
def fixture(null=0.0, null7=0.0, noise=(), noise_old=(), dips=(), busy=False, failed=0, rc=0, ids=None, reps=12, two_bin=False,
            order=False, fatal=False, differ=False, missing=0, ramp=0.0, state_lines=True, no_end=False, therm='', space=False):
    """A built job log in the harness's format."""
    sfx = suffixes(reps)
    offs = [1.0 + ramp * (i - (reps - 1) / 2.0) for i in range(reps)]
    fac = (lambda pat: (lambda i: (pat or [1.0] * reps)[i]))
    vals = {'old-d7': [111.0 * o * fac(noise_old)(i) for i, o in enumerate(offs)],
            'old-d0': [22.0 * o * fac(noise_old)(i) for i, o in enumerate(offs)],
            'new-null-d7': [111.0 * (1 + null7 / 100.0) * o * fac(noise)(i) for i, o in enumerate(offs)],
            'new-null-d0': [22.0 * (1 + null / 100.0) * o * fac(noise)(i) for i, o in enumerate(offs)]}
    for a, s in dips:
        vals[a][sfx.index(s)] *= 0.70
    th = (therm or 'No thermal warning level has been recorded;No performance warning level has been recorded;No CPU power status has been recorded;')
    old = '/x/artifacts/app support/bin-old/llama-server' if space else '/x/artifacts/bin-old/llama-server'
    ls = ['[01:00:00] old server: ' + old,
          '[01:00:00] new server: ' + ('/x/artifacts/bin-new/llama-server' if two_bin else old) + ' (env: null:INKLING2_NULL=1)']
    ls.append('[01:00:00] settle: stopped waiting after 2400s (1-min load 1.97, limit 1.5); thermal record: ' + th if busy
              else '[01:00:00] settle: 1650s after the build (>= 1500s, 1-min load 1.10 < 1.5); thermal record: ' + th)
    ls.append('[01:00:00] node: Mac13,2 Apple M1 Ultra 128 GB  load: 1.10 1.20 1.30')
    ls.append('[01:00:00] bench warmup-null (bin-old depth 7 env INKLING2_NULL=1) load: 1.10 1.20 1.30')
    ls.append('[01:00:00] state before warmup-null: load 1.10 1.20 1.30 | therm  | top 3.0 llama-server; 1.0 WindowServer; 0.5 x; ')
    ls.append('[01:00:01] state after warmup-null: 22 s; load 1.20 1.20 1.30 | therm  | top 310.0 llama-server; 20.0 WindowServer; 5.0 x; ')
    ls.append('[01:00:01] sustained warm-up: 601 s over 6 rounds (>= 10 min)')
    groups, raws = [], []
    for i, s in enumerate(sfx):
        if i == reps - missing:
            break
        for a in ARMS:
            t = a + s
            b = 'bin-new' if (two_bin and a.startswith('new')) else 'bin-old'
            env = ' env INKLING2_NULL=1' if a.startswith('new') else ''
            st = '[01:%02d:00] ' % (2 + i)
            g = [st + 'bench %s (%s depth %s%s) load: 1.10 1.20 1.30' % (t, b, a[-1], env)]
            if state_lines:
                g.append(st + 'state before %s: load 1.10 1.20 1.30 | therm  | top 310.0 llama-server; 20.0 WindowServer; 5.0 x; ' % t)
                g.append(st + 'state after %s: 52 s; load 1.30 1.25 1.30 | therm  | top 305.0 llama-server; 21.0 WindowServer; 5.0 x; ' % t)
            groups.append(g)
            v = vals[a][i]
            raws.append('RAWRESULT result-%s INKLING2_RESULT %s' % (t, json.dumps({
                'tag': t, 'depth': a[-1], 'reps': 3, 'median_tps': v, 'min_tps': v * 0.99, 'max_tps': v * 1.01, 'median_ttft': 4.1,
                'draft_n': 55 if a.endswith('d7') else None, 'draft_n_accepted': 55 if a.endswith('d7') else None,
                'ids_sha': [(ids or {}).get(t, REF_ID)], 'tokens': [1, 2, 3], 'evidence': []})))
    if order and len(groups) >= 2:
        groups[0], groups[1] = groups[1], groups[0]
    for g in groups:
        ls += g
    ls += sorted(raws)
    if not no_end:
        ls.append('[01:59:00] end of the timed phase: load: %s; thermal record: %s' % ('1.90 1.80 1.70' if busy else '0.99 1.10 1.20', th))
    if fatal:
        ls.append('[01:59:00] FATAL: arm new-null-d0 failed')
    if differ:
        ls.append('[01:59:00] ' + BIN_DIFFER)
    ls.append('[01:59:00] done (failed arms: %d)' % failed)
    ls.append('ab rc=%d' % rc)
    return ls


def selftest():
    n = 0

    def rd(**k):
        return report_for(parse(fixture(**k), 12), jid='job_x', node_name='macstudio-2l0352')

    def ok(cond, what):
        nonlocal n
        assert cond, what
        n += 1
    o = rd()
    ok(o['valid'] and o['rule']['outcome'] == 'a' and o['rule']['null_mean_pct'] == 0.0, 'a clean null A/B is VALID and rule (a)')
    ok(o['n_kept'] == {a: 12 for a in ARMS} and o['null_d0']['n'] == 12 and o['means']['old-d0'] == 22.0, 'twelve runs per arm, twelve pairs')
    ok('ADOPTED' in state(o) and o['v1'][5][0] == '48 timed records, 12 per arm', 'the state text and the record count')
    ok(state(o).startswith('VALID; RULE (a): the procedure IS ADOPTED'), 'the state text of a clean null A/B')
    ok(len(o['warmup_runs']) == 1 and 'warmup-null' in o['warmup_runs'], 'the warm-up run is kept out of the arms')
    o = rd(null=1.5)
    ok(o['valid'] and o['rule']['outcome'] == 'b' and not o['rule']['within_1pct'], 'a valid null with a +1.5 % mean is rule (b)')
    ok('outside +-1.0' in state(o), 'the rule (b) text names the mean')
    o = rd(null=-0.8, null7=3.0)
    ok(o['valid'] and o['rule']['outcome'] == 'a' and o['null_d7']['mean_pct'] == 3.0, 'the depth-7 null is reported only')
    o = rd(noise=[0.96, 1.04] * 6, noise_old=[1.04, 0.96] * 6)
    ok(o['valid'] and not o['rule']['se_le_2pct'] and o['rule']['outcome'] == 'b' and 'standard error' in state(o),
       'a valid null with a standard error above 2 % is rule (b)')
    o = rd(noise=[0.98, 1.02] * 6)
    ok(o['valid'] and o['rule']['se_le_2pct'] and o['rule']['outcome'] == 'a', 'a null with a standard error of 0.6 % is rule (a)')
    o = rd(dips=[('old-d0', '-r5')])
    ok(o['valid'] and o['rule']['outcome'] == 'a' and o['n_kept'] == {a: 11 for a in ARMS}, 'one dipped run on clean records is excluded with its repetition')
    ok(o['v4']['excluded_repetition'] == {'arm': 'old-d0', 'suffix': '-r5'} and o['null_d0']['n'] == 11, 'the excluded repetition is named, eleven pairs remain')
    ok('one dipped run excluded with its repetition (old-d0 -r5), 11 runs per arm' in state(o) and 'RULE (a)' in state(o), 'the state text names the exclusion')
    ok(len(o['below_mean_gt12']['old-d0']) == 1 and o['below_mean_gt12']['old-d0'][0]['suffix'] == '-r5'
       and o['v4']['dipped_runs'] == {'old-d7': [], 'new-null-d7': [], 'new-null-d0': [], 'old-d0': ['-r5']}, 'the dipped run is listed under its arm only')
    o = rd(busy=True, dips=[('old-d0', '-r5')])
    ok(not o['valid'] and 'V4 spread' in o['invalid_because'] and o['v3']['label_note'] == 'lower bound (node busy)', 'a dipped run on unclean records is invalid')
    o = rd(dips=[('old-d0', '-r5'), ('new-null-d0', '-r6')])
    ok(not o['valid'] and o['rule']['outcome'] == 'b', 'two dipped runs are invalid')
    o = rd(ramp=0.03)
    ok(not o['valid'] and all(v > 12 for v in o['v4']['spread_pct'].values()) and sum(len(v) for v in o['v4']['dipped_runs'].values()) == 0
       and len(o['below_mean_gt12']['old-d0']) == 2, 'a 33 % ramp without a single V4 dip is invalid and lists its low runs')
    o = rd(failed=1)
    ok(not o['valid'] and 'done (failed arms: 0)' in o['invalid_because'] and 'jy rerun job_x' in state(o), 'a failed arm is invalid and names the ONE re-run')
    o = rd(ramp=0.02)
    ok(not o['valid'] and 'V4 spread' in o['invalid_because'] and not failed_job(o) and 'RULE (b)' in state(o) and 'jy rerun' not in state(o),
       'an invalid job by spread alone is rule (b), never a blind re-run')
    ok('RULE (b)' in state(report_for(parse(fixture(ramp=0.02), 12), jid='job_x', is_rerun=True)), 'a second round zero failing by spread is rule (b) again')
    ok('NOT MEASURED' in state(report_for(parse(fixture(failed=1), 12), jid='job_x', is_rerun=True)), 'an invalid re-run is NOT MEASURED')
    o = rd(rc=1)
    ok(not o['valid'] and 'ab rc=0' in o['invalid_because'], 'a non-zero rc is invalid')
    o = rd(space=True)
    ok(o['valid'] and o['old_server'] == '/x/artifacts/app support/bin-old/llama-server' and o['new_server'] == o['old_server']
       and all(k for _, k in o['v1']), 'server paths that contain a space are read as one binary')
    ok(not same_binary({'old_server': None, 'new_server': None}), 'two unread server lines never read as one binary')
    o = rd(space=True, two_bin=True)
    ok(not o['valid'] and 'the new server IS the old server (one binary)' in o['invalid_because'] and o['new_server'] != o['old_server'],
       'two different paths with spaces: not the null A/B')
    o = rd(two_bin=True)
    ok(not o['valid'] and 'the new server IS the old server (one binary)' in o['invalid_because'], 'two binaries is not the null A/B')
    ok('harness mismatch' in state(o) and 'jy rerun' not in state(o), 'two binaries never get a re-run')
    o = rd(ids={'new-null-d0-r3': 'deadbeef00000000'})
    ok(not o['valid'] and 'the reference ids in every timed run' in o['invalid_because'], 'a different id in one run is invalid')
    o = rd(missing=1)
    ok(not o['valid'] and '48 timed records, 12 per arm' in o['invalid_because'] and o['null_d0']['n'] == 11, 'a missing repetition is invalid')
    o = rd(order=True)
    ok(not o['valid'] and [k for k, v in o['v1'] if not v] == ['every run was served by its binary at its depth, in the registered order'],
       'a wrong arm order is invalid')
    o = rd(fatal=True)
    ok(not o['valid'] and 'no FATAL line' in o['invalid_because'], 'a FATAL line is invalid')
    o = rd(differ=True)
    ok(not o['valid'] and 'binaries differ' in ' '.join(o['invalid_because']), 'a differing-binary line is invalid')
    o = rd(state_lines=False)
    ok(not o['valid'] and 'a state line before and after' in ' '.join(o['invalid_because']), 'missing state lines are invalid')
    o = rd(no_end=True)
    ok(not o['v3']['records_clean'] and o['v3']['load_at_end'] is None, 'no end line leaves the record unclean')
    o = rd(therm='CPU_Speed_Limit=80;No performance warning level has been recorded;')
    ok(not o['v3']['records_clean'], 'a thermal clause that does not start with No leaves the record unclean')
    o = report_for(parse(fixture(reps=1), 12), jid=None)
    ok(not o['valid'] and o['rule'] is not None and 'FORMAT CHECK' not in state(o), 'one repetition read as twelve is invalid (the gate uses the gate mode)')
    o = report_for(parse(fixture(reps=1), 1), jid=None)
    ok(o['valid'] and 'FORMAT CHECK' in state(o), 'one repetition in gate mode reads as a format check')
    if os.path.exists(GATE_LOG):
        g = report_for(parse(ablog.lines(GATE_LOG), 1))
        ok(all(g['v1'][k][1] for k in (1, 2, 3, 4, 5, 7, 8, 9)) and 'FORMAT CHECK' in state(g) and len(g['runs']) == 4 and len(g['warmup_runs']) == 9,
           'the real local gate log parses (format only)')
    print('m1uns_report selftest: %d checks OK' % n)


def main():
    if '--selftest' in sys.argv:
        return selftest()
    if '--gate' in sys.argv:
        o = report_for(parse(ablog.lines(GATE_LOG), 1))
        o['node_name'] = 'the local machine'
        render(o)
        return 0
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    write = '--write' in sys.argv
    assert len(pos) == 1 and pos[0] == '0', __doc__
    first, j, o, lp = read(0)
    if o is None:
        print('round zero: %s' % ('no job in fleet-jobs-all.json' if j is None else 'the log of %s is not saved yet (bash tools/save_logs.sh fleet-jobs-all.json)' % j['id']))
        return 1
    render(o)
    if write:
        print('WROTE', write_result(first, j, o, lp))
    return 0


if __name__ == '__main__':
    sys.exit(main())
