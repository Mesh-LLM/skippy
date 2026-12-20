#!/usr/bin/python3
"""reduce.py - rebuild one result file per fleet job from its copied log (dry run by default).

usage: reduce.py [--write] [--force] [<job id> ...]      default: every job of fleet-jobs-all.json that has a log
Every number in a result file is read from the job's own log. Nothing is typed in from memory.
"""
import hashlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog  # noqa: E402

D = '/Users/jdumay/skippy-fleet-hillclimb'
LOGS, OUT = D + '/job-logs', D + '/record/results'
DEVICES = ('m1ultra', 'm2air', 'm3ultra', 'm6a', 'm6b', 'm5pro-a', 'm5pro-b')
REF_ID = '280359ac9279c7e0'


def r3(x):
    return round(float(x), 3)


def result_name(j):
    n = j['name'].replace('skippy-inkling2-', '')
    toks = n.split('-')
    dev = next((t for t in toks if t in DEVICES), None)
    if dev is None and 'm5pro' in toks and toks[toks.index('m5pro') + 1:toks.index('m5pro') + 2] and toks[toks.index('m5pro') + 1] in ('a', 'b'):
        dev = 'm5pro-' + toks[toks.index('m5pro') + 1]
    rnd = next((t for t in toks if re.fullmatch(r'r\d+', t)), None)
    if n.startswith('ab15-fleet-r18-'):
        base = 'fleet-r18-%s' % dev
    elif n.startswith('ab15-fleet-r19-'):
        base = 'fleet-r19-audit-%s' % dev
    elif n.startswith('ab15-fleet-r22-'):
        base = 'fleet-r22-knobs-%s' % dev
    elif n.startswith('ab15-fleet-'):
        base = 'fleet-%s-%s' % (rnd, dev)
    elif n.startswith('floors-'):
        base = 'fleet-r20-%s' % dev
    elif n.startswith('knobs-'):
        base = 'fleet-r21-%s' % dev
    elif n.startswith('favec-'):
        base = 'fleet-r29-tune-%s' % dev
    else:
        base = n
    if j.get('rerun_of'):
        base += '-rerun'
    return base + '.json'


# ---------------------------------------------------------------- A/B jobs (one JSON block)
KNOBPROOF = re.compile(r'^KNOBPROOF tag=(\S+)\s*(.*?)\s*$')   # the job command's proof grep, one line per server log


def robust(vals):
    """Mean of the per-run values, runs more than 10 % from the median run excluded (the record's 'robust mean')."""
    med = statistics.median(vals)
    return statistics.mean([v for v in vals if abs(v / med - 1.0) <= 0.10])


def suffix(k, name):
    pre = 'old-' if name == 'old' else 'new-%s-' % name
    assert k.startswith(pre), ('run key does not belong to the arm', k, name)
    return k[len(pre):]


def pair_stats(new, name, ref):
    """Paired per-run gains of arm `name` against arm `ref` (run rK against run rK)."""
    pre = 'old-' if ref == 'old' else 'new-%s-' % ref
    gains = [100.0 * (v / ref_runs[ref][pre + suffix(k, name)] - 1.0)
             for k, v in sorted(new.items()) if pre + suffix(k, name) in ref_runs[ref]]
    assert gains, ('no paired run', name, ref)
    return {'n': len(gains), 'gain_pct': [r3(x) for x in gains], 'mean_gain_pct': r3(statistics.mean(gains)),
            'se_pct': r3(statistics.stdev(gains) / len(gains) ** 0.5) if len(gains) > 1 else None,
            'pairs_positive': sum(1 for x in gains if x > 0)}


ref_runs = {}


def arm_entry(g, st, obj):
    """One arm of the collector's `stats` (key <old|new_label>_<depth>): its runs, the harness mean and the robust mean."""
    parts = g.split('_')
    runs = dict(obj['samples'].get(g, {}))
    vals = [v for k in sorted(runs) for v in [runs[k]]]
    med = statistics.median(vals)
    return {'depth': parts[-1], 'n': st['n'], 'mean_tps': st['mean'], 'best_tps': st['best'],
            'worst_tps': st['worst'], 'spread_rel': st['spread_rel'], 'runs': runs,
            'robust_mean_tps': r3(robust(vals)), 'outlier_runs': [k for k in sorted(runs) if abs(runs[k] / med - 1.0) > 0.10]}


def pair_stats_ref(new, name, ref_name, ref):
    """Paired per-run gains of arm `name` against the runs of arm `ref_name` given in `ref` (run rK against run rK)."""
    pre = 'old-' if ref_name == 'old' else 'new-%s-' % ref_name
    gains = [100.0 * (v / ref[pre + suffix(k, name)] - 1.0)
             for k, v in sorted(new.items()) if pre + suffix(k, name) in ref]
    assert gains, ('no paired run', name, ref_name)
    return {'n': len(gains), 'gain_pct': [r3(x) for x in gains], 'mean_gain_pct': r3(statistics.mean(gains)),
            'se_pct': r3(statistics.stdev(gains) / len(gains) ** 0.5) if len(gains) > 1 else None,
            'pairs_positive': sum(1 for x in gains if x > 0)}


def reduce_d0(obj):
    """The target-only arms (keys ending `_d0`, round 33 on): `arms_d0` by name and the paired gains against `old` (`pairs_d0`)."""
    stats = {g: st for g, st in obj['stats'].items() if g.endswith('_d0')}
    arms = {}
    for g, st in sorted(stats.items()):
        name = 'old' if g.split('_')[0] == 'old' else g.split('_')[1]
        arms[name] = arm_entry(g, st, obj)
    assert 'old' in arms, 'no old_d0 arm'
    pairs = {'vs_old': {}}
    for name, a in arms.items():
        if name == 'old':
            continue
        e = pair_stats_ref(a['runs'], name, 'old', arms['old']['runs'])
        e['mean_gain_vs_ref_mean_pct'] = r3(100.0 * (a['mean_tps'] / arms['old']['mean_tps'] - 1.0))
        e['robust_gain_vs_ref_robust_pct'] = r3(100.0 * (a['robust_mean_tps'] / arms['old']['robust_mean_tps'] - 1.0))
        pairs['vs_old'][name] = e
    return arms, pairs


def reduce_ab(obj, ls):
    global ref_runs
    arms = {}
    for g, st in sorted(obj['stats'].items()):
        if g.endswith('_d0'):      # the target-only arms are reduced apart (arms_d0): a file without them is unchanged
            continue
        parts = g.split('_')
        name = 'old' if parts[0] == 'old' else parts[1]
        runs = dict(obj['samples'].get(g, {}))
        vals = [v for k in sorted(runs) for v in [runs[k]]]
        med = statistics.median(vals)
        arms[name] = {'depth': parts[-1], 'n': st['n'], 'mean_tps': st['mean'], 'best_tps': st['best'],
                      'worst_tps': st['worst'], 'spread_rel': st['spread_rel'], 'runs': runs,
                      'robust_mean_tps': r3(robust(vals)), 'outlier_runs': [k for k in sorted(runs) if abs(runs[k] / med - 1.0) > 0.10]}
    ref_runs = {'old': arms['old']['runs']}
    for ref in ('stock', 'table'):          # `table`: the round-29 arm that repeats the behaviour before the round
        if ref in arms:
            ref_runs[ref] = arms[ref]['runs']
    pairs = {}
    for ref in ('old', 'stock', 'table'):
        if ref not in ref_runs:
            continue
        pairs['vs_' + ref] = {}
        for name, a in arms.items():
            if name == ref:
                continue
            e = pair_stats(a['runs'], name, ref)
            e['mean_gain_vs_ref_mean_pct'] = r3(100.0 * (a['mean_tps'] / arms[ref]['mean_tps'] - 1.0))
            e['robust_gain_vs_ref_robust_pct'] = r3(100.0 * (a['robust_mean_tps'] / arms[ref]['robust_mean_tps'] - 1.0))
            pairs['vs_' + ref][name] = e
    ids = {}
    for v in obj.get('ids_sha', {}).values():
        k = ','.join(v)
        ids[k] = ids.get(k, 0) + 1
    markers = {}
    for g, mk in obj.get('markers', {}).items():
        markers[g] = {k: sum(1 for x in mk.values() if isinstance(x, dict) and x.get(k) == 1) for k in ('no_logits_graph', 'no_logits_default')}
    rc = [s for s in ls if re.match(r'^ab rc=\d+', s)]
    done = [s for s in ls if 'done (failed arms:' in s]
    order = ['old'] + sorted(k for k in arms if k != 'old')
    proof = {}
    for s in ls:
        m = KNOBPROOF.match(s)
        if m:
            proof[m.group(1)] = [x.strip() for x in m.group(2).split(' ; ') if x.strip()]
    out = {'candidate': obj.get('candidate'), 'node': obj.get('node'), 'ids_identical': obj.get('ids_identical'), 'ids': ids,
           'arms': {k: arms[k] for k in order}, 'pairs': pairs, 'markers': markers, 'knobproof': proof,
           'compare_new_minus_old': obj.get('compare_new_minus_old'), 'warmup_tps': obj.get('warmup_tps'),
           'ab_rc': rc[-1] if rc else None, 'done_line': done[-1] if done else None,
           'mean_rule': 'mean_tps = mean of the 6 per-run values (the harness mean); robust_mean_tps = the same after excluding runs more than 10 % from the median run'}
    if any(g.endswith('_d0') for g in obj['stats']):
        out['arms_d0'], out['pairs_d0'] = reduce_d0(obj)
        out['ids_d0'] = {}
        for t in sorted(obj.get('ids_sha', {})):
            if t.endswith('d0') or '-d0' in t:
                k = ','.join(obj['ids_sha'][t])
                out['ids_d0'][k] = out['ids_d0'].get(k, 0) + 1
        out['reps_per_run'] = obj.get('reps_per_run')          # the round-33 reading (tools/r33_report.py) needs it per tag
    return out


# ---------------------------------------------------------------- round 18 (depth sweep, RAWRESULT lines)
RAW = re.compile(r'^RAWRESULT result-(\S+) INKLING2_RESULT (\{.*\})$')


def reduce_depths(ls):
    recs = {}
    for s in ls:
        m = RAW.match(s)
        if not m:
            continue
        d = json.loads(m.group(2))
        tm = re.fullmatch(r'sweep-d(\d+)(?:-r([2-9]))?', d['tag'])  # the plain depth-sweep arm only; the instrumented arms (sweep-x-*) are not runs of it
        if not tm:
            continue
        dep = tm.group(1)
        run = 'r' + (tm.group(2) or '1')
        recs.setdefault(dep, {})[run] = {k: d.get(k) for k in ('median_tps', 'min_tps', 'max_tps', 'median_ttft', 'draft_n', 'draft_n_accepted', 'ids_sha')}
    out = {}
    for dep in sorted(recs, key=int):
        rs = recs[dep]
        order = [k for k in ('r1', 'r2', 'r3', 'r4', 'r5', 'r6') if k in rs]
        vals = [rs[k]['median_tps'] for k in order]
        med = statistics.median(vals)
        keep = [v for v in vals if abs(v / med - 1.0) <= 0.10]
        out[dep] = {'runs': {k: rs[k] for k in order}, 'median_run_tps': r3(med),
                    'outlier_runs': [k for k in order if abs(rs[k]['median_tps'] / med - 1.0) > 0.10],
                    'n_runs': len(vals), 'n_kept': len(keep), 'mean_all_tps': r3(statistics.mean(vals)),
                    'robust_mean_tps': r3(statistics.mean(keep)),
                    'ids': sorted({','.join(rs[k]['ids_sha'] or []) for k in order})}
    return {'depths': out,
            'robust_rule': 'mean of the per-run median tps over the 6 runs, runs more than 10 % from the median run excluded (as recorded for round 18)'}


# ---------------------------------------------------------------- floors (round 20) and knobs (round 21)
MM = re.compile(r'^MMSWEEP (?:pass=(\d+) set=(\S+)|round=(\d+) args=(\d+ \d+ \d+)) MMBENCH (\S+)\s+type=(\S+)\s+w=(\[[^\]]+\]) rows=(\d+)\s+wall\s+([0-9.]+) us\s+gpu\s+([0-9.]+) us\s+enc\s+([0-9.]+) us\s+rec/iter\s+([0-9.]+)\s+read\s+([0-9.]+) MB\s+([0-9.]+) GB/s')


def mm_lines(ls):
    out = []
    for s in ls:
        m = MM.match(s)
        if m:
            g = m.groups()
            out.append({'pass': int(g[0] or g[2]), 'set': g[1], 'shape': g[4], 'type': g[5], 'w': g[6], 'rows': int(g[7]),
                        'wall_us': float(g[8]), 'gpu_us': float(g[9]), 'enc_us': float(g[10]), 'rec_per_iter': float(g[11]),
                        'read_mb': float(g[12]), 'gbps': float(g[13])})
    return out


def reduce_floors(ls):
    mem = []
    for s in ls:
        m = re.match(r'^MEMBENCH pass=(\d+) (\[.*\])$', s)
        if m:
            mem.append({'pass': int(m.group(1)), 'buffers': json.loads(m.group(2))})
    heads = [s for s in ls if s.startswith('MMSWEEP round=') and ' args=' in s]
    return {'membench': mem, 'shapes': mm_lines(ls), 'sweep_heads': heads}


def reduce_knobs(ls):
    knob = [s for s in ls if s.startswith('KNOB ')]
    rc = [s for s in ls if s.startswith('KNOBRC ')]
    states = [s for s in ls if re.match(r'^\[\d\d:\d\d:\d\d\] (pass|end|done)', s)]
    return {'knob_sets': knob, 'knobrc': rc, 'shapes': mm_lines(ls), 'state_lines': states,
            'proof_lines': len([s for s in ls if s.startswith('KNOBPROOF ')])}


# ---------------------------------------------------------------- round 29 step 1 (favec sweep)
CELL = re.compile(r'^# dtype=(\S+) dk=(\d+) dv=(\d+) ne11=(\d+) ne01=(\d+):\s+(.*?)\s+=> (.*)$')
NOISE = re.compile(r'^# noise dk=(\d+) dv=(\d+) ne11=(\d+) ne01=(\d+) spread=([0-9.]+)%')
QNE = re.compile(r'Q(\d)NE(\d)=([0-9.]+)(\*?)')


def table_cfg(fam):
    """Configuration the tuned table gives the fleet verify point (q4_0, 128, 128, KV-length bucket 2, batch bucket 4) for a
    GPU family, as corrected in Part A of record/FLEET.md (01:59:21Z) and read in fa_vec_pick / fa_vec_tuned_table of
    ggml-metal-tuning.cpp at a084485ad (2026-12-10T11:17Z): the exact row for the bucket, else the batch default row
    (ne11_b -1, ne01_b 1), else the baseline. family 7 (1, 4) by its batch default; family 8 (2, 4) by its batch default;
    family 9 (1, 4) by its batch default; family 10 (1, 4) by its EXACT row for the bucket (its batch default is (2, 4));
    every family from 11 on (1, 1). The first version of this function read (2, 4) for family 10; no result read before
    the correction was of family 10 (the M6 b is 11, the M3 Ultra 9)."""
    return {7: [1, 4], 8: [2, 4], 9: [1, 4], 10: [1, 4]}.get(fam, [1, 1])


def reduce_favec(ls):
    beg = ls.index('FAVEC_SWEEP_LOG_BEGIN') + 1 if 'FAVEC_SWEEP_LOG_BEGIN' in ls else 0
    end = ls.index('FAVEC_SWEEP_LOG_END') if 'FAVEC_SWEEP_LOG_END' in ls else len(ls)
    cells, noise, drops = {}, {}, []
    for s in ls[beg:end]:
        m = CELL.match(s)
        if m:
            cells[(m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)))] = {
                't': {(int(q), int(ne)): float(t) for q, ne, t, _ in QNE.findall(m.group(6))},
                'star': [(int(q), int(ne)) for q, ne, t, st in QNE.findall(m.group(6)) if st == '*'],
                'verdict': '=> ' + m.group(7)}
            continue
        n = NOISE.match(s)
        if n:
            noise[(int(n.group(1)), int(n.group(2)), int(n.group(3)), int(n.group(4)))] = float(n.group(5))
        elif 'DROP' in s:
            drops.append(s)
    fam_m = [re.match(r'^FAVEC_FAMILY n=(\d+)', s) for s in ls]
    fam = int([m.group(1) for m in fam_m if m][-1])
    tbl = tuple(table_cfg(fam))
    gate = {}
    for label, ne11 in (('kv3072_b8', 3072), ('kv8192_b8', 8192)):
        key = ('q4_0', 128, 128, ne11, 8)
        c = cells.get(key)
        n = noise.get((128, 128, ne11, 8))
        dropped = [d for d in drops if re.search(r'ne11=%d\b' % ne11, d) and re.search(r'ne01=8\b', d)]
        present = bool(c) and bool(c['t'])
        clean = present and n is not None and n < 10.0 and not dropped and all(v > 0 for v in c['t'].values())
        e = {'present': present, 'noise_pct': n, 'dropped': bool(dropped), 'clean': clean}
        if present:
            best = c['star'][0] if c['star'] else min(c['t'], key=c['t'].get)
            e.update({'t_us': {'%d,%d' % k: v for k, v in sorted(c['t'].items())}, 'best': list(best), 'verdict': c['verdict']})
            if tbl in c['t']:
                e['table_cfg'] = list(tbl)
                e['gain_vs_table_pct'] = r3(100.0 * (c['t'][tbl] / c['t'][best] - 1.0))  # how much faster, in time, than the table configuration (as first recorded for round 29)
        gate[label] = e
    both = all(gate[k]['clean'] for k in gate)
    gains = [gate[k].get('gain_vs_table_pct') for k in gate]
    g1 = 'INVALID' if not both else ('PASS' if min(gains) >= 15.0 else 'CLOSED')
    driver = {}
    for s in ls:
        m = re.match(r'^FAVEC_(\w+) (.*)$', s)
        if m:
            driver.setdefault(m.group(1), []).append(m.group(2))
    rows = driver.get('ROW', [])
    best = None
    if both and g1 == 'PASS':
        order = sorted(gate['kv3072_b8']['t_us'].items(), key=lambda kv: kv[1])
        best = [int(x) for x in order[0][0].split(',')]
    allb = {}
    for k, c in sorted(cells.items(), key=lambda kv: (kv[0][4], kv[0][3])):
        if k[4] == 8 and c['t']:
            b = c['star'][0] if c['star'] else min(c['t'], key=c['t'].get)
            allb['%d/8' % k[3]] = {'best': list(b), 'best_us': c['t'][b], 'table_us': c['t'].get(tbl), 'verdict': c['verdict']}
    return {'gpu_family': fam, 'table_cfg_at_fleet_point': list(tbl), 'driver': {k: v for k, v in driver.items() if k != 'ROW'},
            'tuner_rows': rows, 'n_cells': len(cells), 'n_noise_lines': len(noise), 'drops': drops, 'gate': gate,
            'gate_g1': g1, 'candidate': best, 'all_batch8_cells': allb, 'cells': {'%s/%d/%d/%d/%d' % k: {'t_us': {'%d,%d' % q: v for q, v in sorted(c['t'].items())}, 'verdict': c['verdict']} for k, c in cells.items()},
            'noise': {'%d/%d/%d/%d' % k: v for k, v in noise.items()}}


# ---------------------------------------------------------------- driver
def reduce_job(j):
    p = '%s/%s.log' % (LOGS, j['id'])
    raw = open(p, 'rb').read()
    ls = ablog.lines(p)
    obj, _, _ = ablog.result_json(ls)
    name = j['name']
    out = {'job': j['id'], 'job_name': name, 'machine': j.get('machine'), 'created_at': j.get('created_at'),
           'started_at': j.get('started_at'), 'ended_at': j.get('ended_at'), 'rerun_of': j.get('rerun_of'),
           'source_log': 'job-logs/%s.log' % j['id'], 'log_bytes': len(raw), 'log_sha256': hashlib.sha256(raw).hexdigest(),
           'result_file': result_name(j)}
    if name.startswith('skippy-inkling2-ab15-fleet-r18-'):
        out['kind'] = 'depth-sweep'
        out.update(reduce_depths(ls))
    elif obj is not None and 'stats' in obj:
        out['kind'] = 'ab'
        out['ab'] = reduce_ab(obj, ls)
    elif name.startswith('skippy-inkling2-floors-'):
        out['kind'] = 'floors'
        out.update(reduce_floors(ls))
    elif name.startswith('skippy-inkling2-knobs-'):
        out['kind'] = 'knobs'
        out.update(reduce_knobs(ls))
    elif name.startswith('skippy-inkling2-favec-'):
        out['kind'] = 'favec-sweep'
        out.update(reduce_favec(ls))
    else:
        out['kind'] = 'other'
        out['tail'] = ls[-5:]
    out['last_line'] = ls[-1] if ls else None
    return out


def brief(o):
    k = o['kind']
    if k == 'ab':
        a = o['ab']
        parts = ['%s %.3f' % (n, v['mean_tps']) for n, v in a['arms'].items()]
        pr = ['%s %+.2f%% se %s %d/%d' % (n, v['mean_gain_pct'], v['se_pct'], v['pairs_positive'], v['n']) for ref in a['pairs'] for n, v in a['pairs'][ref].items()]
        s = 'ids %s %s | %s | %s' % (a['ids_identical'], sorted(a['ids'])[:2], ' ; '.join(parts), ' ; '.join(pr))
        if 'arms_d0' in a:
            s += ' | d0: %s | ids_d0 %s' % (' ; '.join('%s %.3f' % (n, v['mean_tps']) for n, v in a['arms_d0'].items()), sorted(a['ids_d0']))
        return s
    if k == 'depth-sweep':
        return ' '.join('d%s %s (out %s)' % (d, v['robust_mean_tps'], ','.join(v['outlier_runs']) or '-') for d, v in o['depths'].items())
    if k == 'favec-sweep':
        return 'family %d table %s G1 %s candidate %s | %s' % (o['gpu_family'], o['table_cfg_at_fleet_point'], o['gate_g1'], o['candidate'],
                                                          ' ; '.join('%s best %s gain %s noise %s' % (n, g.get('best'), g.get('gain_vs_table_pct'), g.get('noise_pct')) for n, g in o['gate'].items()))
    if k == 'floors':
        return 'membench passes %d p50 %s GB/s | %d shape lines' % (len(o['membench']), [b.get('p50_gbps') for m in o['membench'] for b in m['buffers']], len(o['shapes']))
    if k == 'knobs':
        return '%d knob sets | %d shape lines | rc lines %d' % (len(o['knob_sets']), len(o['shapes']), len(o['knobrc']))
    return ' '.join(o.get('tail', [])[-1:])[:80]


def main():
    write = '--write' in sys.argv
    force = '--force' in sys.argv
    want = [a for a in sys.argv[1:] if a.startswith('job_')]
    jobs = [j for j in json.load(open(D + '/fleet-jobs-all.json')) if (not want or j['id'] in want) and os.path.exists('%s/%s.log' % (LOGS, j['id']))]
    os.path.isdir(OUT) or os.makedirs(OUT)
    for j in jobs:
        o = reduce_job(j)
        path = '%s/%s' % (OUT, o['result_file'])
        exists = os.path.exists(path)
        print('%s %-22s %s' % (j['id'], o['result_file'][:22], brief(o)))
        if write and (force or not exists):
            o['rebuilt'] = 'from the job log copied from the lab control plane; written %s' % time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            new = json.dumps(o, indent=1, sort_keys=True) + '\n'
            open(path, 'w').write(new)
            assert open(path).read() == new, 'read-back'


if __name__ == '__main__':
    main()
