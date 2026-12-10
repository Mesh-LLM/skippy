#!/usr/bin/python3
"""r27_verdict.py - apply the round-27 pre-registered rule, AS WRITTEN, to the round-27 result files.

usage: r27_verdict.py             the three r27 files + logs (prints the verdict; writes nothing)
       r27_verdict.py --selftest  validates the computation against the recorded r24/r26 numbers

The rule is Part A '## Round 27' of record/FLEET.md. This tool only computes and prints; the recording
(Part B, ledger, verdicts.json, table.py, MLflow, gbrain) is done by the close-out pass from these numbers.

  V1  ab rc=0; the candidate binaries differ from the fixed stack; one record per run; the ids in every run
  V2  stock against old, PAIRS 2-6 ONLY, within 2.5 % of the device reference and se <= 1.5 %
      (M5 Pro A +1.82 %, M5 Pro B +1.65 %, from the r24 per-run values; M1 Ultra +2.08 %, round 22)
  H1  (M5 Pro A and B, each on its own) defaults against stock: paired mean >= +1.0 %, robust-mean gain
      >= +1.0 %, se <= 0.3 %, >= 5 of 6 pairs, ids, the line
      'MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128' in every defaults run and
      'MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128' in every stock run
  H2  (M1 Ultra) defaults against stock on the same binary: paired mean within +-1.0 % of zero, se <= 1.0 %,
      identical ids, no _r8 line in any defaults run, the reference line in every stock run
  H3  (M1 Ultra) iq4s2r8 against defaults, the small-effect rule: paired mean >= +1.0 %, se <= 0.3 %,
      >= 5 of 6 pairs, ids identical, 'kernel_mul_mv_id_iq4_nl_f32_r8 nsg=2 nr0=8' in every iq4s2r8 run;
      a KEPT H3 changes no code this round (candidate of the next round); never read on an invalid job
  fallback (a re-run that fails V2 the same way): the decision pair is read only when clean - H1: every pair
      >= +1.0 %, se <= 0.3 %, the spread of both arms <= 12 %; H2: every pair within +-1.0 %, se <= 1.0 %,
      both spreads <= 12 % - labelled 'kept with the reference arm disturbed in both jobs'
  decision: H1 holds on both nodes AND H2 holds -> KEPT; H1 fails on a node on a valid job, or H2 fails on a
      valid job -> REVERT; otherwise UNDECIDED (one re-run per job, never a second)
"""
import re
import statistics
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R = ROOT + '/record/results/'
L = ROOT + '/job-logs/'
IDS = '280359ac9279c7e0'
R8_DEFAULTS = 'MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128'
REF_STOCK = 'MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128'
R8_S2R8 = 'kernel_mul_mv_id_iq4_nl_f32_r8 nsg=2 nr0=8'

# device, job id, V2 reference (as written in the round-27 registration), role
DEVS = [
    ('m5pro-a', 'job_j76qky2q7ktmtj6', 1.82, 'h1'),
    ('m5pro-b', 'job_3yhjk7x41fa0a7r', 1.65, 'h1'),
    ('m1ultra', 'job_nd8g9yykmr8d65w', 2.08, 'h2h3'),
]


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


def r2(x):
    return None if x is None else round(x, 2)


def proof_tags(log_path):
    tags = {}
    for line in open(log_path, errors='replace'):
        m = re.search(r'KNOBPROOF tag=(\S+)\s*(.*?)\s*$', line)
        if m:
            tags[m.group(1)] = [s.strip() for s in m.group(2).split(' ; ') if s.strip()]
    return tags


def no_line(tags, pre, forbid):
    """True when every timed run of the arm is free of the forbidden substring (H2's no-_r8 clause)."""
    tt = timed_tags(tags, pre)
    return bool(tt) and not any(forbid in ln for t in tt for ln in tags[t]), len(tt)


def timed_tags(tags, pre):
    """The KNOBPROOF tags of an arm's timed runs (rep 1 has no -rN suffix; warmup excluded)."""
    return sorted(t for t in tags if t.startswith(pre) and not t.startswith('warmup'))


def check_proof(tags, pre, needle, forbid=None):
    """True when every timed run of the arm carries needle (and none carries forbid)."""
    tt = timed_tags(tags, pre)
    if not tt:
        return False, 0
    ok = all(any(needle in ln for ln in tags[t]) for t in tt)
    if forbid:
        ok = ok and not any(forbid in ln for t in tt for ln in tags[t])
    return ok, len(tt)


def crosscheck(ab, key, path, m, se):
    got = ab['pairs'].get(path, {}).get(key, {})
    for name, mine in (('mean_gain_pct', m), ('se_pct', se)):
        if got.get(name) is not None and mine is not None:
            assert abs(got[name] - mine) < 0.011, ('reduce.py mismatch', name, got[name], round(mine, 3))


def verdict_for(dev, jid, ref, role):
    res = R + 'fleet-r27-%s.json' % dev
    log = L + '%s.log' % jid
    try:
        import json
        result = json.load(open(res))
    except FileNotFoundError:
        return {'dev': dev, 'state': 'NOT REDUCED YET (run reduce.py --write %s first)' % jid}
    ab = result['ab']
    arms = ab['arms']
    out = {'dev': dev, 'job': jid, 'file': 'fleet-r27-%s.json' % dev}
    logtxt = open(log, errors='replace').read() if _exists(log) else ''
    tags = proof_tags(log) if logtxt else {}

    # V1
    v1 = []
    v1.append(('ab rc=0', ab.get('ab_rc') == 'ab rc=0'))
    v1.append(('binaries differ', 'candidate binaries differ from the fixed stack' in logtxt))
    v1.append(('done, failed arms 0', ab.get('done_line', '').endswith('failed arms: 0)')))
    v1.append(('ids in every run', ab.get('ids_identical') is True and set(ab.get('ids', {})) == {IDS}))
    v1.append(('one record per run (n=6 per arm)', all(a.get('n') == 6 for a in arms.values())))
    out['v1'] = v1
    valid = all(ok for _, ok in v1) and 'stock' in arms and 'defaults' in arms and 'old' in arms
    out['valid'] = valid
    if not valid:
        out['state'] = 'INVALID for the decision (V1); one re-run allowed, never a second'
        return out

    # V2: stock against old, pairs 2-6 only
    g = paired_gains(arms['stock']['runs'], arms['old']['runs'], 'new-stock-', 'old-')
    p26 = g[1:6]
    m26, se26 = mean_se(p26)
    out['v2'] = {'pairs_2_6': [round(x, 3) for x in p26], 'mean': round(m26, 3), 'se': round(se26, 3),
                 'reference': ref, 'within_2.5': abs(m26 - ref) <= 2.5, 'se_le_1.5': se26 <= 1.5}
    crosscheck(ab, 'stock', 'vs_old', statistics.mean(g), None)
    out['v2_pass'] = abs(m26 - ref) <= 2.5 and se26 <= 1.5
    out['state'] = 'VALID' if out['v2_pass'] else 'V2 FAILED (invalid for the decision; one re-run allowed)'

    # decision pair: defaults against stock
    dg = paired_gains(arms['defaults']['runs'], arms['stock']['runs'], 'new-defaults-', 'new-stock-')
    dm, dse = mean_se(dg)
    robust_gain = 100.0 * (arms['defaults']['robust_mean_tps'] / arms['stock']['robust_mean_tps'] - 1.0)
    crosscheck(ab, 'defaults', 'vs_stock', dm, dse)
    out['decision_pair'] = {'pairs': [round(x, 3) for x in dg], 'mean': round(dm, 3), 'se': round(dse, 3),
                            'positive': sum(1 for x in dg if x > 0), 'robust_gain': round(robust_gain, 3),
                            'spread_defaults': arms['defaults']['spread_rel'], 'spread_stock': arms['stock']['spread_rel']}
    ok_def, n_def = check_proof(tags, 'new-defaults-d7', R8_DEFAULTS)
    ok_stk, n_stk = check_proof(tags, 'new-stock-d7', REF_STOCK)
    if role == 'h1':
        dp = out['decision_pair']
        h1 = (dm >= 1.0 and robust_gain >= 1.0 and dse is not None and dse <= 0.3 and dp['positive'] >= 5
              and ok_def and ok_stk)
        out['h1'] = {'holds': h1, 'proof_defaults_runs': n_def, 'proof_stock_runs': n_stk}
        if not out['v2_pass']:
            fb = (all(x >= 1.0 for x in dg) and dse <= 0.3
                  and dp['spread_defaults'] <= 12 and dp['spread_stock'] <= 12)
            out['fallback_h1_clean'] = fb
    else:
        no_r8, _ = no_line(tags, 'new-defaults-d7', '_r8')
        h2 = (abs(dm) <= 1.0 and dse is not None and dse <= 1.0 and no_r8 and ok_stk)
        out['h2'] = {'holds': h2, 'mean': round(dm, 3), 'se': round(dse, 3),
                     'no_r8_in_defaults': no_r8, 'proof_stock_runs': n_stk}
        if not out['v2_pass']:
            dp = out['decision_pair']
            fb = (all(abs(x) <= 1.0 for x in dg) and dse <= 1.0
                  and dp['spread_defaults'] <= 12 and dp['spread_stock'] <= 12)
            out['fallback_h2_clean'] = fb
        # H3: iq4s2r8 against defaults (never read on an invalid job)
        if out['v2_pass'] and 'iq4s2r8' in arms:
            hg = paired_gains(arms['iq4s2r8']['runs'], arms['defaults']['runs'], 'new-iq4s2r8-', 'new-defaults-')
            hm, hse = mean_se(hg)
            ok_h3, n_h3 = check_proof(tags, 'new-iq4s2r8-d7', R8_S2R8)
            out['h3'] = {'pairs': [round(x, 3) for x in hg], 'mean': round(hm, 3), 'se': round(hse, 3),
                         'positive': sum(1 for x in hg if x > 0), 'proof_runs': n_h3,
                         'holds': (hm >= 1.0 and hse <= 0.3 and sum(1 for x in hg if x > 0) >= 5 and ok_h3)}
        elif 'iq4s2r8' not in arms:
            out['h3'] = 'iq4s2r8 arm missing'
        else:
            out['h3'] = 'not read (invalid job)'
    out['runs'] = {a: {k: round(v, 3) for k, v in sorted(arms[a]['runs'].items())} for a in arms}
    out['robust_means'] = {a: arms[a]['robust_mean_tps'] for a in arms}
    return out


def _exists(p):
    import os
    return os.path.exists(p)


def selftest():
    import json
    ok = True

    def chk(name, got, want, tol=0.011):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print('  %-52s computed %8.3f  recorded %6.2f  %s' % (name, got, want, 'OK' if good else 'FAIL'))

    print('r24 m5pro-a (job_z4fctj7qskvzpw2):')
    ab = json.load(open(R + 'fleet-r24-m5pro-a.json'))['ab']
    arms = ab['arms']
    g = paired_gains(arms['defaults']['runs'], arms['stock']['runs'], 'new-defaults-', 'new-stock-')
    m, se = mean_se(g)
    chk('defaults vs stock paired mean (registered +1.99)', m, 1.99)
    chk('defaults vs stock se (registered 0.12)', se, 0.12)
    assert sum(1 for x in g if x > 0) == 6
    v2 = mean_se(paired_gains(arms['stock']['runs'], arms['old']['runs'], 'new-stock-', 'old-')[1:6])
    chk('stock vs old pairs 2-6 mean (registered +1.82)', v2[0], 1.82)
    chk('stock vs old pairs 2-6 se (registered 0.07)', v2[1], 0.07)

    print('r24 m5pro-b (job_789vwwm97wg43b4):')
    ab = json.load(open(R + 'fleet-r24-m5pro-b.json'))['ab']
    arms = ab['arms']
    g = paired_gains(arms['defaults']['runs'], arms['stock']['runs'], 'new-defaults-', 'new-stock-')
    m, se = mean_se(g)
    chk('defaults vs stock paired mean (registered +2.16)', m, 2.16)
    chk('defaults vs stock se (registered 0.20)', se, 0.20)
    v2 = mean_se(paired_gains(arms['stock']['runs'], arms['old']['runs'], 'new-stock-', 'old-')[1:6])
    chk('stock vs old pairs 2-6 mean (registered +1.65)', v2[0], 1.65)
    chk('stock vs old pairs 2-6 se (registered 0.32)', v2[1], 0.32)

    print('r26 m2air re-run (job_9sw57h37z32qbe7):')
    ab = json.load(open(R + 'fleet-r26-m2air-rerun.json'))['ab']
    arms = ab['arms']
    v2 = mean_se(paired_gains(arms['stock']['runs'], arms['old']['runs'], 'new-stock-', 'old-')[1:6])
    chk('stock vs old pairs 2-6 mean (recorded +0.348)', v2[0], 0.348)
    chk('stock vs old pairs 2-6 se (recorded 0.638)', v2[1], 0.638)
    g = paired_gains(arms['defaults']['runs'], arms['stock']['runs'], 'new-defaults-', 'new-stock-')
    m, se = mean_se(g)
    chk('defaults vs stock paired mean (recorded +8.855)', m, 8.855)
    chk('defaults vs stock se (recorded 0.766)', se, 0.766)
    assert sum(1 for x in g if x > 0) == 6

    print('r24 m1ultra (job_swfe45etwkepnf3): no stock arm (the r27 H2 proof clause cites this)')
    ab = json.load(open(R + 'fleet-r24-m1ultra.json'))['ab']
    print('  arms:', sorted(ab['arms'].keys()), '-> stock missing, as recorded')
    tags = proof_tags(L + 'job_swfe45etwkepnf3.log')
    no_r8, n = no_line(tags, 'new-defaults-d7', '_r8')
    print('  defaults runs without an _r8 line: %d tags, no _r8 = %s (registered: the r24 proof)' % (n, no_r8))
    ok = ok and no_r8 and n == 6

    print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


def main():
    if '--selftest' in sys.argv:
        return selftest()
    import json
    outs = [verdict_for(dev, jid, ref, role) for dev, jid, ref, role in DEVS]
    for o in outs:
        print(json.dumps(o, indent=1, sort_keys=True))
        print()
    if all(o.get('state') == 'NOT REDUCED YET (run reduce.py --write %s first)' % o['job'] for o in outs if 'job' in o):
        print('no r27 result files yet')
        return 0
    h1 = [o for o in outs if o.get('h1') is not None]
    h2 = [o for o in outs if o.get('h2') is not None]
    holds = lambda o, k: (o.get(k, {}) or {}).get('holds') or o.get('fallback_%s_clean' % k.replace('h2', 'h2').replace('h1', 'h1'))
    h1a, h1b = (holds(o, 'h1') for o in h1) if len(h1) == 2 else (None, None)
    h2h = holds(h2[0], 'h2') if h2 else None
    h1_fail = any(o.get('valid') and o.get('v2_pass') and o.get('h1', {}).get('holds') is False for o in h1)
    h2_fail = any(o.get('valid') and o.get('v2_pass') and o.get('h2', {}).get('holds') is False for o in h2)
    h3 = next((o.get('h3') for o in h2 if isinstance(o.get('h3'), dict)), None)
    print('DECISION (the round-27 rule as written):')
    print('  H1 m5pro-a: %s   H1 m5pro-b: %s   H2 m1ultra: %s' % (h1a, h1b, h2h))
    if h3:
        print('  H3 m1ultra (exploration): %s' % ('KEPT as the candidate of the next round' if h3.get('holds') else 'not kept'))
    if h1a and h1b and h2h:
        print('  -> KEPT (the candidate becomes the next patch of the kept stack; the standing M5 Pro numbers')
        print('     become the measured defaults means of this round; the knobs stay as overrides)')
    elif h1_fail or h2_fail:
        print('  -> REVERT (nothing kept; the cause is investigated before any resubmission)')
    else:
        print('  -> UNDECIDED (no keep, no revert; one re-run per job, never a second)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
