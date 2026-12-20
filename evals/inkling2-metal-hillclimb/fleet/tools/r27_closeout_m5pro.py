#!/usr/bin/env python3
"""Round-27 close-out, M5 Pro part: REVERT by the standard-error clause (the rule as written).

Builds the Part B entry from the two reduced result files and the job logs (every number in the
text is read from them), prints it, and with --write: adds it to Part B (record_entry.py), appends
the ledger line, updates the two verdict notes (the standing arm does not change) and rewrites the
lab table. The M1 Ultra control job is not read here. Dry run by default.
"""
import json
import os
import re
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R = os.path.join(ROOT, 'record/results/')
L = os.path.join(ROOT, 'job-logs/')
DEVS = [('m5pro-a', 'job_j76qky2q7ktmtj6', 1.82, 'M5 Pro A', 'macmini-g2hg9f', '+1.99 %'),
        ('m5pro-b', 'job_3yhjk7x41fa0a7r', 1.65, 'M5 Pro B', 'macmini-hk732f', '+2.16 %')]
R8 = 'iq4_nl_f32_r8 nsg=1 nr0=8 smem=128'
STK = 'iq4_nl_f32 nsg=2 nr0=2 smem=128'


def mean_se(x):
    n = len(x)
    m = sum(x) / n
    return m, (sum((v - m) ** 2 for v in x) / (n - 1)) ** 0.5 / n ** 0.5


def fmt(x):
    return ' '.join('%.2f' % v for v in x)


def main():
    write = '--write' in sys.argv
    rows = []
    for dev, jid, ref, label, node, r24 in DEVS:
        d = json.load(open(R + 'fleet-r27-%s.json' % dev))
        ab = d['ab']
        arms = ab['arms']
        log = open(L + jid + '.log', errors='replace').read()
        settle = re.findall(r'\[out\] \[(\d\d:\d\d:\d\d)\] settle: (\d+)s after the build \([^)]*1-min load ([\d.]+) <', log)
        end = re.findall(r'\[out\] \[(\d\d:\d\d:\d\d)\] end of the timed phase: load: ([\d.]+) ([\d.]+) ([\d.]+); thermal record: (.*?)\n', log)
        thermal_end = 'no thermal warning' if end and 'No thermal warning' in end[0][4] else (end[0][4][:80] if end else '?')
        ended = re.search(r'\[out\] \[(\d\d:\d\d:\d\d)\] done \(failed arms: (\d+)\)', log)
        proof = {}
        for a in ('new-defaults', 'new-stock', 'old'):
            lines = [l for l in log.split('\n') if ('KNOBPROOF tag=%s-d7' % a) in l]
            proof[a] = (len(lines), sum(R8 in l for l in lines), sum(STK in l for l in lines))
        assert ab['ids'] == {'280359ac9279c7e0': 20} and ab['ids_identical'] is True, dev
        assert ended and ended.group(2) == '0', dev
        for a in ('old', 'stock', 'defaults'):
            assert arms[a]['n'] == 6 and len(arms[a]['runs']) == 6, (dev, a)
        po = ab['pairs']['vs_old']['stock']
        p25, se25 = mean_se(po['gain_pct'][1:6])
        dp = ab['pairs']['vs_stock']['defaults']
        assert proof['new-defaults'] == (6, 6, 0) and proof['new-stock'] == (6, 0, 6) and proof['old'][1:] == (0, 0), (dev, proof)
        h1 = (dp['mean_gain_pct'] >= 1.0 and dp['robust_gain_vs_ref_robust_pct'] >= 1.0 and dp['se_pct'] <= 0.3
              and dp['pairs_positive'] >= 5 and dp['n'] == 6)
        v2 = abs(p25 - ref) <= 2.5 and se25 <= 1.5
        rows.append(dict(dev=dev, jid=jid, ref=ref, label=label, node=node, r24=r24, ab=ab, settle=settle, end=end,
                         thermal_end=thermal_end, ended=ended, proof=proof, p25=p25, se25=se25, dp=dp, h1=h1, v2=v2))
        print('%s: valid=%s H1=%s  V2 pairs 2-6 %+.3f (se %.3f) ref %+.2f | defaults vs stock %+.3f se %.3f %d/6 robust %+.3f' %
              (dev, v2, h1, p25, se25, ref, dp['mean_gain_pct'], dp['se_pct'], dp['pairs_positive'], dp['robust_gain_vs_ref_robust_pct']))

    A, B = rows
    assert A['v2'] and B['v2'] and A['h1'] and not B['h1'], 'the verdict text below assumes A valid+H1, B valid+not H1'

    def runs(dev, arm):
        return fmt(list(dev['ab']['arms'][arm]['runs'].values()))

    t = []
    t.append('## Round 27 - the decision on both M5 Pro nodes: REVERT by the standard-error clause; the M1 Ultra control still queued (written <NOW>)')
    t.append('')
    t.append('Jobs `%s` (%s, `%s`; succeeded 2026-12-10T10:33:23Z) and `%s` (%s, `%s`; succeeded 2026-12-10T10:33:42Z), each '
             'submitted once at 09:53Z. Both settled %s s / %s s after the build at a 1-min load of %s / %s; both ended with no thermal '
             'warning recorded (1-min loads at the end %s / %s). Logs `job-logs/<job>.log`, reduced to `record/results/fleet-r27-m5pro-a.json` '
             'and `fleet-r27-m5pro-b.json`. The M1 Ultra control `job_nd8g9yykmr8d65w` has been queued since 09:53:57Z (no machine yet); '
             'nothing of it is read here.' % (A['jid'], A['label'], A['node'], B['jid'], B['label'], B['node'], A['settle'][0][1],
                                              B['settle'][0][1], A['settle'][0][2], B['settle'][0][2],
                                              ' '.join(A['end'][0][1:4]), ' '.join(B['end'][0][1:4])))
    assert A['thermal_end'] == B['thermal_end'] == 'no thermal warning'
    t.append('')
    t.append('**Validity (V1, V2 as pre-registered).** Both jobs: `ab rc=0`, `done (failed arms: 0)`, the candidate binaries differ, '
             'one record per run (6 per arm), ids `280359ac9279c7e0` in every run (20 records each), identical. V2, `stock` against '
             '`old`, pairs 2-6: A **%+.3f %% (se %.3f %%)** against the reference %+.2f %% of the device; B **%+.3f %% (se %.3f %%)** against '
             '%+.2f %% - both within 2.5 %% of the reference with an se of at most 1.5 %% -> **both jobs VALID**. Proof lines in every run of '
             'both jobs (`MUL_MV_ID_TUNING base=kernel_mul_mv_id_%s` in all 6 `defaults` runs and warmup; '
             '`base=kernel_mul_mv_id_%s` in all 6 `stock` runs and warmup; no iq4_nl line in the `old` runs).' %
             (A['p25'], A['se25'], A['ref'], B['p25'], B['se25'], B['ref'], R8, STK))
    t.append('')
    t.append('**The runs (tokens/s; the value of a run is the median of its 3 repetitions).**')
    t.append('')
    t.append('| arm | A: mean, runs | B: mean, runs |')
    t.append('|---|---|---|')
    for arm in ('old', 'stock', 'defaults'):
        t.append('| `%s` | %.3f: %s | %.3f: %s |' % (arm, A['ab']['arms'][arm]['mean_tps'], runs(A, arm),
                                                  B['ab']['arms'][arm]['mean_tps'], runs(B, arm)))
    t.append('')
    t.append('**H1 (`defaults` against `stock`).** A: paired mean **%+.3f %%** (se **%.3f %%**), robust-mean gain **%+.3f %%**, **%d of 6 pairs** '
             'in favour (%s) -> **HOLDS**. B: paired mean **%+.3f %%** (se **%.3f %%**), robust-mean gain **%+.3f %%**, **%d of 6 pairs** in '
             'favour (%s) -> the mean, the robust gain and the pairs hold, **the standard error does not (%.3f > 0.3)** -> '
             '**H1 FAILS on node B on a valid job.**' % (A['dp']['mean_gain_pct'], A['dp']['se_pct'], A['dp']['robust_gain_vs_ref_robust_pct'],
                                                        A['dp']['pairs_positive'], ' '.join('%+.2f' % v for v in A['dp']['gain_pct']),
                                                        B['dp']['mean_gain_pct'], B['dp']['se_pct'], B['dp']['robust_gain_vs_ref_robust_pct'],
                                                        B['dp']['pairs_positive'], ' '.join('%+.2f' % v for v in B['dp']['gain_pct']),
                                                        B['dp']['se_pct']))
    t.append('')
    t.append('**Decision (the rule as written): REVERT.** "H1 fails on a node on a valid job -> REVERT: nothing is kept, the candidate is '
             'recorded as not holding, and the cause is investigated before any resubmission." The candidate `dspark-iq4-m5-default.patch` '
             '(sha256 prefix `579b97dc0442`) does not enter the kept stack; the stack stays at the 17 backend + 4 drafter patches of round 26; '
             'the standing M5 Pro numbers stay (A 105.94, B 105.45). For the record, this round\'s `stock` means - the fleet pipeline, the '
             'unchanged product - are A %.3f and B %.3f. The knobs stay as overrides (`GGML_METAL_MUL_MV_ID_NSG=1 GGML_METAL_MUL_MV_ID_NR0=8` '
             'gives the pipeline this round measured). The M1 Ultra control job continues: when it ends it is reduced and H2 and H3 are read '
             'and recorded as evidence under the rule as written (an H3 that holds is a KEPT candidate for a later round; the round\'s '
             'candidate itself is reverted).' % (A['ab']['arms']['stock']['mean_tps'], B['ab']['arms']['stock']['mean_tps']))
    t.append('')
    t.append('**The cause, as far as the logs show (the investigation the rule asks for).** The failure is the noise clause, not the gain: on B '
             'the paired mean (%+.3f %%) equals the round-24 reading of that node (%s) and every pair is in favour. On B every arm lost about 4 %% '
             'across its six runs (old %.2f -> %.2f, stock %.2f -> %.2f, defaults %.2f/%.2f -> %.2f; on A about 2.3 %%), on an idle node (load at '
             'the end %s) without a thermal warning; pair 2 (%+.2f %%: `defaults-r2` %.2f, the best run of the job, against `stock-r2` %.2f) alone '
             'carries the standard error from about 0.2 to %.3f. The se limit of 0.3 %% was written from round 24\'s 0.12 / 0.20 and is applied as '
             'written. A resubmission is a new pre-registration and must be designed against this noise (more interleaved pairs, or a reading that '
             'cancels the within-job drift); none is made in this round.' %
             (B['dp']['mean_gain_pct'], B['r24'], list(B['ab']['arms']['old']['runs'].values())[0], list(B['ab']['arms']['old']['runs'].values())[-1],
              list(B['ab']['arms']['stock']['runs'].values())[0], list(B['ab']['arms']['stock']['runs'].values())[-1],
              list(B['ab']['arms']['defaults']['runs'].values())[0], list(B['ab']['arms']['defaults']['runs'].values())[1],
              list(B['ab']['arms']['defaults']['runs'].values())[-1], ' '.join(B['end'][0][1:4]), B['dp']['gain_pct'][1],
              list(B['ab']['arms']['defaults']['runs'].values())[1], list(B['ab']['arms']['stock']['runs'].values())[1], B['dp']['se_pct']))
    text = '\n'.join(t)
    print(text)
    if not write:
        print('\n dry run OK - nothing written; re-run with --write')
        return 0

    draft = os.path.join(ROOT, 'recovery-src/entry-r27-m5pro.md')
    open(draft, 'w').write(text + '\n')
    subprocess.run(['/usr/bin/python3', os.path.join(ROOT, 'tools/record_entry.py'), draft, '--write'], check=True)
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    line = {'id': 'fleet-r27', 'status': 'ROUND_27_REVERTED',
            'note_utc': now, 'device': 'm5pro-a+m5pro-b', 'jobs': 'job_j76qky2q7ktmtj6,job_3yhjk7x41fa0a7r',
            'context': ('both M5 Pro jobs valid (V2 pairs 2-6: A %+.3f se %.3f, B %+.3f se %.3f); H1 holds on A (%+.3f %%, se %.3f %%, 6/6) and '
                        'fails on B by the se clause (%+.3f %%, se %.3f %%, 6/6, robust %+.3f %%): REVERT by the rule as written; the candidate '
                        '579b97dc0442 is not kept; the stack stays at the round-26 17 + 4 patches; the M1 Ultra control job_nd8g9yykmr8d65w is still '
                        'queued and is read as evidence when it ends.' % (A['p25'], A['se25'], B['p25'], B['se25'], A['dp']['mean_gain_pct'],
                                                                         A['dp']['se_pct'], B['dp']['mean_gain_pct'], B['dp']['se_pct'],
                                                                         B['dp']['robust_gain_vs_ref_robust_pct']))}
    with open(os.path.join(ROOT, 'record/ledger-fleet.jsonl'), 'a') as f:
        f.write(json.dumps(line, sort_keys=True) + '\n')
    assert json.loads(open(os.path.join(ROOT, 'record/ledger-fleet.jsonl')).read().strip().split('\n')[-1]) == line
    vp = os.path.join(ROOT, 'record/verdicts.json')
    v = json.load(open(vp))
    assert v['m5pro-a']['arm'] == 'stock' and v['m5pro-b']['arm'] == 'stock'
    v['m5pro-a']['note'] = ('the candidate measured %s in round 24 (rejected as not proven) and %+.3f %% (se %.3f %%, 6 of 6) on this node in '
                            'round 27; round 27 is REVERTED by the rule as written because node B\'s standard error (0.448 %%) exceeded the '
                            'pre-registered 0.3 %%; the pipeline is unchanged' % (A['r24'], A['dp']['mean_gain_pct'], A['dp']['se_pct']))
    v['m5pro-b']['note'] = ('the candidate measured %s in round 24 and %+.3f %% in round 27 (6 of 6 pairs in favour) with a standard error of '
                            '%.3f %%, above the pre-registered 0.3 %%: round 27 is REVERTED by the rule as written; the pipeline is unchanged' %
                            (B['r24'], B['dp']['mean_gain_pct'], B['dp']['se_pct']))
    open(vp, 'w').write(json.dumps(v, indent=1) + '\n')
    assert json.load(open(vp))['m5pro-b']['note'] == v['m5pro-b']['note']
    subprocess.run(['/usr/bin/python3', os.path.join(ROOT, 'tools/table.py'), '--write'], check=True)
    print('WROTE Part B entry, ledger line (%s), verdict notes, lab table' % now)
    return 0


if __name__ == '__main__':
    sys.exit(main())
