#!/usr/bin/python3
"""r35_report.py - round 35, the M1 Ultra row of PR #404: the round-33 reading, applied to the round-35 job.

usage: r35_report.py [--selftest]         default: the job's reading; prints, WRITES NOTHING
The rule is Part A "Round 33" of record/FLEET.md (V1-V4, the four cells, the paired gains), applied as written by
tools/r33_report.py; round 35 (Part A "Round 35") runs the same job under a new name and changes nothing of the rule.
The job is `skippy-inkling2-ab15-fleet-r35-m1ultra-717266a92ae1` (its re-run when one exists); the result file is
`record/results/fleet-r35-m1ultra[-rerun].json`.
--selftest: the wrapper's reading of the six round-33 jobs equals tools/r33_report.py's own reading of them (the same
rule), and the job lookup finds round 33's M1 Ultra re-run by its name prefix. The real record is not written.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablog        # noqa: E402
import r33_report as T  # noqa: E402

DEV, ROUND, BID = 'm1ultra', 'r35', '717266a92ae1'
PREFIX = 'skippy-inkling2-ab15-fleet-%s-%s-' % (ROUND, DEV)


def lookup(prefix):
    """The job whose name starts with `prefix`: the re-run when one exists, else the first; (job, is_rerun) or (None, False)."""
    p = T.ROOT + '/fleet-jobs-all.json'
    if not os.path.exists(p):
        return None, False
    js = [j for j in json.load(open(p)) if j['name'].startswith(prefix)]
    reruns = [j for j in js if j.get('rerun_of')]
    if reruns:
        return reruns[-1], True
    return (js[0], False) if js else (None, False)


def read_job(j, is_rerun, rnd=ROUND, dev=DEV):
    """The reading of one job of the PR table bench: its result file `fleet-<rnd>-<dev>[-rerun].json` and its log."""
    p = T.R + 'fleet-%s-%s%s.json' % (rnd, dev, '-rerun' if is_rerun else '')
    if not os.path.exists(p):
        return {'dev': dev, 'not_reduced': True, 'job': j['id'], 'status': j.get('status'), 'ended_at': j.get('ended_at')}
    ab = json.load(open(p))['ab']
    ls = ablog.lines('%s%s.log' % (T.L, j['id']))
    return T.report_for(dev, ab, ls, j['id'], is_rerun, j.get('machine'))


def read():
    j, is_rerun = lookup(PREFIX)
    return None if j is None else read_job(j, is_rerun)


def show(o):
    if o is None:
        print('m1ultra no job')
        return
    if o.get('not_reduced'):
        print('m1ultra %s %s, ended %s - reduce the log to a result file first' % (o['job'], o['status'], o['ended_at']))
        return
    m = o['means']
    print('m1ultra %s%s %s' % (o['job'], ' (the re-run)' if o['is_rerun'] else '', T.state(o)))
    print('       main %.3f / %.3f (no / with speculation), this change %.3f / %.3f | gain d7 %+.3f %% (se %s, %d/%d), d0 %+.3f %% (se %s, %d/%d) | spreads %s' % (
        m['main_d0'], m['main_d7'], m['change_d0'], m['change_d7'],
        o['gain_d7']['mean_pct'], o['gain_d7']['se_pct'], o['gain_d7']['pairs_in_favour'], o['gain_d7']['n'],
        o['gain_d0']['mean_pct'], o['gain_d0']['se_pct'], o['gain_d0']['pairs_in_favour'], o['gain_d0']['n'], o['v4']['spread_pct']))
    print('       runs: ' + ' ; '.join('%s %s' % (c, [round(x, 3) for x in o['runs'][c].values()]) for c in T.CELLS))
    print('       settle: %s' % (o['v3']['settle'] or 'none')[:160])
    print(T.md_row(o))


def selftest():
    n = 0
    for dev in T.DEVS:
        j, is_rerun = T.jobs_for(dev)
        if j is None:
            continue
        a = T.read(dev)
        b = read_job(j, is_rerun, 'r33', dev)
        assert a == b, dev
        n += 1
    j, is_rerun = lookup('skippy-inkling2-ab15-fleet-r33-prbench-m1ultra-717266a92ae1')
    assert j and j['id'] == 'job_p579depjn4t7w2z' and is_rerun, 'the lookup must find round 33\'s M1 Ultra re-run'
    n += 1
    assert lookup(PREFIX + 'does-not-exist') == (None, False)
    n += 1
    print('r35_report selftest: %d checks OK (the reading equals r33_report.py on every recorded round-33 job)' % n)


def main():
    if '--selftest' in sys.argv:
        return selftest()
    show(read())
    return 0


if __name__ == '__main__':
    sys.exit(main())
