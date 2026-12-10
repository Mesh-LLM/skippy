#!/usr/bin/python3
"""table.py - the lab performance table, built only from record/results/*.json.

usage: table.py [--write]        --write also stores it as record/LAB-TABLE.md
Start = round 18 depth-7 robust mean; current = the arm named in record/verdicts.json; ceilings = Table A of the
recovered record text (round 20). No number is typed into this file.
"""
import json
import os
import re
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
R = D + '/record/results/'


def load(name):
    return json.load(open(R + name))


def ceilings():
    L = open(D + '/recovery-src/gbrain-project-page.md').read().split('\n')
    a = next(i for i, s in enumerate(L) if s.startswith('**Table A'))
    out = {}
    for s in L[a:a + 16]:
        if s.startswith('|') and not s.startswith('| ---'):
            c = [x.strip() for x in s.strip('|').split('|')]
            if len(c) >= 14 and re.fullmatch(r'[0-9.]+', c[9]):
                out[c[0]] = float(c[9])
    return out


def main():
    v = json.load(open(D + '/record/verdicts.json'))
    ceil = ceilings()
    rows = []
    for dev in v['order']:
        e = v[dev]
        start = load('fleet-r18-%s.json' % dev)['depths']['7']['robust_mean_tps']
        cur = load(e['file'])['ab']['arms'][e['arm']]['mean_tps'] if e['file'] else None
        lab = e['label']
        c = ceil.get(lab, ceil.get('M5 Pro A') if lab.startswith('M5 Pro') else None)
        rows.append((lab, start, cur, e['status'], e['note'], c))
    ts = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out = ['**Lab performance table** (rebuilt %s from `record/results/*.json`; tokens per second on the fixed test at draft depth 7; '
           'start = round 18 robust mean, now = mean of 6 runs of the standing arm; ceiling = the streaming ceiling measured in round 20; '
           'one third of the ceiling = the proposed goal, not set by the operator)' % ts, '',
           '| Device | Start (round 18) | Now | Change | Share of ceiling | One third of ceiling | Status |',
           '|---|---:|---:|---:|---:|---:|---|']
    for lab, start, cur, status, note, c in rows:
        if cur is None:
            out.append('| %s | %.2f | – | – | %.0f %% | ≥ %.0f | %s |' % (lab, start, 100.0 * start / c, c / 3.0, status))
        else:
            out.append('| %s | %.2f | %.2f | %+.1f %% | %.1f %% | ≥ %.0f | %s |' % (lab, start, cur, 100.0 * (cur / start - 1.0), 100.0 * cur / c, c / 3.0, status))
    out += ['', 'Notes (one per device, from the recovered record):', '']
    out += ['- **%s:** %s' % (lab, note) for lab, start, cur, status, note, c in rows]
    text = '\n'.join(out) + '\n'
    print(text)
    if '--write' in sys.argv:
        open(D + '/record/LAB-TABLE.md', 'w').write(text)


if __name__ == '__main__':
    main()
