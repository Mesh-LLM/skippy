#!/usr/bin/python3
"""table.py - the lab performance table, built only from record/results/*.json.

usage: table.py [--write]        --write also stores it as record/LAB-TABLE.md
Start = round 18 depth-7 robust mean; current = the arm named in record/verdicts.json; ceilings = Table A of the
recovered record text (round 20). No number is typed into this file.
Second block (round 30, the sync bench): verdicts.json['main_pin'][device] = {file, decision, reference_arm
('sync' or 'old'; null when the decision is UNDECIDED - an invalid job establishes no
main reference and the table prints 'none (invalid job)'), label, note}; its numbers are read from that result file.
Third block (round 31, the remaining port): verdicts.json['round31'][device] = {file, job, decision, paired (the statistics the rule
read, or null when the decision is UNDECIDED - the means are then shown for the record only and nothing is read), label,
label_note, note}; the means are read from that result file (`old` = sync, `full` = full), the standing number from the first block.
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
    # ---- the main-pin block (round 30, the sync bench): verdicts.json['main_pin'] names the job and the decision per device
    mp = [(dev, e) for dev in v['order'] for e in [v.get('main_pin', {}).get(dev)] if e and e.get('file')]
    if mp:
        out += ['', '**Main\'s pin - the sync bench (round 30)** (llama.cpp `918fe468`, skippy `db181d1a`: `main` = main as it stands, '
                '`main + ported` = the same plus the fourteen campaign queue entries and the fourteen portable patches; one job per device, a rule '
                'written before the jobs; the standing numbers above are the full stack on the old base and do not change this round)', '',
                '| Device | main | main + ported | ported against main (paired mean, se, pairs) | Main reference on the new pin | Decision | Label |',
                '|---|---:|---:|---|---:|---|---|']
        for dev, e in mp:
            ab = load(e['file'])['ab']
            old, new = ab['arms']['old'], ab['arms'].get(e.get('ported_arm', 'sync'))
            pr = ab['pairs'].get('vs_old', {}).get(e.get('ported_arm', 'sync'), {})
            # reference_arm null (UNDECIDED: the job and its re-run both invalid) establishes no main reference
            ref = ('%.3f' % new['mean_tps']) if e.get('reference_arm') == 'sync' else ('%.3f' % old['mean_tps']) if e.get('reference_arm') == 'old' \
                else 'none (invalid job)'
            out.append('| %s | %.3f | %.3f | %+.3f %% (se %s %%, %s of %s) | %s | %s | %s |' % (
                e.get('label', dev), old['mean_tps'], new['mean_tps'], pr.get('mean_gain_pct', 0.0),
                'n/a' if pr.get('se_pct') is None else '%.3f' % pr['se_pct'], pr.get('pairs_positive', 'n/a'), pr.get('n', 'n/a'),
                ref, e['decision'], e.get('label_note') or '-'))
        out += ['', 'Notes of the main-pin block (one per device):', '']
        out += ['- **%s:** %s' % (e.get('label', dev), e['note']) for dev, e in mp]
    # ---- the remaining port (round 31): verdicts.json['round31'] names the result file, the job, the decision and the paired statistics
    # the rule read (null for UNDECIDED: the job and its re-run are both invalid - the means are shown for the record only, nothing is read)
    r31 = [(dev, e) for dev in v['order'] for e in [v.get('round31', {}).get(dev)] if e and e.get('file')]
    if r31:
        out += ['', '**The remaining port (round 31)** (llama.cpp `918fe468`, skippy `b47d9179`: `sync` = the round-30 stack, the checkout\'s queue with the '
                'fourteen campaign entries plus the fourteen portable patches; `full` = the same plus the seven ported patches; one job per device, a rule '
                'written before the jobs; the standing numbers above do not change this round)', '',
                '| Device | sync | full | full against sync (paired mean, se, pairs) | Against the standing number: sync, full | Decision | Label |',
                '|---|---:|---:|---|---|---|---|']
        for dev, e in r31:
            ab = load(e['file'])['ab']
            sync, full = ab['arms']['old'], ab['arms']['full']
            und = e['decision'] == 'UNDECIDED'
            st = v[dev]
            standing = load(st['file'])['ab']['arms'][st['arm']]['mean_tps'] if st.get('file') else None
            p = e.get('paired') or {}
            paired = 'not read (invalid job)' if und else '%+.3f %% (se %s %%, %s of %s)%s' % (
                p['mean_gain_pct'], 'n/a' if p.get('se_pct') is None else '%.3f' % p['se_pct'], p.get('pairs_in_favour'), p.get('pairs'),
                '; one dipped run excluded with its pair' if p.get('excluded_run_and_pair') else '')
            cross = 'not read (invalid job)' if und else 'n/a (no standing number)' if standing is None else '%+.3f %%, %+.3f %%' % (
                100.0 * (sync['mean_tps'] / standing - 1.0), 100.0 * (full['mean_tps'] / standing - 1.0))
            bad = ' (invalid job)' if und else ''
            out.append('| %s | %.3f%s | %.3f%s | %s | %s | %s | %s |' % (
                e.get('label', dev), sync['mean_tps'], bad, full['mean_tps'], bad, paired, cross, e['decision'], e.get('label_note') or '-'))
        out += ['', 'Notes of the remaining-port block (one per device):', '']
        out += ['- **%s:** %s' % (e.get('label', dev), e['note']) for dev, e in r31]
    text = '\n'.join(out) + '\n'
    print(text)
    if '--write' in sys.argv:
        open(D + '/record/LAB-TABLE.md', 'w').write(text)


if __name__ == '__main__':
    main()
