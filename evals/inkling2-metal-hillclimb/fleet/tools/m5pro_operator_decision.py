#!/usr/bin/python3
"""Record the operator's decision of 2026-12-10T20:12Z on the two M5 Pro nodes BESIDE the rule's verdicts.

usage: m5pro_operator_decision.py [--write]      (dry run by default)
Writes record/verdicts.json['main_pin'][m5pro-a|m5pro-b]:
  - `decision`, `reference_arm` and the measured numbers are NOT touched (the rule as written stays: REVERT);
  - `operator_decision` (new): what the operator decided, when, on what, and that it is not a rule outcome;
  - `label_note` (new): what tools/table.py prints in the main-pin block's Label column;
  - `note`: the rule's sentence as it was, followed by the operator decision.
Refuses to run twice, and refuses any device whose recorded decision is not REVERT by the standard-error clause.
"""
import json
import sys

V = '/Users/jdumay/skippy-fleet-hillclimb/record/verdicts.json'
sys.path.insert(0, '/Users/jdumay/skippy-fleet-hillclimb/tools')
import r30_closeout as C  # noqa: E402  (its dump keeps the file's layout)

WHEN = '2026-12-10T20:12Z'
JOBS = {'m5pro-a': ('M5 Pro A', 'job_n4n2yjk1ntsr73v', 'fleet-r30-m5pro-a.json'),
        'm5pro-b': ('M5 Pro B', 'job_cqd59r32ehwxtpm', 'fleet-r30-m5pro-b.json')}


def main():
    write = '--write' in sys.argv
    v = json.load(open(V))
    mp = v['main_pin']
    for dev, (label, job, f) in JOBS.items():
        e = mp[dev]
        assert e['decision'] == 'REVERT' and e['reference_arm'] == 'old', (dev, e['decision'], e['reference_arm'])
        assert e['job'] == job and e['file'] == f and e['label'] == label, (dev, e['job'], e['file'], e['label'])
        assert 'operator_decision' not in e and e.get('label_note') is None, ('already recorded', dev)
        assert 'standard-error clause alone' in e['note'] and e['note'].endswith('the rule as written, flagged to the operator'), e['note']
        e['operator_decision'] = {
            'decision': 'PROPOSED_FOR_GENERATION',
            'decided_utc': WHEN,
            'by': 'the operator - an own decision, not an outcome of the rule',
            'scope': '%s (GPU family 10)' % label,
            'object': ('the ported set of round 30: the fourteen campaign queue entries and the fourteen portable patches '
                       '(bundle e2416e016c21), on llama.cpp pin 918fe468'),
            'operator_words': '"2 - yes" ... "Make it so." - the answer to option (b) of the flag of 11:45Z',
            'rule_decision_unchanged': e['decision'],
            'main_reference_unchanged': e['reference_arm'],
            'not_done': 'no split of the ported set, no reading under another rule, no new job',
        }
        e['label_note'] = ('REVERT is the rule as written (the standard-error clause alone); the ported set is PROPOSED for this '
                           'generation by the operator\'s decision of ' + WHEN)
        e['note'] += ('; OPERATOR DECISION ' + WHEN + ' ("2 - yes"): as the operator\'s own decision, not a rule outcome, the ported '
                      'set IS proposed for the ' + label + ' generation (GPU family 10); the decision field stays REVERT as the rule '
                      'gives it')
        print(dev, '->', json.dumps(e, indent=1))
    assert 'operator_decision' not in v['_main_pin'], 'already described'
    v['_main_pin'] += (' Since ' + WHEN + ' an entry can carry `operator_decision`: a decision the OPERATOR took beside the rule '
                       '(m5pro-a and m5pro-b: the ported set is proposed for GPU family 10); `decision`, `reference_arm` and the '
                       'numbers stay what the rule as written gives, and `label_note` is what the lab table prints in its Label column.')
    if write:
        C.dump_verdicts(v)
        print('written')
    else:
        print('dry run - nothing written; _main_pin would become:', v['_main_pin'])


if __name__ == '__main__':
    main()
