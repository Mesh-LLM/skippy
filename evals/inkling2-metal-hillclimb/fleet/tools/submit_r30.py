#!/usr/bin/env python3
"""submit_r30.py - submit the six round-30 specs, once each.

usage: submit_r30.py [--write]
Dry run by default (validates the six specs and prints what would be submitted; no spec content is
printed). --write submits each spec once with `jy submit` (the file is {"spec": ...}; a bare dict fails
the lab's validation), parses only the job id and status lines, records them in
recovery-src/r30-submit.json and appends the ids to recovery-src/job-ids-from-page.json.
Refuses to run again once r30-submit.json exists (never submit a job twice; a re-run is `jy rerun`).
"""
import json
import os
import re
import stat
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
DEVS = ['m5pro-a', 'm5pro-b', 'm1ultra', 'm2air', 'm3ultra', 'm6b']
BID = 'e2416e016c21'
REV = 'db181d1a983d00b3cb0680820b508252f708c785'
REC = os.path.join(ROOT, 'recovery-src/r30-submit.json')
IDS = os.path.join(ROOT, 'recovery-src/job-ids-from-page.json')
LINE = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$', re.M)          # `jy submit` prints the id and the status on two lines
STATUS = re.compile(r'^status\s+(\w+)\s*$', re.M)


def main():
    write = '--write' in sys.argv
    specs = {}
    for dev in DEVS:
        p = os.path.join(ROOT, 'recovery-src/specs/r30-sync-%s.json' % dev)
        s = json.load(open(p))
        env = s['runtime']['env']
        assert s['name'] == 'skippy-inkling2-ab15-fleet-r30-sync-%s-%s' % (dev, BID), (dev, s['name'])
        assert s['runtime']['workspace']['repos'][0]['rev'] == REV, dev
        assert env['JIANYANG_COMMIT'] == REV, dev
        assert env['INKLING2_PATCHES'].count(' ') == 27 and len(env['INKLING2_PATCHES'].split()) == 28, dev
        assert env['INKLING2_NEW_ENV'] == 'sync:' and env['INKLING2_CANDIDATE'] == 'fleet-r30-sync-%s' % dev, dev
        assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096', dev
        chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
        assert [i for i, _ in chunks] == list(range(1, 11)) and all(v for _, v in chunks), dev
        assert s['runtime']['flags']['bundle_digest'] == BID, dev
        specs[dev] = s
        print('%-8s %s | node %s | budget %d | 10 chunks' % (dev, s['name'], s['target']['nodes'][0], s['budget']['max_duration_s']))
    done = {}
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert set(done) <= set(DEVS), done
    todo = [d for d in DEVS if not done.get(d, {}).get('job')]
    if done and (not todo or '--remaining' not in sys.argv):
        print('RECORD EXISTS (%s): %s' % (os.path.basename(REC), ', '.join('%s=%s' % (d, v.get('job')) for d, v in sorted(done.items()))))
        if not todo:
            print('all six are submitted - a re-run is `jy rerun <job id>`, never a second submit')
        else:
            print('%d device(s) have no job; re-run with --write --remaining to submit only those' % len(todo))
        return 0
    if not write:
        print('dry run OK - six specs validate; nothing submitted; re-run with --write')
        return 0
    out = dict(done)
    for dev in todo:
        path = '/tmp/r30-submit-%s.json' % dev
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
            json.dump({'spec': specs[dev]}, f)
        os.chmod(path, 0o600)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        log = '/tmp/r30-submit-%s.log' % dev
        with open(log, 'w') as lf:
            os.chmod(log, 0o600)
            r = subprocess.run(['jy', 'submit', path], stdout=lf, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '')))
        txt = open(log, errors='replace').read()
        m = LINE.search(txt)
        st = STATUS.search(txt)
        if not m or not st:
            err = re.search(r'(validation_failed|Error[^\n]{0,160})', txt)
            print('%-8s SUBMIT FAILED rc=%d: %s' % (dev, r.returncode, err.group(1) if err else 'no job line'))
            out[dev] = {'job': None, 'status': 'SUBMIT_FAILED', 'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            break   # stop at the first failure: never fire the rest blind
        out[dev] = {'job': m.group(1), 'status': st.group(1), 'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        print('%-8s %s  status %s' % (dev, m.group(1), st.group(1)))
        time.sleep(2)
    open(REC, 'w').write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    os.chmod(REC, 0o600)
    assert json.load(open(REC)) == out
    ids = json.load(open(IDS))
    before = len(ids)
    for dev, v in out.items():
        if v.get('job') and v['job'] not in ids:
            ids.append(v['job'])
    open(IDS, 'w').write(json.dumps(ids, indent=1) + '\n')
    assert json.load(open(IDS)) == ids
    print('WROTE %s and the id list (%d -> %d ids)' % (os.path.basename(REC), before, len(ids)))
    return 0 if all(v.get('job') for v in out.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
