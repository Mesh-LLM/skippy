#!/usr/bin/env python3
"""submit_r29_sweeps.py - derive and submit the four remaining round-29 step-1 sweeps (one job per device, once each).

usage: submit_r29_sweeps.py [--write] [--remaining]
Dry run by default. The sweeps of the M3 Ultra and the M6 b were submitted 2026-12-10T02:14Z; Part A of record/FLEET.md
orders "the M5 Pro nodes, the M1 Ultra and the M2 Air after the final verdict of round 27" (REVERT, final since
10:47:21Z). A sweep spec is the M3 Ultra sweep spec with exactly four fields changed: the name, flags.candidate,
flags.node_hw and the target node (asserted against the two recorded sweep specs and for every derived spec). The bundle
(digest a92194836670), the command and the environment are those of the recorded sweeps, untouched.

--write submits each spec once with `jy submit`, parses only the job id and status lines, records them in
recovery-src/r29-sweep-submit.json and appends the ids to recovery-src/job-ids-from-page.json. A device that already
has a job of that name on the lab (fleet-jobs-all.json) or an entry in the record is never submitted again.
"""
import copy
import json
import os
import re
import stat
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
BID = 'a92194836670'
# device, node, flags.node_hw (read from the round-30 specs of the same nodes)
DEVS = [('m5pro-a', 'macmini-g2hg9f', 'M5Pro-48GB'), ('m5pro-b', 'macmini-hk732f', 'M5Pro-48GB'),
        ('m1ultra', 'macstudio-2l0352', 'M1Ultra-128GB'), ('m2air', 'macbookair-jxgfd4', 'M2-16GB')]
TEMPLATES = ('job_3cs4yv30meqxq4m', 'job_pcya51xp41nqvwr')
CHANGED = ['/name', '/runtime/flags/candidate', '/runtime/flags/node_hw', '/target/nodes/0']
REC = os.path.join(ROOT, 'recovery-src/r29-sweep-submit.json')
IDS = os.path.join(ROOT, 'recovery-src/job-ids-from-page.json')
LINE = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$', re.M)          # `jy submit` prints the id and the status on two lines
STATUS = re.compile(r'^status\s+(\w+)\s*$', re.M)


def load(jid):
    full = json.load(open(os.path.join(ROOT, 'recovery-src/specs/%s.json' % jid)))
    return full['spec'] if 'spec' in full else full


def flat(x, pre=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, pre + '/' + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, pre + '/%d' % i)
    else:
        yield pre, x


def diff(a, b):
    fa, fb = dict(flat(a)), dict(flat(b))
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


def main():
    write = '--write' in sys.argv
    t1, t2 = (load(j) for j in TEMPLATES)
    assert diff(t1, t2) == CHANGED, diff(t1, t2)
    assert t1['runtime']['env'] == t2['runtime']['env'] and t1['runtime']['command'] == t2['runtime']['command']
    assert t1['runtime']['flags']['bundle_digest'] == BID and t1['name'].endswith(BID)
    jobs = json.load(open(os.path.join(ROOT, 'fleet-jobs-all.json')))
    done = json.load(open(REC)) if os.path.exists(REC) else {}
    specs = {}
    for dev, node, hw in DEVS:
        s = copy.deepcopy(t1)
        s['name'] = 'skippy-inkling2-favec-%s-%s' % (dev, BID)
        s['runtime']['flags']['candidate'] = 'fleet-r29-tune-%s' % dev
        s['runtime']['flags']['node_hw'] = hw
        s['target']['nodes'] = [node]
        assert diff(t1, s) == CHANGED, (dev, diff(t1, s))
        assert s['runtime']['env'] == t1['runtime']['env'] and s['runtime']['command'] == t1['runtime']['command']
        assert s['budget'] == t1['budget'] and s['target']['num_nodes'] == 1 and not s['target']['spot']
        assert not [j['id'] for j in jobs if j['name'] == s['name']] or dev in done, ('a job of this name exists on the lab', dev)
        specs[dev] = s
        print('%-8s %s | node %s (%s) | budget %d s' % (dev, s['name'], node, hw, s['budget']['max_duration_s']))
    todo = [d for d, _, _ in DEVS if not done.get(d, {}).get('job')]
    if done:
        print('RECORD EXISTS: %s' % ', '.join('%s=%s' % (d, v.get('job')) for d, v in sorted(done.items())))
        if not todo:
            print('all four are submitted - a re-run is `jy rerun <job id>`, never a second submit')
            return 0
        if '--remaining' not in sys.argv:
            print('%d device(s) have no job; re-run with --write --remaining to submit only those' % len(todo))
            return 0
    if not write:
        print('dry run OK - four specs validate (only the four registered fields differ from the recorded sweeps); nothing submitted')
        return 0
    out = dict(done)
    for dev in todo:
        s = specs[dev]
        sp = os.path.join(ROOT, 'recovery-src/specs/r29-sweep-%s.json' % dev)
        txt = json.dumps({'spec': s}, indent=1, sort_keys=True) + '\n'
        if os.path.exists(sp):
            assert open(sp).read() == txt, ('the stored spec differs', dev)
        else:
            with open(os.open(sp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
                f.write(txt)
        os.chmod(sp, 0o600)
        assert stat.S_IMODE(os.stat(sp).st_mode) == 0o600 and json.load(open(sp))['spec'] == s
        path = '/tmp/r29-sweep-submit-%s.json' % dev
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
            json.dump({'spec': s}, f)
        os.chmod(path, 0o600)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        log = '/tmp/r29-sweep-submit-%s.log' % dev
        with open(log, 'w') as lf:
            os.chmod(log, 0o600)
            r = subprocess.run(['jy', 'submit', path], stdout=lf, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '')))
        txt = open(log, errors='replace').read()
        m, st = LINE.search(txt), STATUS.search(txt)
        if not m or not st:
            err = re.search(r'(validation_failed|Error[^\n]{0,160})', txt)
            print('%-8s SUBMIT FAILED rc=%d: %s (check the lab for a job of this name before anything else)' % (dev, r.returncode, err.group(1) if err else 'no job line'))
            out[dev] = {'job': None, 'status': 'SUBMIT_FAILED', 'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            break   # stop at the first failure: never fire the rest blind
        out[dev] = {'job': m.group(1), 'status': st.group(1), 'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        print('%-8s %s  status %s' % (dev, m.group(1), st.group(1)))
        open(REC, 'w').write(json.dumps(out, indent=1, sort_keys=True) + '\n')   # written after every accepted submit
        os.chmod(REC, 0o600)
        time.sleep(2)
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
