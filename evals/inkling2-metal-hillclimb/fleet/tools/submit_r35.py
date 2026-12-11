#!/usr/bin/python3
"""submit_r35.py - submit the one job of round 35 (the M1 Ultra row of PR #404), once.

usage: submit_r35.py [--write]
Dry run by default (validates recovery-src/specs/r35-m1ultra.json and prints what would be submitted; no spec content is
printed). --write submits it once with `jy submit` (the file is {"spec": ...}), parses only the job id and status lines,
records them in recovery-src/r35-submit.json and appends the id to recovery-src/job-ids-from-page.json.
Refuses to run again once the submit record holds a job (never submit a job twice; a re-run is `jy rerun`).
"""
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
IDS = os.path.join(ROOT, 'recovery-src/job-ids-from-page.json')
NODE = 'macstudio-2l0352'
BID = '717266a92ae1'
NAME = 'skippy-inkling2-ab15-fleet-r35-m1ultra-%s' % BID
LINE = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$', re.M)          # `jy submit` prints the id and the status on two lines
STATUS = re.compile(r'^status\s+(\w+)\s*$', re.M)


def main():
    write = '--write' in sys.argv
    path = os.path.join(ROOT, 'recovery-src/specs/r35-m1ultra.json')
    rec = os.path.join(ROOT, 'recovery-src/r35-submit.json')
    s = json.load(open(path))
    env = s['runtime']['env']
    rev = s['runtime']['workspace']['repos'][0]['rev']
    assert s['name'] == NAME, s['name']
    assert re.fullmatch(r'[0-9a-f]{40}', rev) and env['JIANYANG_COMMIT'] == rev, 'revision'
    assert env['INKLING2_CANDIDATE'] == 'fleet-r35-m1ultra' and s['runtime']['flags']['candidate'] == 'fleet-r35-m1ultra'
    assert env['INKLING2_PATCHES'] == '' and env['INKLING2_NEW_ENV'] == 'change:' and env['INKLING2_OLD_ENV'] == ''
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_SWEEP'] == '0'
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096', 'protocol'
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, len(chunks) + 1)) and all(v for _, v in chunks), 'bundle chunks'
    assert hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID, 'the chunks are not the bundle'
    assert s['target']['nodes'] == [NODE] and s['target']['executor'] == 'lab' and s['target']['num_nodes'] == 1
    print('%s | node %s | rev %s | no candidate patch | bundle %s (%d chunks) | budget %d s' % (
        s['name'], NODE, rev[:8], BID, len(chunks), s['budget']['max_duration_s']))
    if os.path.exists(rec):
        done = json.load(open(rec))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything'
        print('RECORD EXISTS (r35-submit.json): %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (
            done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - the spec validates; nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/r35-submit.json'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/r35-submit.log'
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '')))
    txt = open(log, errors='replace').read()
    m, st = LINE.search(txt), STATUS.search(txt)
    out = {'round': 'r35', 'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    fd = os.open(rec, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    assert json.load(open(rec)) == out, 'record read-back'
    if not m or not st:
        err = re.search(r'(validation_failed|Error[^\n]{0,160})', txt)
        print('SUBMIT FAILED rc=%d: %s - recorded in r35-submit.json; read the lab before any other submit' % (
            r.returncode, err.group(1) if err else 'no job line'))
        return 1
    ids = json.load(open(IDS))
    before = len(ids)
    if out['job'] not in ids:
        ids.append(out['job'])
    open(IDS, 'w').write(json.dumps(ids, indent=1) + '\n')
    assert json.load(open(IDS)) == ids
    print('%s  status %s  (record r35-submit.json; id list %d -> %d)' % (out['job'], out['status'], before, len(ids)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
