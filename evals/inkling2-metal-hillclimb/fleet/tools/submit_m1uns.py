#!/usr/bin/python3
"""submit_m1uns.py - submit the lab job of one round of the M1 Ultra no-speculation climb (M1U-NS, Part A 'Round 36'), once.

usage: submit_m1uns.py <round> [--write]        (round 0 = the measurement-building job)
Dry run by default (validates recovery-src/specs/m1uns-r<round>-m1ultra.json and prints what would be submitted; no spec content is
printed). --write submits it once with `jy submit` (the file is {"spec": ...}; a bare dict fails the lab's validation), parses only the
job id and status lines, records them in recovery-src/m1uns-r<round>-submit.json and appends the id to
recovery-src/job-ids-from-page.json.
Refuses to run again once the round's submit record holds a job (never submit a job twice; a re-run is `jy rerun`).
Modelled on tools/submit_m3uns.py (the M3 Ultra climb).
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
NODE_HW = 'M1Ultra-128GB'
LINE = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$', re.M)          # `jy submit` prints the id and the status on two lines
STATUS = re.compile(r'^status\s+(\w+)\s*$', re.M)
# the environment each round's job was registered with (Part A 'Round 36' of record/FLEET.md): round 0 = the NULL A/B of the
# measurement-building job (one binary for both arms; twelve repetitions; a ten-minute sustained warm-up)
EXPECT = {
    0: {'INKLING2_NEW_ENV': 'null:INKLING2_NULL=1', 'INKLING2_AB_D0': '1', 'INKLING2_AB_ENV_ONLY': '1', 'INKLING2_SWEEP': '0',
        'INKLING2_PATCHES': '', 'INKLING2_ARM_REPS': '12', 'INKLING2_WARMUP_MIN': '10'},
}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    assert len(args) == 1 and args[0].isdigit(), __doc__
    n = int(args[0])
    write = '--write' in sys.argv
    cand = 'm1uns-r%d-m1ultra' % n
    path = os.path.join(ROOT, 'recovery-src/specs/%s.json' % cand)
    rec = os.path.join(ROOT, 'recovery-src/%s-submit.json' % cand)
    s = json.load(open(path))
    env = s['runtime']['env']
    bid = s['runtime']['flags']['bundle_digest']
    rev = s['runtime']['workspace']['repos'][0]['rev']
    assert s['name'] == 'skippy-inkling2-%s-%s' % (cand, bid), s['name']
    assert re.fullmatch(r'[0-9a-f]{40}', rev) and env['JIANYANG_COMMIT'] == rev, 'revision'
    patches = env['INKLING2_PATCHES'].split()
    assert len(set(patches)) == len(patches) and all(p.endswith('.patch') for p in patches), 'patch list'
    assert n in EXPECT, 'no round %d is registered' % n
    assert {k: env[k] for k in EXPECT[n]} == EXPECT[n], 'the environment is not the registered one'
    assert env['INKLING2_CANDIDATE'] == cand and s['runtime']['flags']['candidate'] == cand
    assert env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096', 'protocol'
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, len(chunks) + 1)) and all(v for _, v in chunks), 'bundle chunks'
    assert hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == bid, 'the chunks are not the bundle'
    assert s['target']['nodes'] == [NODE] and s['target']['executor'] == 'lab' and s['target']['num_nodes'] == 1
    assert s['runtime']['flags']['node_hw'] == NODE_HW
    print('%s | node %s | rev %s | %d candidate patches | bundle %s (%d chunks) | budget %d s' % (
        s['name'], NODE, rev[:8], len(patches), bid, len(chunks), s['budget']['max_duration_s']))
    if os.path.exists(rec):
        done = json.load(open(rec))
        assert done.get('job'), 'a submit record without a job id: read it before doing anything (%s)' % os.path.basename(rec)
        print('RECORD EXISTS (%s): %s status %s - never submit a job twice; a re-run is `jy rerun %s`' % (
            os.path.basename(rec), done['job'], done.get('status'), done['job']))
        return 0
    if not write:
        print('dry run OK - the spec validates; nothing submitted; re-run with --write')
        return 0
    tmp = '/tmp/%s-submit.json' % cand
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': s}, f)
    os.chmod(tmp, 0o600)
    assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600
    log = '/tmp/%s-submit.log' % cand
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        r = subprocess.run(['jy', 'submit', tmp], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH='/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '/.cargo/bin:' + os.environ.get('PATH', '')))
    txt = open(log, errors='replace').read()
    m, st = LINE.search(txt), STATUS.search(txt)
    out = {'round': n, 'climb': 'M1U-NS', 'job': m.group(1) if m else None, 'status': st.group(1) if st else None,
           'note_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    fd = os.open(rec, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    assert json.load(open(rec)) == out, 'record read-back'
    if not m or not st:
        err = re.search(r'(validation_failed|Error[^\n]{0,160})', txt)
        print('SUBMIT FAILED rc=%d: %s - recorded in %s; read the lab before any other submit' % (
            r.returncode, err.group(1) if err else 'no job line', os.path.basename(rec)))
        return 1
    ids = json.load(open(IDS))
    before = len(ids)
    if out['job'] not in ids:
        ids.append(out['job'])
    open(IDS, 'w').write(json.dumps(ids, indent=1) + '\n')
    assert json.load(open(IDS)) == ids
    print('%s  status %s  (record %s; id list %d -> %d)' % (out['job'], out['status'], os.path.basename(rec), before, len(ids)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
