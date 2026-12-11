#!/usr/bin/env python3
"""submit_r29_favec.py - submit the three round-29 step-2 specs, once each.

usage: submit_r29_favec.py [--write]
Dry run by default. It validates the three specs (recovery-src/specs/r29-favec-<device>.json) against the
Part A registration of round 29 step 2, re-verifies the bundle they carry (the chunks decode to the tar of
recovery-src/bundles/<bundle id>/BUNDLE.tar.xz; the candidate member's sha256), and re-reads the LOCAL
CORRECTNESS RUN that gates the submit (the registration: before any submit the local build + correctness
run on the M5 Max must show identical ids 280359ac9279c7e0 in every arm and the V1 proof lines, with the
arms of the spec being submitted). No spec content is printed (never a spec's env or any key).

--write submits each spec once with `jy submit` (the file is {"spec": ...}; mode 600 in /tmp), parses only
the job id and status lines, records them in recovery-src/r29-favec-submit.json and appends the ids to
recovery-src/job-ids-from-page.json. Refuses to run again once that record exists (never submit a job
twice; a re-run is `jy rerun <first job id>`).
"""
import base64
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
BID = 'b4c2f1b83a40'
REV = 'ebd048c8ffbea5c4932ebcaf4ac1b43a0388695d'
CAND = 'dspark-favec-fleet-rows.patch'
CAND_SHA = '240a88ef037ee742dc1b7771a1421d0bc6b46b22124229f38bc4d173dfcbfec2'
PATCHES = 'dspark-devtokens.patch dspark-devtokens-default.patch dspark-nologits.patch dspark-nologits-default.patch ' + CAND
M5_ARMS = 'defaults:;table:GGML_METAL_FA_VEC_CFG=1,4;alt:GGML_METAL_FA_VEC_CFG=4,4'
ARMS = {'m5pro-a': M5_ARMS, 'm5pro-b': M5_ARMS, 'm6b': 'defaults:;table:GGML_METAL_FA_VEC_CFG=1,1;alt:GGML_METAL_FA_VEC_CFG=4,4'}
TABLE = {'m5pro-a': (1, 4), 'm5pro-b': (1, 4), 'm6b': (1, 1)}       # the table arm's configuration per device
ALT = (4, 4)
NODES = {'m5pro-a': 'macmini-g2hg9f', 'm5pro-b': 'macmini-hk732f', 'm6b': 'macmini-2x4jx1'}
HW = {'m5pro-a': 'M5Pro-48GB', 'm5pro-b': 'M5Pro-48GB', 'm6b': 'M6-24GB'}
LOCAL_RUN = {'m5pro-a': 1, 'm5pro-b': 1, 'm6b': 2}                  # the local run whose arms are the device's arms
IDS_SHA = '280359ac9279c7e0'
DRAFT = 55
NEW_PROOF = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|FA_VEC_CFG|FA_VEC_PICK' \"$f\" | sort -u | head -24"
REC = os.path.join(ROOT, 'recovery-src/r29-favec-submit.json')
IDS = os.path.join(ROOT, 'recovery-src/job-ids-from-page.json')
LINE = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$', re.M)          # `jy submit` prints the id and the status on two lines
STATUS = re.compile(r'^status\s+(\w+)\s*$', re.M)
DEVS = ['m5pro-a', 'm5pro-b', 'm6b']
RUNS = {'old-d7': 'old', 'new-defaults-d7': 'defaults', 'new-table-d7': 'table', 'new-alt-d7': 'alt',
        'warmup-defaults': 'defaults', 'warmup-table': 'table', 'warmup-alt': 'alt'}


def check_spec(dev, s, tar_bytes):
    env = s['runtime']['env']
    cmd = s['runtime']['command']
    assert s['name'] == 'skippy-inkling2-ab15-fleet-r29-favec-%s-%s' % (dev, BID), (dev, s['name'])
    assert s['runtime']['workspace']['repos'][0]['rev'] == REV, dev
    assert env['JIANYANG_COMMIT'] == REV, dev
    assert env['INKLING2_PATCHES'] == PATCHES, dev
    assert len(env['INKLING2_PATCHES'].split()) == 5, dev
    assert env['INKLING2_NEW_ENV'] == ARMS[dev], dev
    assert env['INKLING2_CANDIDATE'] == 'fleet-r29-favec-%s' % dev, dev
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096', dev
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 11)) and all(v for _, v in chunks), dev
    fl = s['runtime']['flags']
    assert fl['bundle_digest'] == BID and fl['candidate'] == 'fleet-r29-favec-%s' % dev and fl['node_hw'] == HW[dev], dev
    assert s['target']['nodes'] == [NODES[dev]], dev
    assert s['budget']['max_duration_s'] == 14400, dev
    assert cmd.count(NEW_PROOF) == 1, dev                                    # the command is one string of lines
    assert len(re.findall(r'^echo "ab rc=', cmd, re.M)) == 1, dev
    assert len(re.findall(r'bash "\$WORK/run_ab_m5pro15\.sh"', cmd)) == 1, dev
    dec = base64.b64decode(''.join(v for _, v in chunks))
    assert dec == tar_bytes, (dev, 'the spec does not carry the bundle tar')
    tf = tarfile.open(fileobj=io.BytesIO(dec))
    assert tf.getnames().count(CAND) == 1, dev
    assert hashlib.sha256(tf.extractfile(CAND).read()).hexdigest() == CAND_SHA, dev
    return len(chunks)


def local_gate(dev):
    """The registered gate, re-read from the outputs of the local run (never from its truncated log lines alone)."""
    run = LOCAL_RUN[dev]
    log = open(os.path.join(ROOT, 'r29-local/correctness%d.log' % run), errors='replace').read()
    assert 'harness rc=0' in log and 'candidate binaries differ from the fixed stack' in log, (dev, 'the local run did not finish cleanly')
    assert ('\nr29-local: arms %s\n' % ARMS[dev]) in log, (dev, 'the local run used other arms than the spec')
    out = os.path.join(ROOT, 'r29-local/out%d' % run)
    files = sorted(f for f in os.listdir(out) if f.startswith('result-') and f.endswith('.json'))
    assert sorted(f[len('result-'):-len('.json')] for f in files) == sorted(RUNS), (dev, files)
    proof = {}
    for f in files:
        tag = f[len('result-'):-len('.json')]
        ls = [l for l in open(os.path.join(out, f), errors='replace').read().split('\n') if l.startswith('INKLING2_RESULT ')]
        assert len(ls) >= 1, (dev, tag)
        d = json.loads(ls[-1][len('INKLING2_RESULT '):])
        assert d['tag'] == tag and sorted(set(d['ids_sha'])) == [IDS_SHA], (dev, tag, d.get('ids_sha'))
        assert d['draft_n'] == DRAFT and d['draft_n_accepted'] == DRAFT, (dev, tag, d.get('draft_n'), d.get('draft_n_accepted'))
        srv = os.path.join(out, 'server-%s.log' % tag)
        proof[tag] = sorted(set(re.findall(r'^(?:FA_VEC_CFG|FA_VEC_PICK) [^\n]*$', open(srv, errors='replace').read(), re.M)))
    t = TABLE[dev]
    key = 'FA_VEC_PICK fam=10 type=q4_0 dk=128 dv=128 kvb=2 qb=4 q=%d ne=%d src=%s'
    # the switch never acts in a defaults run; the new table row acts at the fleet point
    assert key % (2, 4, 'row') in proof['new-defaults-d7'] and not any(l.startswith('FA_VEC_CFG') for l in proof['new-defaults-d7']), (dev, proof['new-defaults-d7'])
    for tags, cfg in ((('new-table-d7', 'warmup-table'), t), (('new-alt-d7', 'warmup-alt'), ALT)):
        for tag in tags:
            assert 'FA_VEC_CFG q=%d ne=%d' % cfg in proof[tag] and key % (cfg[0], cfg[1], 'switch') in proof[tag], (dev, tag, proof[tag])
    for tag in ('old-d7',):
        assert not proof[tag], (dev, tag, proof[tag])
    return run, {tag: (len(d['ids_sha']), d['draft_n'], d['draft_n_accepted']) for tag, d in
                 ((f[len('result-'):-len('.json')], json.loads([l for l in open(os.path.join(out, f), errors='replace').read().split('\n') if l.startswith('INKLING2_RESULT ')][-1][len('INKLING2_RESULT '):])) for f in files)}


def main():
    write = '--write' in sys.argv
    tar_bytes = open(os.path.join(ROOT, 'recovery-src/bundles/%s/BUNDLE.tar.xz' % BID), 'rb').read()
    specs = {}
    for dev in DEVS:
        s = json.load(open(os.path.join(ROOT, 'recovery-src/specs/r29-favec-%s.json' % dev)))
        n = check_spec(dev, s, tar_bytes)
        run, rec = local_gate(dev)
        specs[dev] = s
        print('%-8s %s | node %s | budget %d | %d chunks | bundle verified | local run %d: ids %s in all %d runs, proof lines OK'
              % (dev, s['name'], s['target']['nodes'][0], s['budget']['max_duration_s'], n, run, IDS_SHA, len(rec)))
    done = {}
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert set(done) <= set(DEVS), done
    todo = [d for d in DEVS if not done.get(d, {}).get('job')]
    if done and (not todo or '--remaining' not in sys.argv):
        print('RECORD EXISTS (%s): %s' % (os.path.basename(REC), ', '.join('%s=%s' % (d, v.get('job')) for d, v in sorted(done.items()))))
        if not todo:
            print('all three are submitted - a re-run is `jy rerun <job id>`, never a second submit')
        else:
            print('%d device(s) have no job; re-run with --write --remaining to submit only those' % len(todo))
        return 0
    if not write:
        print('dry run OK - three specs validate and the local gate holds for each; nothing submitted; re-run with --write')
        return 0
    out = dict(done)
    for dev in todo:
        path = '/tmp/r29-favec-submit-%s.json' % dev
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
            json.dump({'spec': specs[dev]}, f)
        os.chmod(path, 0o600)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        log = '/tmp/r29-favec-submit-%s.log' % dev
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
