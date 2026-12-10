#!/usr/bin/python3
"""submit_prbench.py - submit the six round-33 specs (the PR table bench), once each.

usage: submit_prbench.py [--write [--remaining]]
       submit_prbench.py --selftest
Dry run by default: runs `tools/make_prbench.py --check` (the bundle directory equals its rebuilt tar and the six written specs are the
round-30 spec of each node plus the registered differences only), then checks the facts of each spec against the written manifest (name,
node, revision, the empty patch list, the arm, the candidate, the depth-0 switch, the chunks = the base64 of BUNDLE.tar.xz, the bundle
digest) and prints one line per device. No spec content is printed.
--write submits each spec once with `jy submit <file>` (the file is {"spec": ...}; a bare dict fails the lab's validation), parses only
the two lines `jy submit` prints (`job  <id>`, then `status  <state>`), records them in recovery-src/r33-submit.json (mode 600) and
appends the ids to recovery-src/job-ids-from-page.json. Stops at the first failure.
Two guards against a second submit of one spec (never submit a job twice; a re-run is `jy rerun <first job id>`):
  - the tool refuses to run once the record carries a job for a device; for the devices without one it needs --remaining;
  - a submit whose output carries no job line is recorded as an attempt WITHOUT an id (SUBMIT_UNPARSED or SUBMIT_FAILED): the lab may
    have created that job. The tool then submits nothing more, for any device, until the real id is written into the record by hand
    (the job is found by its unique name) or the entry is removed by hand after the lab showed no such job.
Modelled on tools/submit_r31.py (its guards and its self-test are kept).
"""
import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
sys.path.insert(0, ROOT + '/tools')
import make_prbench  # noqa: E402  (constants: DEVS, CHUNK, ROUND, NEW_ENV)

DEVS = [d for d, _ in make_prbench.DEVS]                  # the registered table's order
REC = os.path.join(ROOT, 'recovery-src/r33-submit.json')
IDS = os.path.join(ROOT, 'recovery-src/job-ids-from-page.json')
LINE = re.compile(r'^job\s+(job_[a-z0-9]+)\s*$', re.M)          # `jy submit` prints the id and the status on two lines
STATUS = re.compile(r'^status\s+(\w+)\s*$', re.M)
JY_PATH = '/opt/homebrew/bin:/usr/local/bin:' + os.path.expanduser('~') + '/.local/bin:' + os.path.expanduser('~') + '.cargo/bin:'
UNRESOLVED = ('the lab may have created this job (the submit printed no job line): find it by its unique name before anything else; '
              'this tool submits nothing more until the real id stands here, or the entry is removed by hand after the lab showed no such job')


def stat600(p):
    return stat.S_IMODE(os.stat(p).st_mode) == 0o600


def parse(txt):
    return LINE.search(txt), STATUS.search(txt)


def manifest():
    """The one round-33 manifest: the bundle id, the revision and the bundle dir. Nothing else is read from the record."""
    import glob
    ms = [q for q in glob.glob(os.path.join(ROOT, 'recovery-src/bundles/*/MANIFEST.json')) if json.load(open(q)).get('round') == make_prbench.ROUND]
    assert len(ms) == 1, 'expected exactly one round-33 manifest, found %d' % len(ms)
    man = json.load(open(ms[0]))
    return man, os.path.dirname(ms[0])


def load():
    """The six written specs, each checked against the written bundle. Nothing of a spec leaves this function."""
    man, bdir = manifest()
    bid, rev = man['bundle'], man['rev']
    assert re.fullmatch(r'[0-9a-f]{12}', bid) and re.fullmatch(r'[0-9a-f]{40}', rev), (bid, rev)
    assert man['harness'] == {make_prbench.NEW_HARNESS: hashlib.sha256(open(os.path.join(bdir, make_prbench.NEW_HARNESS), 'rb').read()).hexdigest()}
    b64 = base64.b64encode(open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read()).decode('ascii')
    assert hashlib.sha256(b64.encode()).hexdigest()[:12] == bid == man['digests']['sha256_b64'][:12]
    chunks = [b64[i:i + make_prbench.CHUNK] for i in range(0, len(b64), make_prbench.CHUNK)]
    nodes = dict(make_prbench.DEVS)
    specs = {}
    for dev in DEVS:
        p = os.path.join(ROOT, 'recovery-src/specs/%s-%s.json' % (make_prbench.ROUND, dev))
        assert stat600(p), (dev, 'the spec file is not mode 600')
        s = json.load(open(p))
        assert isinstance(s, dict) and 'spec' not in s, (dev, 'the spec must be a bare dict')
        env = s['runtime']['env']
        assert s['name'] == 'skippy-inkling2-ab15-fleet-%s-%s-%s' % (make_prbench.ROUND, dev, bid), (dev, 'name')
        assert s['target']['nodes'] == [nodes[dev]] and s['target']['num_nodes'] == 1 and s['target']['spot'] is False, (dev, 'target')
        assert s['target']['executor'] == 'lab' and s['retries'] == 0, (dev, 'executor or retries')
        assert s['runtime']['workspace']['repos'][0]['rev'] == rev and env['JIANYANG_COMMIT'] == rev, (dev, 'revision')
        assert env['INKLING2_PATCHES'] == '' and 'INKLING2_BASE_PATCHES' not in env, (dev, 'the patch lists must be empty')
        assert env['INKLING2_NEW_ENV'] == make_prbench.NEW_ENV and env['INKLING2_OLD_ENV'] == '', (dev, 'arms')
        assert env['INKLING2_CANDIDATE'] == 'fleet-r33-%s' % dev == s['runtime']['flags']['candidate'], (dev, 'candidate')
        assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096', (dev, 'the fixed protocol')
        assert env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_AB_D0'] == '1' and env['INKLING2_SWEEP'] == '0', (dev, 'knobs')
        assert sorted(k for k in env if k.startswith('BUNDLE_')) == sorted('BUNDLE_%d' % i for i in range(1, len(chunks) + 1)), (dev, 'chunk keys')
        assert [env['BUNDLE_%d' % i] for i in range(1, len(chunks) + 1)] == chunks, (dev, 'the chunks are not the base64 of BUNDLE.tar.xz')
        assert s['runtime']['flags']['bundle_digest'] == bid, (dev, 'bundle digest')
        assert s['runtime']['command'].count('bash "$WORK/%s"' % make_prbench.NEW_HARNESS) == 1 and 'run_ab_sync.sh' not in s['runtime']['command'], (dev, 'harness')
        assert not any(l.startswith('export BUNDLE_') for l in s['runtime']['command'].split('\n')), (dev, 'chunks in the command')
        specs[dev] = s
    return specs, len(chunks), rev


def check_tool():
    """tools/make_prbench.py --check: the bundle directory equals its rebuilt tar and the six specs re-validate."""
    r = subprocess.run(['/usr/bin/python3', os.path.join(ROOT, 'tools/make_prbench.py'), '--check'],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0 and 'CHECK OK' in r.stdout, 'make_prbench.py --check failed (rc %s): %s' % (r.returncode, r.stdout[-800:])


def submit_one(dev, spec, executable, tag):
    """One `submit` of one spec; returns (rc, the output text). The file handed over is {"spec": ...}, mode 600, in /tmp."""
    path = '/tmp/%s-submit-%s.json' % (tag, dev)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        json.dump({'spec': spec}, f)
    os.chmod(path, 0o600)
    assert stat600(path)
    log = '/tmp/%s-submit-%s.log' % (tag, dev)
    with open(log, 'w') as lf:
        os.chmod(log, 0o600)
        r = subprocess.run([executable, 'submit', path], stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PATH=JY_PATH + os.environ.get('PATH', '')))
    return r.returncode, open(log, errors='replace').read()


def main(argv=None, executable='jy', tag='r33'):
    argv = sys.argv[1:] if argv is None else argv
    write, remaining = '--write' in argv, '--remaining' in argv
    specs, nchunks, rev = load()
    check_tool()
    for dev in DEVS:
        s = specs[dev]
        print('%-8s %s | node %s | rev %s | budget %d s | %d chunks' % (dev, s['name'], s['target']['nodes'][0], rev[:8], s['budget']['max_duration_s'], nchunks))
    done = {}
    if os.path.exists(REC):
        done = json.load(open(REC))
        assert set(done) <= set(DEVS), sorted(done)
    attempted = [d for d, v in sorted(done.items()) if not v.get('job')]
    todo = [d for d in DEVS if not done.get(d, {}).get('job')]
    if attempted:
        print('UNRESOLVED SUBMIT on %s: %s' % (', '.join(attempted), UNRESOLVED))
        print('nothing submitted; the record is %s' % REC)
        return 3
    if done and (not todo or not remaining):
        print('RECORD EXISTS (%s): %s' % (os.path.basename(REC), ', '.join('%s=%s' % (d, v.get('job')) for d, v in sorted(done.items()))))
        if not todo:
            print('all six are submitted - a re-run is `jy rerun <first job id>`, never a second submit')
        else:
            print('%d device(s) have no job; re-run with --write --remaining to submit only those' % len(todo))
        return 0
    if not write:
        print('dry run OK - the six specs validate; nothing submitted; re-run with --write')
        return 0
    out = dict(done)
    for dev in todo:
        rc, txt = submit_one(dev, specs[dev], executable, tag)
        m, st = parse(txt)
        now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        if not m or not st:
            err = re.search(r'(validation_failed|Error[^\n]{0,160})', txt)
            print('%-8s SUBMIT NOT READ rc=%d: %s' % (dev, rc, err.group(1) if err else 'no job line in the output'))
            out[dev] = {'job': None, 'status': 'SUBMIT_UNPARSED' if rc == 0 else 'SUBMIT_FAILED', 'note': UNRESOLVED, 'note_utc': now}
            break   # stop at the first failure: never fire the rest blind
        out[dev] = {'job': m.group(1), 'status': st.group(1), 'note_utc': now}
        print('%-8s %s  status %s' % (dev, m.group(1), st.group(1)))
        if dev != todo[-1]:
            time.sleep(2)
    open(REC, 'w').write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    os.chmod(REC, 0o600)
    assert stat600(REC) and json.load(open(REC)) == out, 'read-back'
    ids = json.load(open(IDS))
    before = len(ids)
    for dev, v in sorted(out.items()):
        if v.get('job') and v['job'] not in ids:
            ids.append(v['job'])
    open(IDS, 'w').write(json.dumps(ids, indent=1) + '\n')
    assert json.load(open(IDS)) == ids
    print('WROTE %s and the id list (%d -> %d ids)' % (os.path.basename(REC), before, len(ids)))
    return 0 if all(v.get('job') for v in out.values()) else 1


def selftest():
    """The parser, the real specs (read-only) and the write path against a FAKE submitter with TEMPORARY record files."""
    global REC, IDS
    ok = True

    def chk(name, cond, detail=None):
        nonlocal ok
        ok = ok and bool(cond)
        print('  %-100s %s' % (name, 'OK' if cond else 'FAIL'))
        if not cond and detail is not None:
            print('    %s' % (detail,))

    def sha(p):
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()

    print('the parser:')
    m, st = parse('job  job_abc123def\nstatus  queued\n')
    chk('the two lines of `jy submit` are parsed (job id, status)', bool(m) and m.group(1) == 'job_abc123def' and bool(st) and st.group(1) == 'queued')
    chk('an id inside another line, a failed validation, an upper-case id: none is read as a job',
        not parse('jobx job_abc123def\n')[0] and not parse('validation_failed: spec.name\n')[0] and not parse('job job_ABC\n')[0]
        and not parse('job  job_abc123def\n')[1])
    print('the real bundle and specs (read-only):')
    try:
        specs, nchunks, rev = load()
        chk('the six written specs validate against the written manifest, the bundle files and the tar (no spec content printed)', sorted(specs) == sorted(DEVS))
    except AssertionError as e:
        specs = None
        chk('the six written specs validate against the written manifest, the bundle files and the tar (no spec content printed)', False, e)
    try:
        check_tool()
        chk('tools/make_prbench.py --check passes on the real bundle and specs', True)
    except AssertionError as e:
        chk('tools/make_prbench.py --check passes on the real bundle and specs', False, e)
    if specs is None:
        print('SELFTEST FAILED')
        return 1
    real = (REC, IDS)
    assert REC.endswith('/recovery-src/r33-submit.json') and IDS.endswith('/recovery-src/job-ids-from-page.json')
    before = {p: sha(p) for p in real if os.path.exists(p)}
    absent = [p for p in real if not os.path.exists(p)]
    tmp = tempfile.mkdtemp(prefix='r33-submit-selftest-')
    fake = tmp + '/jy'      # a fake `jy`: never talks to the lab; counts its calls; prints the two lines, or a failure when FAKE_FAIL is set
    open(fake, 'w').write('#!/bin/sh\n[ "$1" = submit ] || exit 2\necho x >> "%s/calls"\n[ -z "$FAKE_FAIL" ] || { echo "validation_failed: fake"; exit 1; }\n'
                         'echo "job  job_selftest000001"\necho "status  queued"\n' % tmp)
    os.chmod(fake, 0o755)
    calls = tmp + '/calls'
    REC, IDS = tmp + '/r33-submit.json', tmp + '/ids.json'
    os.environ['FAKE_FAIL'] = ''
    try:
        print('the write path, through the fake `jy`, with temporary record files:')
        open(IDS, 'w').write(json.dumps(['job_existing00001']) + '\n')
        rc = main(['--write'], executable=fake, tag='selftest')
        done = json.load(open(REC))
        chk('(a) six submits: one record per device with the id and the status, the id appended once to the list, the record mode 600',
            rc == 0 and sorted(done) == sorted(DEVS) and all(v['job'] == 'job_selftest000001' and v['status'] == 'queued' for v in done.values())
            and json.load(open(IDS)) == ['job_existing00001', 'job_selftest000001'] and stat600(REC) and len(open(calls).read().split()) == 6, (rc, done))
        rec0, ids0 = sha(REC), sha(IDS)
        rc = main(['--write'], executable=fake, tag='selftest')
        chk('(b) a second --write submits nothing: "all six are submitted", the two files unchanged',
            rc == 0 and sha(REC) == rec0 and sha(IDS) == ids0 and len(open(calls).read().split()) == 6, rc)
        rc = main(['--write', '--remaining'], executable=fake, tag='selftest')
        chk('(b) the same with --remaining', rc == 0 and sha(REC) == rec0 and sha(IDS) == ids0 and len(open(calls).read().split()) == 6, rc)
        part = {d: {'job': 'job_done_' + d.replace('-', ''), 'status': 'succeeded', 'note_utc': '2026-12-10T00:00:00Z'} for d in DEVS[:3]}
        open(REC, 'w').write(json.dumps(part, indent=1, sort_keys=True) + '\n')
        p0 = sha(REC)
        rc = main(['--write'], executable=fake, tag='selftest')
        chk('(c) three devices done: --write alone refuses ("re-run with --write --remaining"), the record unchanged',
            rc == 0 and sha(REC) == p0 and len(open(calls).read().split()) == 6, rc)
        rc = main(['--write', '--remaining'], executable=fake, tag='selftest')
        done = json.load(open(REC))
        chk('(c) --write --remaining submits the three without a job, once each; the three done keep their ids',
            rc == 0 and sorted(done) == sorted(DEVS) and all(done[d]['job'] == 'job_done_' + d.replace('-', '') for d in DEVS[:3])
            and all(done[d]['job'] == 'job_selftest000001' for d in DEVS[3:]) and len(open(calls).read().split()) == 9, (rc, done))
        bad = dict(part)
        bad[DEVS[3]] = {'job': None, 'status': 'SUBMIT_UNPARSED', 'note': UNRESOLVED, 'note_utc': '2026-12-10T00:00:00Z'}
        open(REC, 'w').write(json.dumps(bad, indent=1, sort_keys=True) + '\n')
        p0 = sha(REC)
        rc = main(['--write', '--remaining'], executable=fake, tag='selftest')
        chk('(d) an attempt without an id on one device: the tool submits NOTHING for any device (rc 3), the record unchanged',
            rc == 3 and sha(REC) == p0 and len(open(calls).read().split()) == 9, (rc, len(open(calls).read().split())))
        os.remove(REC)
        os.environ['FAKE_FAIL'] = '1'
        rc = main(['--write'], executable=fake, tag='selftest')
        done = json.load(open(REC))
        chk('(e) a submit whose output has no job line: recorded as an attempt without an id, the tool stops there (ONE call), rc 1',
            rc == 1 and list(done) == [DEVS[0]] and done[DEVS[0]]['job'] is None and done[DEVS[0]]['status'] == 'SUBMIT_FAILED'
            and 'submits nothing more' in done[DEVS[0]]['note'] and len(open(calls).read().split()) == 10, (rc, done))
        p0 = sha(REC)
        rc = main(['--write', '--remaining'], executable=fake, tag='selftest')
        chk('(e) and it stays stopped: the next --write --remaining submits nothing (rc 3), the record unchanged',
            rc == 3 and sha(REC) == p0 and len(open(calls).read().split()) == 10, (rc, len(open(calls).read().split())))
        os.environ['FAKE_FAIL'] = ''
    finally:
        REC, IDS = real
        os.environ.pop('FAKE_FAIL', None)
        for p in ['/tmp/selftest-submit-%s.%s' % (d, ext) for d in DEVS for ext in ('json', 'log')]:
            if os.path.exists(p):
                os.remove(p)       # the fake's input and output files (a full copy of a spec each, mode 600; removed here)
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        same = all(sha(p) == h for p, h in before.items()) and all(not os.path.exists(p) for p in absent)
        ok = ok and same
        print('  %-100s %s' % ('the real record and the real id list are untouched (the real `jy` was never called)', 'OK' if same else 'FAIL'))
        print('SELFTEST %s' % ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv[1:]:
        sys.exit(selftest())
    sys.exit(main())
