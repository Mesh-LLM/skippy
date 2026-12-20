#!/usr/bin/python3
"""Round 31, the remaining port: the bundle and the six specs (Part A '## Round 31' of record/FLEET.md).

  reference arm `sync` = the round-30 stack as measured: the checkout's own queue at the pinned revision (main's queue + the
                        fourteen campaign queue entries, applied by scripts/prepare-llama.sh pinned; patched tip 41900c97) +
                        INKLING2_BASE_PATCHES = the fourteen portable patches, byte-identical to bundle e2416e016c21 (tree 07e94090);
  candidate arm `full` = the same tree + INKLING2_PATCHES = the seven fleet patches ported onto it (r31-local/out, branch
                        r31-port; tree 7a8e2fde).
  Harness record names: `old-d7` is the arm `sync`, `new-full-d7` the arm `full` (INKLING2_NEW_ENV "full:").

usage: make_r31.py [--write] [--check] [--rev <commit>]
  dry run by default: every check below runs, nothing is written.
  --write  writes the bundle dir and the six specs; refuses to overwrite either.
  --check  re-validates the written bundle and specs against their sources (no write).
Checks, in order: (1) the round-30 bundle dir is byte-identical to its tar; (2) the fourteen queue entries at REV are
byte-identical to the round-30 bundle's (P2) and the build inputs of the checkout did not change since 62804a28; (3) the
registered local gate PASSED in the job's configuration (r31-local/gate/correctness-repo.log; trees, ids, proof lines) with the
same files; (4) the harness is the gate's, re-derived from the round-30 harness by the anchored transformation; (5) the fourteen
portable patches then the seven ported apply in order on the prepared merged queue in a scratch worktree and give exactly the
trees 07e94090 and 7a8e2fde; (6) one spec per node from the round-30 spec of that node: the same command except the candidate,
the two patch lists, the arm name, the harness name and the proof grep; nothing else differs.
No spec content is printed. The specs hold environment values: they are never copied anywhere but recovery-src/specs (mode 600).
"""
import base64
import calendar
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')
SYNC = os.path.join(ROOT, 'sync-main')
RL = os.path.join(ROOT, 'r31-local/llama')                 # the port workspace (objects shared with the checkout's llama.cpp)
OUT7 = os.path.join(ROOT, 'r31-local/out')
GATE = os.path.join(ROOT, 'r31-local/gate')
GATE_LOG = os.path.join(GATE, 'correctness-repo.log')
FIXED_MTIME = calendar.timegm(time.strptime('2026-12-10 21:40:00', '%Y-%m-%d %H:%M:%S'))
CHUNK = 11000
BUILD_BASE = '62804a28'                                     # no build input change of the checkout since this commit
MERGED_TIP = '41900c9715eb77ea0f3cce20a910ce61adad1f1c'    # main's pin + the checkout's whole queue (prepare-llama.sh pinned at REV)
SYNC_TREE = '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e'
FULL_TREE = '7a8e2fde2a8942cda12ffd70e1fc1b190b41678b'
OLD_HARNESS = 'run_ab_sync.sh'
NEW_HARNESS = 'run_ab_r31.sh'
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
ARMS = 'full:'
PROOF_GREP_OLD = "grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING'"
PROOF_GREP_NEW = "grep -E 'inkling2 widths:|spec draft-dspark: no-logits default active'"
PROOF_1 = 'inkling2 widths:'
PROOF_2 = 'spec draft-dspark: no-logits default active (SKIPPY_DSPARK_NO_LOGITS=0 restores the logits)'
FIXED = {'INKLING2_CTX': '4096', 'INKLING2_REPS': '3', 'INKLING2_ARM_REPS': '6',
         'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_AB_D0': '0', 'INKLING2_SWEEP': '0'}
ALLOWED_ENV = ('INKLING2_CANDIDATE', 'INKLING2_PATCHES', 'INKLING2_BASE_PATCHES', 'INKLING2_NEW_ENV', 'INKLING2_OLD_ENV', 'JIANYANG_COMMIT')

# device, source spec (the round-30 spec of the node), node - the registered table
DEVS = [
    ('m1ultra', 'macstudio-2l0352'),
    ('m2air', 'macbookair-jxgfd4'),
    ('m3ultra', 'macstudio-4f19n3'),
    ('m5pro-a', 'macmini-g2hg9f'),
    ('m5pro-b', 'macmini-hk732f'),
    ('m6b', 'macmini-2x4jx1'),
]


def git(*args, cwd):
    return subprocess.run(['git', '-C', cwd] + list(args), check=True, capture_output=True, text=True).stdout


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_spec(dev):
    """The round-30 spec of a device (a bare dict)."""
    full = json.load(open(os.path.join(ROOT, 'recovery-src/specs/r30-sync-%s.json' % dev)))
    return json.loads(json.dumps(full['spec'] if 'spec' in full else full))


def split_patches(env):
    return env['INKLING2_PATCHES'].split()


# ---------------------------------------------------------------- the inputs
def inputs(rev):
    """Everything the bundle and the specs are built from, with the checks (1) - (5)."""
    # (1) the round-30 bundle dir is byte-identical to its tar
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        r30 = {m.name: (m.mode, tf.extractfile(m).read()) for m in members}
        order = [m.name for m in members]
    for name in r30:
        p = os.path.join(R30, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == r30[name][1], 'round-30 bundle dir != its tar: ' + name
    assert NEW_HARNESS not in r30 and OLD_HARNESS in r30
    print('(1) the round-30 bundle dir is byte-identical to BUNDLE.tar.xz (%d files)' % len(order))

    # (2) the lists: the round-30 list (read from the round-30 specs), the fourteen the checkout's queue carries, the base
    lists = {dev: split_patches(load_spec(dev)['runtime']['env']) for dev, _ in DEVS}
    r30_list = lists['m6b']
    assert len(r30_list) == 28 and all(lists[d] == r30_list for d in lists), 'the six round-30 specs do not carry one list of 28'
    assert all(n in r30 for n in r30_list), 'a name of the round-30 list is not a file of the round-30 bundle'
    top = [l for l in git('ls-tree', '--name-only', rev, 'llama_cpp/patches/', cwd=SYNC).split('\n') if l.endswith('.patch')]
    top = [os.path.basename(l) for l in top]
    ms = [l for l in git('ls-tree', '--name-only', rev, 'llama_cpp/patches/model_support/', cwd=SYNC).split('\n') if l.endswith('.patch')]
    ms = [os.path.basename(l) for l in ms]
    assert len(set(top)) == len(top) and len(set(ms)) == len(ms)
    where = {n: ('llama_cpp/patches/' + n) for n in top}
    where.update({n: ('llama_cpp/patches/model_support/' + n) for n in ms})
    from_q = [n for n in r30_list if n in where]
    base = [n for n in r30_list if n not in where]
    assert len(from_q) == 14 and len(base) == 14, (len(from_q), len(base))
    assert sum(1 for n in from_q if n.startswith('00')) == 14 and all(n.startswith('dspark-') for n in base)
    qsha = {}
    for n in from_q:   # P2: byte-identical to the round-30 bundle's (and so to inkling2-dspark-parity at bc348d14)
        b = subprocess.run(['git', '-C', SYNC, 'show', '%s:%s' % (rev, where[n])], check=True, capture_output=True).stdout
        assert b == r30[n][1], 'the queue entry %s at %s is not byte-identical to the round-30 bundle\'s' % (n, rev[:8])
        qsha[n] = sha(b)
    rc = subprocess.run(['git', '-C', SYNC, 'diff', '--quiet', BUILD_BASE, rev, '--', 'llama_cpp', 'scripts/prepare-llama.sh',
                         'evals/inkling2-metal-hillclimb/job', 'evals/inkling2-metal-hillclimb/scripts/bootstrap_tools.sh']).returncode
    assert rc == 0, 'the build inputs of the checkout changed since %s' % BUILD_BASE
    subprocess.run(['git', '-C', SYNC, 'merge-base', '--is-ancestor', rev, 'origin/inkling2-fleet-sync'], check=True)
    print('(2) at %s the checkout carries the fourteen campaign queue entries byte-identical to round 30 (11 top-level, 3 model_support); '
          'the base is the fourteen portable patches; build inputs unchanged since %s' % (rev[:8], BUILD_BASE))

    seven = [l.strip() for l in open(os.path.join(OUT7, 'R31-PATCHES.txt')).read().split('\n') if l.strip()]
    assert len(seven) == 7 and seven[0] == 'dspark-series.patch' and len(set(seven)) == 7 and not (set(seven) & set(r30_list))
    notes = open(os.path.join(OUT7, 'PORT-NOTES.md')).read()
    ported = {n: open(os.path.join(OUT7, n), 'rb').read() for n in seven}
    for n in seven:
        assert ('%s  out/%s' % (sha(ported[n]), n)) in notes, 'the digest of %s is not in PORT-NOTES.md' % n

    # (3) the registered local gate passed in the job's configuration, with these files
    assert os.path.exists(GATE_LOG), 'no repo-mode gate log'
    gl = open(GATE_LOG, errors='replace').read()
    lines = gl.split('\n')
    assert lines[0].startswith('r31-local-gate[repo]: start ') and lines[0].endswith('checkout ' + rev[:8]), lines[0][:200]
    assert 'base 14 patches, candidate 7 patches, harness %s' % NEW_HARNESS in lines[0]
    assert lines[-2].startswith('r31-local-gate[repo]: harness rc=0 end '), lines[-2][:120]
    assert sum(l.endswith('source tree (base - the OLD build (arm sync)): %s' % SYNC_TREE) for l in lines) == 1, 'the sync tree of the gate'
    assert sum(l.endswith('source tree (base + candidate - the NEW build (arm full)): %s' % FULL_TREE) for l in lines) == 1, 'the full tree of the gate'
    assert sum('candidate binaries differ from the fixed stack' in l for l in lines) == 1, 'binaries of the gate'
    assert any(l.endswith('] done (failed arms: 0)') for l in lines)
    assert not any('FATAL' in l for l in lines)
    i0, i1 = lines.index('{'), len(lines) - 1 - lines[::-1].index('}')     # the harness's JSON block, indent 1
    assert i0 < i1, 'the JSON block of the gate log'
    obj = json.loads('\n'.join(lines[i0:i1 + 1]))
    ids = obj['ids_sha']
    assert ids and sorted(ids) == ['new-full-d7', 'old-d7', 'warmup-full'] and ids['old-d7'] == ids['new-full-d7'] == ids['warmup-full'] \
        and len(ids['old-d7']) == 1 and obj['ids_identical'] is True, 'ids_sha of the gate log'
    for arm in ('old-d7', 'new-full-d7'):
        t = open(os.path.join(GATE, 'out/server-%s.log' % arm), errors='replace').read()
        n1, n2 = t.count(PROOF_1), t.count(PROOF_2)
        assert (n1, n2) == ((0, 0) if arm == 'old-d7' else (1, 1)), ('proof lines of the gate', arm, n1, n2)
    prep = open(os.path.join(GATE, 'out/prepare.log')).read()
    assert ('patched:  %s' % MERGED_TIP) in prep and ('upstream: %s' % '918fe468dbaae80bcdaf975c1b368023f2578ead') in prep
    applied = dict(l.split('  ', 1) for l in open(os.path.join(GATE, 'applied-repo.sha256')).read().strip().split('\n'))
    assert sorted(applied.values()) == sorted(base + seven), 'the gate did not apply exactly the base and the seven'
    assert all(applied[sha(ported[n])] == n for n in seven), 'a ported file differs from the one the gate applied'
    assert all(applied[sha(r30[n][1])] == n for n in base), 'a base file differs from the one the gate applied'
    qfile = dict(reversed(l.split('  ', 1)) for l in open(os.path.join(GATE, 'repo-queue.sha256')).read().strip().split('\n'))
    qfile = {os.path.basename(k): v for k, v in qfile.items()}
    assert qfile == qsha, 'the queue digests of the gate differ from the ones read at REV'
    print('(3) the registered local gate passed in the job\'s configuration at %s: trees %s / %s, one ids value on both arms, '
          'proof lines in the full arm only, failed arms 0, the same %d files' % (rev[:8], SYNC_TREE[:8], FULL_TREE[:8], len(base) + len(seven)))

    # (4) the harness: the gate's file, re-derived from the round-30 harness by the anchored transformation
    tmp = os.path.join(GATE, '.harness-check')
    os.makedirs(tmp, exist_ok=True)
    try:
        src = os.path.join(tmp, OLD_HARNESS)
        dst = os.path.join(tmp, NEW_HARNESS)
        open(src, 'wb').write(r30[OLD_HARNESS][1])
        r = subprocess.run(['/usr/bin/python3', os.path.join(GATE, 'make_harness.py'), src, dst], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-400:]
        harness = open(os.path.join(GATE, NEW_HARNESS), 'rb').read()
        assert open(dst, 'rb').read() == harness, 'the gate\'s harness is not what make_harness.py derives from the round-30 harness'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert os.access(os.path.join(GATE, NEW_HARNESS), os.X_OK)
    print('(4) the harness is the gate\'s: the round-30 harness + INKLING2_BASE_PATCHES before the OLD build + the tree log (%d lines)' % harness.count(b'\n'))

    # (5) a scratch worktree at the prepared merged queue: the base, then the seven, give exactly the two trees
    scratch = os.path.join(GATE, 'replay-scratch')
    subprocess.run(['git', '-C', RL, 'worktree', 'add', '--detach', scratch, MERGED_TIP], check=True, capture_output=True)
    try:
        for n in base:
            p = os.path.join(R30, n)
            subprocess.run(['git', '-C', scratch, 'apply', '--check', p], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', p], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        t1 = git('write-tree', cwd=scratch).strip()
        assert t1 == SYNC_TREE, 'base tree %s != %s' % (t1, SYNC_TREE)
        for n in seven:
            p = os.path.join(OUT7, n)
            subprocess.run(['git', '-C', scratch, 'apply', '--check', p], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', p], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        t2 = git('write-tree', cwd=scratch).strip()
        assert t2 == FULL_TREE, 'full tree %s != %s' % (t2, FULL_TREE)
    finally:
        subprocess.run(['git', '-C', RL, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    print('(5) on the prepared merged queue (%s): + the fourteen portable = %s; + the seven ported = %s' % (MERGED_TIP[:8], t1[:12], t2[:12]))
    return r30, order, base, seven, qsha, harness


# ---------------------------------------------------------------- the bundle
def build_bundle(r30, order, base, seven, harness):
    files = [n for n in order if n in base or n in EXTRAS]
    assert len(files) == len(base) + len(EXTRAS) == 19, files
    content = {n: r30[n] for n in files}
    files.insert(files.index('bench_dspark.py'), NEW_HARNESS)
    content[NEW_HARNESS] = (0o755, harness)
    for n in seven:
        assert n not in content
        files.append(n)
        content[n] = (0o644, open(os.path.join(OUT7, n), 'rb').read())
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', format=tarfile.USTAR_FORMAT) as tf:
        for name in files:
            mode, data = content[name]
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = mode
            ti.mtime = FIXED_MTIME
            ti.uid = 0
            ti.gid = 0
            ti.uname = ''
            ti.gname = ''
            ti.type = tarfile.REGTYPE
            tf.addfile(ti, io.BytesIO(data))
    tar_bytes = buf.getvalue()
    b64 = base64.b64encode(tar_bytes).decode('ascii')
    bid = hashlib.sha256(b64.encode()).hexdigest()[:12]
    chunks = [b64[i:i + CHUNK] for i in range(0, len(b64), CHUNK)]
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:xz') as tf:
        got_names = [m.name for m in tf.getmembers()]
        got = {m.name: (m.mode, tf.extractfile(m).read()) for m in tf.getmembers()}
    assert got_names == files and all(got[n][1] == content[n][1] and got[n][0] == content[n][0] for n in files)
    print('bundle %s: %d files, tar.xz %d B, %d chunks; round-trip verified' % (bid, len(files), len(tar_bytes), len(chunks)))
    return files, content, tar_bytes, bid, chunks


# ---------------------------------------------------------------- the specs
def derive_spec(old, dev, node, bid, rev, chunks, base_str, seven_str):
    spec = json.loads(json.dumps(old))
    cand = 'fleet-r31-full-%s' % dev
    assert spec['target']['nodes'] == [node], (dev, spec['target'])
    old_lines = spec['runtime']['command'].split('\n')
    assert not any(l.startswith('export BUNDLE_') for l in old_lines), dev
    exports = dict(l[len('export '):].split('=', 1) for l in old_lines if l.startswith('export INKLING2_'))
    for k, v in FIXED.items():
        assert exports.get(k) == '"%s"' % v, (dev, k, exports.get(k))
    assert 'export INKLING2_DEPTH_SWEEP' not in old_lines and 'export INKLING2_BASE_PATCHES' not in old_lines, dev
    new_lines = []
    for l in old_lines:
        if l.startswith('export INKLING2_CANDIDATE='):
            new_lines.append('export INKLING2_CANDIDATE="%s"' % cand)
        elif l.startswith('export INKLING2_PATCHES='):
            new_lines.append('export INKLING2_PATCHES="%s"' % seven_str)
            new_lines.append('export INKLING2_BASE_PATCHES="%s"' % base_str)
        elif l.startswith('export INKLING2_NEW_ENV='):
            new_lines.append('export INKLING2_NEW_ENV="%s"' % ARMS)
        elif l.startswith('export INKLING2_OLD_ENV='):
            new_lines.append('export INKLING2_OLD_ENV=""')
        elif l == 'bash "$WORK/%s"' % OLD_HARNESS:
            new_lines.append('bash "$WORK/%s"' % NEW_HARNESS)
        elif PROOF_GREP_OLD in l:
            new_lines.append(l.replace(PROOF_GREP_OLD, PROOF_GREP_NEW))
        else:
            new_lines.append(l)
    spec['runtime']['command'] = '\n'.join(new_lines)
    spec['name'] = 'skippy-inkling2-ab15-fleet-r31-full-%s-%s' % (dev, bid)
    env = spec['runtime']['env']
    for k in [k for k in list(env) if k.startswith('BUNDLE_')]:
        del env[k]
    env.update({'INKLING2_CANDIDATE': cand, 'INKLING2_PATCHES': seven_str, 'INKLING2_BASE_PATCHES': base_str,
                'INKLING2_NEW_ENV': ARMS, 'INKLING2_OLD_ENV': '', 'JIANYANG_COMMIT': rev})
    for i, ch in enumerate(chunks, 1):
        env['BUNDLE_%d' % i] = ch
    spec['runtime']['flags']['candidate'] = cand
    spec['runtime']['flags']['bundle_digest'] = bid
    assert spec['budget']['max_duration_s'] >= 14400, (dev, spec['budget'])
    assert spec['runtime']['workspace']['repos'][0]['url'] == 'https://github.com/Mesh-LLM/skippy.git'
    spec['runtime']['workspace']['repos'][0]['rev'] = rev
    assert spec['runtime']['command'].count('read_bundle.sh') == 1
    return spec


def validate_spec(new, old, dev, node, bid, rev, base, seven):
    """The registration's check (3): the same spec except the named differences. Raises AssertionError on anything else."""
    cand = 'fleet-r31-full-%s' % dev
    assert new['name'] == 'skippy-inkling2-ab15-fleet-r31-full-%s-%s' % (dev, bid), (dev, 'name')
    assert sorted(new) == sorted(old), (dev, 'top-level keys')
    for k in old:
        if k not in ('name', 'runtime'):
            assert new[k] == old[k], (dev, k)
    assert sorted(new['runtime']) == sorted(old['runtime']), (dev, 'runtime keys')
    for k in old['runtime']:
        if k not in ('command', 'env', 'flags', 'workspace'):
            assert new['runtime'][k] == old['runtime'][k], (dev, 'runtime.' + k)
    for k in set(new['runtime']['flags']) | set(old['runtime']['flags']):
        if k not in ('candidate', 'bundle_digest'):
            assert new['runtime']['flags'].get(k) == old['runtime']['flags'].get(k), (dev, 'flags.' + k)
    assert new['runtime']['flags']['candidate'] == cand and new['runtime']['flags']['bundle_digest'] == bid
    ow, nw = old['runtime']['workspace'], new['runtime']['workspace']
    assert sorted(ow) == sorted(nw)
    for k in ow:
        if k != 'repos':
            assert ow[k] == nw[k], (dev, 'workspace.' + k)
    assert len(ow['repos']) == len(nw['repos']) == 1
    for k in ow['repos'][0]:
        if k != 'rev':
            assert ow['repos'][0][k] == nw['repos'][0][k], (dev, 'repos[0].' + k)
    assert nw['repos'][0]['rev'] == rev, (dev, 'rev')
    # the command: line by line, one inserted line, the named lines replaced
    a, b = old['runtime']['command'].split('\n'), new['runtime']['command'].split('\n')
    assert len(b) == len(a) + 1, (dev, 'command length', len(a), len(b))
    allowed = 0
    bi = 0
    for l in a:
        m = b[bi]
        if m.startswith('export INKLING2_BASE_PATCHES='):
            assert m == 'export INKLING2_BASE_PATCHES="%s"' % ' '.join(base), (dev, 'BASE line')
            bi += 1
            m = b[bi]
        if l != m:
            allowed += 1
            ok = ((l.startswith('export INKLING2_CANDIDATE=') and m == 'export INKLING2_CANDIDATE="%s"' % cand)
                  or (l.startswith('export INKLING2_PATCHES=') and m == 'export INKLING2_PATCHES="%s"' % ' '.join(seven))
                  or (l.startswith('export INKLING2_NEW_ENV=') and m == 'export INKLING2_NEW_ENV="%s"' % ARMS)
                  or (l.startswith('export INKLING2_OLD_ENV=') and m == 'export INKLING2_OLD_ENV=""')
                  or (l == 'bash "$WORK/%s"' % OLD_HARNESS and m == 'bash "$WORK/%s"' % NEW_HARNESS)
                  or (PROOF_GREP_OLD in l and m == l.replace(PROOF_GREP_OLD, PROOF_GREP_NEW)))
            assert ok, (dev, 'a command line differs that may not', l[:60], m[:60])
        bi += 1
    assert bi == len(b) and 4 <= allowed <= 6, (dev, allowed)
    # the environment: the same keys plus INKLING2_BASE_PATCHES and the new chunks; the named values only
    oe, ne = old['runtime']['env'], new['runtime']['env']
    strip = lambda e: {k: v for k, v in e.items() if not k.startswith('BUNDLE_')}
    oe, ne = strip(oe), strip(ne)
    assert sorted(ne) == sorted(set(oe) | {'INKLING2_BASE_PATCHES'}), (dev, 'env keys')
    changed = []
    for k in oe:
        if oe[k] != ne[k]:
            changed.append(k)
    assert set(changed) <= set(ALLOWED_ENV), (dev, 'env values that may not differ', changed)
    want = {'INKLING2_CANDIDATE': cand, 'INKLING2_PATCHES': ' '.join(seven), 'INKLING2_BASE_PATCHES': ' '.join(base),
            'INKLING2_NEW_ENV': ARMS, 'INKLING2_OLD_ENV': '', 'JIANYANG_COMMIT': rev}
    for k, v in want.items():
        assert ne[k] == v, (dev, 'env ' + k)
    nb = sorted((int(k[7:]), v) for k, v in new['runtime']['env'].items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in nb] == list(range(1, len(nb) + 1)) and all(v for _, v in nb), (dev, 'chunks')
    assert not any(k.startswith('BUNDLE_') for k in oe), (dev, 'the round-30 spec carries its chunks elsewhere')
    chunks = [v for _, v in nb]
    assert new['target']['nodes'] == [node]
    return {'changed_command_lines': allowed, 'changed_env_values': sorted(changed), 'chunks': len(chunks)}


def main():
    write = '--write' in sys.argv
    check = '--check' in sys.argv
    rev = None
    if '--rev' in sys.argv:
        rev = sys.argv[sys.argv.index('--rev') + 1]
    bid0 = None
    if check:   # the revision and the bundle id are read from the manifest that was written, never from the checkout's current tip
        import glob
        ms = [q for q in glob.glob(os.path.join(ROOT, 'recovery-src/bundles/*/MANIFEST.json')) if json.load(open(q)).get('round') == 'r31-full']
        assert len(ms) == 1, 'expected exactly one round-31 manifest, found %d' % len(ms)
        man0 = json.load(open(ms[0]))
        rev, bid0 = man0['rev'], man0['bundle']
    if rev is None:
        rev = git('rev-parse', 'HEAD', cwd=SYNC).strip()
    assert re.fullmatch(r'[0-9a-f]{40}', rev), rev
    r30, order, base, seven, qsha, harness = inputs(rev)
    files, content, tar_bytes, bid, chunks = build_bundle(r30, order, base, seven, harness)
    assert bid0 in (None, bid), ('the rebuilt bundle id differs from the manifest', bid0, bid)
    b64 = base64.b64encode(tar_bytes).decode('ascii')     # fixed before anything is written (the first --write stopped here)
    assert [b64[i:i + CHUNK] for i in range(0, len(b64), CHUNK)] == chunks, 'the chunks are not the base64 of the tar'
    base_str, seven_str = ' '.join(base), ' '.join(seven)
    specs, report = {}, {}
    for dev, node in DEVS:
        old = load_spec(dev)
        specs[dev] = derive_spec(old, dev, node, bid, rev, chunks, base_str, seven_str)
        report[dev] = validate_spec(specs[dev], old, dev, node, bid, rev, base, seven)
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    spaths = {dev: os.path.join(ROOT, 'recovery-src/specs/r31-full-%s.json' % dev) for dev, _ in DEVS}
    if check:
        assert os.path.isdir(bdir) and all(os.path.exists(p) for p in spaths.values()), 'nothing to check: the bundle or a spec is missing'
        assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
        for n in files:
            assert open(os.path.join(bdir, n), 'rb').read() == content[n][1], n
        for dev, p in spaths.items():
            s = json.load(open(p))
            validate_spec(s, load_spec(dev), dev, dict(DEVS)[dev], bid, rev, base, seven)
            assert stat600(p)
        print('CHECK OK - the bundle dir equals the rebuilt tar and the six specs re-validate')
        return 0
    for dev, _ in DEVS:
        r = report[dev]
        print('spec %-8s %s' % (dev, specs[dev]['name']))
        print('             node %s | %d command lines changed, env values changed %s | %d chunks' % (
            dict(DEVS)[dev], r['changed_command_lines'], ', '.join(r['changed_env_values']) or 'none', r['chunks']))
    if not write:
        print('dry run OK - nothing written; re-run with --write (or --check)')
        return 0
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    for p in spaths.values():
        assert not os.path.exists(p), 'spec already exists: ' + p
    os.makedirs(bdir)
    for n in files:
        p = os.path.join(bdir, n)
        open(p, 'wb').write(content[n][1])
        os.chmod(p, content[n][0])
    open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb').write(tar_bytes)
    for n, src in (('PORT-NOTES.md', os.path.join(OUT7, 'PORT-NOTES.md')), ('R31-PATCHES.txt', os.path.join(OUT7, 'R31-PATCHES.txt'))):
        open(os.path.join(bdir, n), 'wb').write(open(src, 'rb').read())
    manifest = {
        'bundle': bid, 'round': 'r31-full', 'job': None, 'job_name': None, 'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': sha(b64.encode()), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': sha(tar_bytes), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'rev': rev, 'build_inputs_unchanged_since': BUILD_BASE, 'prepared_llama_merged_queue': MERGED_TIP,
        'upstream_pin': '918fe468dbaae80bcdaf975c1b368023f2578ead',
        'base_patches': {n: sha(content[n][1]) for n in base},
        'queue_entries_from_the_checkout': qsha,
        'ported': {n: sha(content[n][1]) for n in seven},
        'ported_branch': 'r31-port', 'sync_tree': SYNC_TREE, 'full_tree': FULL_TREE,
        'harness': {NEW_HARNESS: sha(harness)},
        'local_gate': {'log': 'r31-local/gate/correctness-repo.log', 'sha256': sha(open(GATE_LOG, 'rb').read())},
        'files': files, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1) + '\n')
    for dev, p in spaths.items():
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as f:
            json.dump(specs[dev], f, indent=1, sort_keys=True)
            f.write('\n')
        assert json.load(open(p)) == specs[dev], 'spec read-back'
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    for n in files:
        assert open(os.path.join(bdir, n), 'rb').read() == content[n][1]
    print('WROTE bundle %s (%d files + BUNDLE.tar.xz + MANIFEST.json + PORT-NOTES.md + R31-PATCHES.txt) and 6 specs (mode 600)' % (bid, len(files)))
    return 0


def stat600(p):
    import stat
    return stat.S_IMODE(os.stat(p).st_mode) == 0o600


if __name__ == '__main__':
    sys.exit(main())
