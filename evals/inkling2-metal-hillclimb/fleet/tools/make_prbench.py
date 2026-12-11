#!/usr/bin/python3
"""Round 33, the PR table bench: the bundle and the six specs (Part A '## Round 33' of record/FLEET.md).

  arm `old-d7` / `old-d0`          = main: main's llama.cpp pin + main's own patch queue (bin-old);
  arm `new-change-d7` / `new-change-d0` = this change: the same pin + the review branch's queue = main's queue + the fourteen
                        entries the branch adds (bin-new), what scripts/prepare-llama.sh pinned prepares from the checkout.
  d7 = with speculation (the fixed protocol: draft depth 7); d0 = target only, no speculation.
  Four cells per device: main without / with speculation and this change without / with speculation.

usage: make_prbench.py [--write] [--check] [--rev <commit>]
  dry run by default: every check below runs, nothing is written.
  --write  writes the bundle dir and the six specs; refuses to overwrite either.
  --check  re-validates the written bundle and specs against their sources (no write); REV is read from the manifest.
Checks, in order: (1) the round-30 bundle dir is byte-identical to its tar (the collectors, the fixture and the origin harness);
(2) at REV the checkout is main (MAIN_REV) plus the fourteen entries: the patch queue of REV without the fourteen files and their
three series lines - derived by the very Python the harness runs - equals llama_cpp/ of MAIN_REV file for file; the fourteen files'
sha256 are those the harness carries; llama_cpp/upstream.txt and scripts/prepare-llama.sh are main's; the build inputs did not
change since BUILD_BASE; REV is on the review branch; (3) the two prepared tips of the local clone carry the recorded trees;
(4) the registered local gate PASSED in the job's configuration with these files (both trees, the binaries differ, the four arms);
(5) the harness is the gate's, re-derived from the round-30 harness by the anchored transformation (r33-local/gate/make_harness.py);
(6) one spec per node from the round-30 spec of that node: the same command except the candidate, the patch list (empty), the arm
name, the depth-0 switch and the harness name; nothing else differs.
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
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reduce import result_name  # noqa: E402  (the result file name of a job)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')
SYNC = os.path.join(ROOT, 'sync-main')
LLAMA = os.path.join(SYNC, '.deps/llama.cpp')
GATE = os.path.join(ROOT, 'r33-local/gate')
GATE_LOG = os.path.join(GATE, 'correctness.log')
FIXED_MTIME = calendar.timegm(time.strptime('2026-12-10 22:40:00', '%Y-%m-%d %H:%M:%S'))
CHUNK = 11000
BUILD_BASE = '62804a28'                                     # no build input change of the checkout since this commit
BUILD_INPUTS = ['llama_cpp', 'scripts/prepare-llama.sh', 'evals/inkling2-metal-hillclimb/job',
                'evals/inkling2-metal-hillclimb/scripts/bootstrap_tools.sh']
MAIN_REV = '3cd73430190fa969fe1a09414f8072457878ef63'      # the base of the review branch
PIN = '918fe468dbaae80bcdaf975c1b368023f2578ead'
NEW_TIP = '41900c9715eb77ea0f3cce20a910ce61adad1f1c'       # main's pin + the checkout's queue (prepare-llama.sh pinned)
NEW_TREE = '30f38176c332305cfc71163bb3dc57094c3a7b94'
OLD_TIP = '9c7bb40ddd6d69a178b078bd09fc0d14f001e1de'       # main's pin + main's queue
OLD_TREE = '24461faebf6bca11599060534b7c19688c0c3bab'
REF_ID = '280359ac9279c7e0'
ROUND = 'r33-prbench'
OLD_HARNESS = 'run_ab_sync.sh'
NEW_HARNESS = 'run_ab_prbench.sh'
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
ARMS = {'main_d7': 'old-d7', 'main_d0': 'old-d0', 'change_d7': 'new-change-d7', 'change_d0': 'new-change-d0'}   # cell -> record tag prefix
ARM_KEYS = {'main_d7': 'old_d7', 'main_d0': 'old_d0', 'change_d7': 'new_change_d7', 'change_d0': 'new_change_d0'}  # -> collector key
NEW_ENV = 'change:'
FIXED = {'INKLING2_CTX': '4096', 'INKLING2_REPS': '3', 'INKLING2_ARM_REPS': '6',
         'INKLING2_AB_ENV_ONLY': '0', 'INKLING2_SWEEP': '0'}
CHANGED_ENV = ('INKLING2_CANDIDATE', 'INKLING2_PATCHES', 'INKLING2_NEW_ENV', 'INKLING2_AB_D0', 'JIANYANG_COMMIT')
PY_BEGIN = 'python3 - llama_cpp "$MAINQ" <<\'PYQ\' || exit 1'
TREE_NEW = re.compile(r'\] this change: prepared tip ([0-9a-f]{40}), source tree ([0-9a-f]{40}), (\d+) entries on the pin$')
TREE_OLD = re.compile(r'\] main: prepared tip ([0-9a-f]{40}), source tree ([0-9a-f]{40}), (\d+) entries on the pin$')
BIN_DIFFER = 'the binaries differ: bin-old is main\'s build, bin-new is this change\'s build'
BENCH = re.compile(r'\] bench (\S+) \((bin-old|bin-new) depth (\d)')

# device, node - the registered table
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


def queue_python(harness):
    """The Python block the harness runs to derive main's queue (between its here-doc markers)."""
    lines = harness.decode().split('\n')
    a = lines.index(PY_BEGIN)
    b = lines.index('PYQ', a)
    assert lines.count('PYQ') == 1 and lines.count(PY_BEGIN) == 1
    return '\n'.join(lines[a + 1:b]) + '\n'


def harness_digests(harness):
    """{path under llama_cpp/: sha256} of the fourteen entries as the harness carries them."""
    out = {}
    for m in re.finditer(r"^    '(patches/[^']+)': '([0-9a-f]{64})',$", queue_python(harness), re.M):
        out[m.group(1)] = m.group(2)
    assert len(out) == 14, len(out)
    return out


def files_under(root):
    got = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            got[os.path.relpath(p, root)] = sha(open(p, 'rb').read())
    return got


def check_inputs_unchanged(a, b):
    rc = subprocess.run(['git', '-C', SYNC, 'diff', '--quiet', a, b, '--'] + BUILD_INPUTS).returncode
    assert rc == 0, 'the build inputs of the checkout changed between %s and %s' % (a[:8], b[:8])


def gate_facts(log_text):
    """The facts of a run of the harness (the local gate here, a job log in r33_report.py): trees, binaries, per-run binaries."""
    ls = log_text.split('\n')
    f = {'tree_new': None, 'tree_old': None, 'binaries_differ': any(s.endswith(BIN_DIFFER) for s in ls), 'bench': {},
          'fatal': [s for s in ls if 'FATAL' in s]}
    tn = [TREE_NEW.search(s) for s in ls]
    to = [TREE_OLD.search(s) for s in ls]
    f['tree_new'] = [m.groups() for m in tn if m]
    f['tree_old'] = [m.groups() for m in to if m]
    for s in ls:
        m = BENCH.search(s)
        if m:
            f['bench'].setdefault(m.group(1), []).append((m.group(2), m.group(3)))
    return f


def json_block(ls):
    i0, i1 = ls.index('{'), len(ls) - 1 - ls[::-1].index('}')     # the harness's JSON block, indent 1
    assert i0 < i1, 'the JSON block'
    return json.loads('\n'.join(ls[i0:i1 + 1]))


def arms_of(obj):
    """{cell: {tag prefix: [run suffixes]}} and the ids per tag, from the collector's JSON block."""
    stats = obj['stats']
    want = sorted(ARM_KEYS.values())
    assert sorted(stats) == want, ('the collector did not see exactly the four arms', sorted(stats))
    tags = sorted(obj['ids_sha'])
    return stats, tags


# ---------------------------------------------------------------- the inputs
def inputs(rev, harness_only=False):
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

    # (2) at REV the checkout is main plus the fourteen entries
    assert re.fullmatch(r'[0-9a-f]{40}', rev), rev
    subprocess.run(['git', '-C', SYNC, 'merge-base', '--is-ancestor', MAIN_REV, rev], check=True)
    subprocess.run(['git', '-C', SYNC, 'merge-base', '--is-ancestor', rev, 'origin/inkling2-fleet-sync'], check=True)
    names = subprocess.run(['git', '-C', SYNC, 'diff', '--name-status', '--no-renames', MAIN_REV, rev, '--', 'llama_cpp'],
                           check=True, capture_output=True, text=True).stdout.strip().split('\n')
    added = sorted(l.split('\t', 1)[1] for l in names if l.startswith('A\t'))
    other = [l for l in names if not l.startswith('A\t')]
    assert other == ['M\tllama_cpp/patches/model_support/series'], other
    harness = open(os.path.join(GATE, NEW_HARNESS), 'rb').read()
    dig = harness_digests(harness)
    assert sorted('llama_cpp/' + k for k in dig) == added and len(added) == 14, (len(added), len(dig))
    for rel, d in dig.items():
        b = subprocess.run(['git', '-C', SYNC, 'show', '%s:llama_cpp/%s' % (rev, rel)], check=True, capture_output=True).stdout
        assert sha(b) == d, ('the harness carries a stale digest of', rel)
    for p in ('llama_cpp/upstream.txt', 'scripts/prepare-llama.sh'):
        assert git('rev-parse', '%s:%s' % (rev, p), cwd=SYNC) == git('rev-parse', '%s:%s' % (MAIN_REV, p), cwd=SYNC), p
    check_inputs_unchanged(BUILD_BASE, rev)
    tmp = tempfile.mkdtemp(prefix='r33-queue-')
    try:
        os.makedirs(tmp + '/new')
        subprocess.run(['git', '-C', SYNC, 'archive', rev, 'llama_cpp'], check=True, stdout=open(tmp + '/new.tar', 'wb'))
        with tarfile.open(tmp + '/new.tar') as tf:
            tf.extractall(tmp + '/new')
        r = subprocess.run([sys.executable, '-', tmp + '/new/llama_cpp', tmp + '/mainq/llama_cpp'], input=queue_python(harness).encode(),
                           capture_output=True)
        assert r.returncode == 0, r.stderr[-500:]
        got = files_under(tmp + '/mainq/llama_cpp')
        subprocess.run(['git', '-C', SYNC, 'archive', MAIN_REV, 'llama_cpp'], check=True, stdout=open(tmp + '/main.tar', 'wb'))
        with tarfile.open(tmp + '/main.tar') as tf:
            ms = tf.getmembers()
            want = {m.name[len('llama_cpp/'):]: sha(tf.extractfile(m).read()) for m in ms if m.isfile()}
        assert got == want, ('main queue derived by the harness != llama_cpp of main %s' % MAIN_REV[:8],
                             sorted(set(got) ^ set(want))[:5], [k for k in got if k in want and got[k] != want[k]][:5])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('(2) at %s: llama_cpp/ is main %s plus the fourteen entries (%d files, digests as the harness carries them); the queue the '
          'harness derives for main equals llama_cpp/ of main file for file (%d files); pin and prepare script are main\'s; build inputs '
          'unchanged since %s' % (rev[:8], MAIN_REV[:8], len(added), len(want), BUILD_BASE))

    # (3) the two prepared tips of the local clone
    for tip, tree in ((NEW_TIP, NEW_TREE), (OLD_TIP, OLD_TREE)):
        assert git('cat-file', '-t', tip, cwd=LLAMA).strip() == 'commit', tip
        assert git('rev-parse', '%s^{tree}' % tip, cwd=LLAMA).strip() == tree, tip
    print('(3) the prepared tips of the local clone: this change %s -> tree %s; main %s -> tree %s' % (NEW_TIP[:8], NEW_TREE[:12], OLD_TIP[:8], OLD_TREE[:12]))

    # (5) the harness: the gate's file, re-derived from the round-30 harness by the anchored transformation
    assert harness == derive(order, r30), 'the gate\'s harness is not what make_harness.py derives from the round-30 harness'
    subprocess.run(['bash', '-n', os.path.join(GATE, NEW_HARNESS)], check=True)
    assert os.access(os.path.join(GATE, NEW_HARNESS), os.X_OK)
    if harness_only:
        return harness

    # (4) the registered local gate passed in the job's configuration, with these files
    assert os.path.exists(GATE_LOG), 'no gate log'
    gl = open(GATE_LOG, errors='replace').read()
    lines = gl.split('\n')
    m0 = re.match(r'^r33-local-gate: start (\S+) checkout ([0-9a-f]{40}), four arms x 1 repetition, harness %s$' % NEW_HARNESS, lines[0])
    assert m0, lines[0][:200]
    gate_rev = m0.group(2)
    assert lines[-2].startswith('r33-local-gate: harness rc=0 end '), lines[-2][:120]
    assert lines[-1] == ''
    subprocess.run(['git', '-C', SYNC, 'merge-base', '--is-ancestor', gate_rev, rev], check=True)
    check_inputs_unchanged(gate_rev, rev)
    g = gate_facts(gl)
    assert g['tree_new'] == [(NEW_TIP, NEW_TREE, '215')] and g['tree_old'] == [(OLD_TIP, OLD_TREE, '201')], (g['tree_new'], g['tree_old'])
    assert g['binaries_differ'] and not g['fatal'] and 'FATAL' not in gl
    assert sum(1 for s in lines if s.endswith('] done (failed arms: 0)')) == 1
    assert any(s.endswith('] skippy checkout: %s' % gate_rev) for s in lines)
    obj = json_block(lines)
    stats, tags = arms_of(obj)
    assert sorted(tags) == sorted(list(ARMS.values()) + ['warmup-change', 'warmup-change-d0', 'warmup-old', 'warmup-old-d0']), tags
    for t in tags:
        assert obj['ids_sha'][t] and len(obj['ids_sha'][t]) == 1, ('ids of', t)
        assert obj['reps_per_run'][t] == 1, ('the gate runs one repetition per run', t)
    for cell, pre in ARMS.items():
        assert obj['ids_sha'][pre] == [REF_ID] if cell.endswith('d7') else len(obj['ids_sha'][pre]) == 1, (cell, obj['ids_sha'][pre])
        assert stats[ARM_KEYS[cell]]['n'] == 1 and len(g['bench'][pre]) == 1, cell
    want_bin = {'main_d7': ('bin-old', '7'), 'main_d0': ('bin-old', '0'), 'change_d7': ('bin-new', '7'), 'change_d0': ('bin-new', '0')}
    for cell, pre in ARMS.items():
        assert g['bench'][pre] == [want_bin[cell]], (cell, g['bench'][pre])
    for pre, wb in (('warmup-change', ('bin-new', '7')), ('warmup-change-d0', ('bin-new', '0')), ('warmup-old', ('bin-old', '7')), ('warmup-old-d0', ('bin-old', '0'))):
        assert g['bench'][pre] == [wb], (pre, g['bench'][pre])
    same_d0 = obj['ids_sha']['new-change-d0'] == obj['ids_sha']['old-d0']
    print('(4) the registered local gate passed in the job\'s configuration (checkout %s): both trees, the binaries differ, the four arms '
          'on their binary and depth, one repetition per run, the reference ids in both depth-7 arms, failed arms 0, rc=0; the depth-0 '
          'output is %s' % (gate_rev[:8], 'the same for both binaries' if same_d0 else 'NOT the same for the two binaries'))
    print('(5) the harness is the gate\'s: the round-30 harness + the two-tree build section, two build trees, WITH_D0=1, one arm, '
          'the warm-ups (%d lines); bash -n passes' % harness.count(b'\n'))
    return harness


def derive(order, r30):
    """The harness as make_harness.py derives it from the round-30 harness."""
    tmp = tempfile.mkdtemp(prefix='r33-harness-')
    try:
        src, dst = os.path.join(tmp, OLD_HARNESS), os.path.join(tmp, NEW_HARNESS)
        open(src, 'wb').write(r30[OLD_HARNESS][1])
        r = subprocess.run(['/usr/bin/python3', os.path.join(GATE, 'make_harness.py'), src, dst], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-600:]
        return open(dst, 'rb').read()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- the bundle
def build_bundle(order, harness):
    files = [n for n in order if n in EXTRAS]
    assert len(files) == len(EXTRAS) == 5, files
    content = {n: r30n(n) for n in files}
    files.insert(files.index('bench_dspark.py'), NEW_HARNESS)
    content[NEW_HARNESS] = (0o755, harness)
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


def r30n(name):
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        for m in tf.getmembers():
            if m.name == name:
                return (m.mode, tf.extractfile(m).read())
    raise KeyError(name)


# ---------------------------------------------------------------- the specs
def derive_spec(old, dev, node, bid, rev, chunks):
    spec = json.loads(json.dumps(old))
    cand = 'fleet-r33-%s' % dev
    assert spec['target']['nodes'] == [node], (dev, spec['target'])
    old_lines = spec['runtime']['command'].split('\n')
    assert not any(l.startswith('export BUNDLE_') for l in old_lines), dev
    exports = dict(l[len('export '):].split('=', 1) for l in old_lines if l.startswith('export INKLING2_'))
    for k, v in FIXED.items():
        assert exports.get(k) == '"%s"' % v, (dev, k, exports.get(k))
    assert exports.get('INKLING2_AB_D0') == '"0"' and exports.get('INKLING2_OLD_ENV') == '""', (dev, exports.get('INKLING2_AB_D0'))
    assert 'export INKLING2_DEPTH_SWEEP' not in old_lines and 'export INKLING2_BASE_PATCHES' not in old_lines, dev
    new_lines = []
    for l in old_lines:
        if l.startswith('export INKLING2_CANDIDATE='):
            new_lines.append('export INKLING2_CANDIDATE="%s"' % cand)
        elif l.startswith('export INKLING2_PATCHES='):
            new_lines.append('export INKLING2_PATCHES=""')
        elif l.startswith('export INKLING2_NEW_ENV='):
            new_lines.append('export INKLING2_NEW_ENV="%s"' % NEW_ENV)
        elif l == 'export INKLING2_AB_D0="0"':
            new_lines.append('export INKLING2_AB_D0="1"')
        elif l == 'bash "$WORK/%s"' % OLD_HARNESS:
            new_lines.append('bash "$WORK/%s"' % NEW_HARNESS)
        else:
            new_lines.append(l)
    spec['runtime']['command'] = '\n'.join(new_lines)
    spec['name'] = 'skippy-inkling2-ab15-fleet-%s-%s-%s' % (ROUND, dev, bid)
    env = spec['runtime']['env']
    for k in [k for k in list(env) if k.startswith('BUNDLE_')]:
        del env[k]
    env.update({'INKLING2_CANDIDATE': cand, 'INKLING2_PATCHES': '', 'INKLING2_NEW_ENV': NEW_ENV, 'INKLING2_AB_D0': '1', 'JIANYANG_COMMIT': rev})
    for i, ch in enumerate(chunks, 1):
        env['BUNDLE_%d' % i] = ch
    spec['runtime']['flags']['candidate'] = cand
    spec['runtime']['flags']['bundle_digest'] = bid
    assert spec['runtime']['flags']['ref'] == 'branch:inkling2-dspark-parity', (dev, spec['runtime']['flags']['ref'])
    spec['runtime']['flags']['ref'] = 'branch:inkling2-fleet-sync'
    assert spec['budget']['max_duration_s'] >= 14400 and spec['budget']['max_usd'] == 0, (dev, spec['budget'])
    assert spec['runtime']['workspace']['repos'][0]['url'] == 'https://github.com/Mesh-LLM/skippy.git'
    spec['runtime']['workspace']['repos'][0]['rev'] = rev
    assert spec['runtime']['command'].count('read_bundle.sh') == 1
    assert result_name({'name': spec['name'], 'rerun_of': None}) == 'fleet-r33-%s.json' % dev, (dev, 'the result file name')
    return spec


def validate_spec(new, old, dev, node, bid, rev):
    """The registration's check (6): the same spec except the named differences. Raises AssertionError on anything else."""
    cand = 'fleet-r33-%s' % dev
    assert new['name'] == 'skippy-inkling2-ab15-fleet-%s-%s-%s' % (ROUND, dev, bid), (dev, 'name')
    assert sorted(new) == sorted(old), (dev, 'top-level keys')
    for k in old:
        if k not in ('name', 'runtime'):
            assert new[k] == old[k], (dev, k)
    assert sorted(new['runtime']) == sorted(old['runtime']), (dev, 'runtime keys')
    for k in old['runtime']:
        if k not in ('command', 'env', 'flags', 'workspace'):
            assert new['runtime'][k] == old['runtime'][k], (dev, 'runtime.' + k)
    assert sorted(new['runtime']['flags']) == sorted(old['runtime']['flags']), (dev, 'flags keys')
    for k in old['runtime']['flags']:
        if k not in ('candidate', 'bundle_digest', 'ref'):
            assert new['runtime']['flags'][k] == old['runtime']['flags'][k], (dev, 'flags.' + k)
    assert new['runtime']['flags']['candidate'] == cand and new['runtime']['flags']['bundle_digest'] == bid
    assert new['runtime']['flags']['ref'] == 'branch:inkling2-fleet-sync'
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
    # the command: line by line, the same length, the named lines replaced
    a, b = old['runtime']['command'].split('\n'), new['runtime']['command'].split('\n')
    assert len(b) == len(a), (dev, 'command length', len(a), len(b))
    allowed = {'candidate': 0, 'patches': 0, 'new_env': 0, 'd0': 0, 'harness': 0}
    for l, m in zip(a, b):
        if l == m:
            continue
        if l.startswith('export INKLING2_CANDIDATE=') and m == 'export INKLING2_CANDIDATE="%s"' % cand:
            allowed['candidate'] += 1
        elif l.startswith('export INKLING2_PATCHES=') and m == 'export INKLING2_PATCHES=""':
            allowed['patches'] += 1
        elif l == 'export INKLING2_NEW_ENV="sync:"' and m == 'export INKLING2_NEW_ENV="%s"' % NEW_ENV:
            allowed['new_env'] += 1
        elif l == 'export INKLING2_AB_D0="0"' and m == 'export INKLING2_AB_D0="1"':
            allowed['d0'] += 1
        elif l == 'bash "$WORK/%s"' % OLD_HARNESS and m == 'bash "$WORK/%s"' % NEW_HARNESS:
            allowed['harness'] += 1
        else:
            raise AssertionError((dev, 'a command line differs that may not', l[:60], m[:60]))
    assert all(v == 1 for v in allowed.values()), (dev, allowed)
    # the environment: the same keys, the named values only, the new chunks
    oe, ne = old['runtime']['env'], new['runtime']['env']
    strip = lambda e: {k: v for k, v in e.items() if not k.startswith('BUNDLE_')}
    oe, ne = strip(oe), strip(ne)
    assert sorted(ne) == sorted(oe), (dev, 'env keys')
    changed = [k for k in oe if oe[k] != ne[k]]
    assert sorted(changed) == sorted(CHANGED_ENV), (dev, 'env values that differ', changed)
    want = {'INKLING2_CANDIDATE': cand, 'INKLING2_PATCHES': '', 'INKLING2_NEW_ENV': NEW_ENV, 'INKLING2_AB_D0': '1', 'JIANYANG_COMMIT': rev}
    for k, v in want.items():
        assert ne[k] == v, (dev, 'env ' + k)
    assert ne['INKLING2_OLD_ENV'] == '' and ne['INKLING2_ARM_REPS'] == '6' and ne['INKLING2_REPS'] == '3'
    nb = sorted((int(k[7:]), v) for k, v in new['runtime']['env'].items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in nb] == list(range(1, len(nb) + 1)) and all(v for _, v in nb), (dev, 'chunks')
    assert not any(k.startswith('BUNDLE_') for k in oe), (dev, 'the round-30 spec carries its chunks elsewhere')
    assert new['target']['nodes'] == [node]
    return {'changed_env_values': sorted(changed), 'chunks': len(nb)}


def main():
    write = '--write' in sys.argv
    check = '--check' in sys.argv
    rev = None
    if '--rev' in sys.argv:
        rev = sys.argv[sys.argv.index('--rev') + 1]
    bid0 = None
    if check:   # the revision and the bundle id are read from the manifest that was written, never from the checkout's current tip
        import glob
        ms = [q for q in glob.glob(os.path.join(ROOT, 'recovery-src/bundles/*/MANIFEST.json')) if json.load(open(q)).get('round') == ROUND]
        assert len(ms) == 1, 'expected exactly one round-33 manifest, found %d' % len(ms)
        man0 = json.load(open(ms[0]))
        rev, bid0 = man0['rev'], man0['bundle']
    if rev is None:
        rev = git('rev-parse', 'HEAD', cwd=SYNC).strip()
    harness = inputs(rev)
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        order = [m.name for m in tf.getmembers()]
    files, content, tar_bytes, bid, chunks = build_bundle(order, harness)
    assert bid0 in (None, bid), ('the rebuilt bundle id differs from the manifest', bid0, bid)
    b64 = base64.b64encode(tar_bytes).decode('ascii')     # fixed before anything is written
    assert [b64[i:i + CHUNK] for i in range(0, len(b64), CHUNK)] == chunks, 'the chunks are not the base64 of the tar'
    specs, report = {}, {}
    for dev, node in DEVS:
        old = load_spec(dev)
        specs[dev] = derive_spec(old, dev, node, bid, rev, chunks)
        report[dev] = validate_spec(specs[dev], old, dev, node, bid, rev)
    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    spaths = {dev: os.path.join(ROOT, 'recovery-src/specs/%s-%s.json' % (ROUND, dev)) for dev, _ in DEVS}
    if check:
        assert os.path.isdir(bdir) and all(os.path.exists(p) for p in spaths.values()), 'nothing to check: the bundle or a spec is missing'
        assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
        for n in files:
            assert open(os.path.join(bdir, n), 'rb').read() == content[n][1], n
        for dev, p in spaths.items():
            s = json.load(open(p))
            validate_spec(s, load_spec(dev), dev, dict(DEVS)[dev], bid, rev)
            assert stat600(p)
        print('CHECK OK - the bundle dir equals the rebuilt tar and the six specs re-validate')
        return 0
    for dev, _ in DEVS:
        r = report[dev]
        print('spec %-8s %s' % (dev, specs[dev]['name']))
        print('             node %s | 5 command lines changed, env values changed %s | %d chunks' % (
            dict(DEVS)[dev], ', '.join(r['changed_env_values']), r['chunks']))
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
    manifest = {
        'bundle': bid, 'round': ROUND, 'job': None, 'job_name': None, 'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': sha(b64.encode()), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': sha(tar_bytes), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'rev': rev, 'main_rev': MAIN_REV, 'build_inputs_unchanged_since': BUILD_BASE,
        'arms': {cell: {'tag_prefix': ARMS[cell], 'key': ARM_KEYS[cell],
                        'binary': 'bin-old' if cell.startswith('main') else 'bin-new', 'depth': cell[-1]} for cell in ARMS},
        'prepared': {'this_change': {'tip': NEW_TIP, 'tree': NEW_TREE}, 'main': {'tip': OLD_TIP, 'tree': OLD_TREE}},
        'upstream_pin': PIN,
        'queue_entries_of_this_change': {'llama_cpp/' + k: v for k, v in harness_digests(harness).items()},
        'harness': {NEW_HARNESS: sha(harness)},
        'local_gate': {'log': 'r33-local/gate/correctness.log', 'sha256': sha(open(GATE_LOG, 'rb').read()),
                       'derivation': 'r33-local/gate/make_harness.py', 'run': 'r33-local/gate/run.sh'},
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
    print('WROTE bundle %s (%d files + BUNDLE.tar.xz + MANIFEST.json) and 6 specs (mode 600)' % (bid, len(files)))
    return 0


def stat600(p):
    import stat
    return stat.S_IMODE(os.stat(p).st_mode) == 0o600


if __name__ == '__main__':
    sys.exit(main())
