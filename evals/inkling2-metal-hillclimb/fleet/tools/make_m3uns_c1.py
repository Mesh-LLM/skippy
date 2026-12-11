#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c1: the spec of the first job (Part A '## Round 34' of record/FLEET.md).

  arm `old-d7` / `old-d0`             = the baseline: the review branch at REV - main's llama.cpp pin + the branch's queue, which is
                                       main's queue + the fourteen entries (bin-old), what scripts/prepare-llama.sh pinned prepares;
  arm `new-metal-d7` / `new-metal-d0` = the candidate: the same tree + INKLING2_PATCHES in harness order: the fourteen Metal-side
                                       bundle patches of the round-30 arm (bin-new).

usage: make_m3uns_c1.py [--write]
  dry run by default: every check below runs, nothing is written. --write writes the spec; refuses to overwrite it.
Checks, in order: (1) the round-30 bundle dir e2416e016c21 is byte-identical to its tar (34 files), holds the fourteen Metal-side patches and
the round-30 harness (bash -n passes; the depth-0 switch and the depth-0 arms are where the registration reads them); (2) at REV the
checkout is main plus the fourteen entries (make_prbench.inputs: the same checks round 33 ran on the commit it measured; the build
inputs unchanged since then) - so the baseline arm is the tree round 33 measured as 'this change'; (3) the prepared tip of the review
branch + the fourteen Metal-side patches applied in order is exactly the tree rounds 30 and 31 measured at depth 7 (a scratch
worktree of the local clone; removed again); (4) one spec from the round-30 spec of the node: the same command except four export
lines (the candidate, the patch list, the arm name, the depth-0 switch), and the name, five env values, two flags and the revision;
the ten bundle chunks are the round-30 ones (their digest is the bundle id); nothing else differs.
No spec content is printed. The spec holds environment values: it is never copied anywhere but recovery-src/specs (mode 600).
"""
import base64
import hashlib
import json
import os
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_prbench as P  # noqa: E402  (the checks round 33 ran on the commit it measured)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')
BID = 'e2416e016c21'
REV = 'c1d8ffcd8c68c0b7666d958433dae934348e8bd9'          # origin/inkling2-fleet-sync, the head of PR #404
NODE = 'macstudio-4f19n3'
ROUND = 1
CAND = 'm3uns-c%d-m3ultra' % ROUND
NAME = 'skippy-inkling2-%s-%s' % (CAND, BID)
# the fourteen Metal-side bundle patches of the round-30 arm, in harness order (tools/make_sync_bench.py PORTED)
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/r30-sync-m3ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/%s.json' % CAND)
CHANGED_LINES = {('export INKLING2_CANDIDATE=', 'export INKLING2_CANDIDATE="%s"' % CAND),
                 ('export INKLING2_PATCHES=', 'export INKLING2_PATCHES="%s"' % ' '.join(PORTED)),
                 ('export INKLING2_NEW_ENV=', 'export INKLING2_NEW_ENV="metal:"'),
                 ('export INKLING2_AB_D0=', 'export INKLING2_AB_D0="1"')}
CHANGED_PATHS = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.env.INKLING2_PATCHES',
                 'runtime.env.INKLING2_NEW_ENV', 'runtime.env.INKLING2_AB_D0', 'runtime.env.JIANYANG_COMMIT',
                 'runtime.flags.candidate', 'runtime.flags.ref', 'runtime.workspace.repos.0.rev'}


def git(*args, cwd):
    return subprocess.run(['git', '-C', cwd] + list(args), check=True, capture_output=True, text=True).stdout


def flat(x, pre=''):
    """Every leaf of a JSON value: {path: value}; lists are indexed."""
    if isinstance(x, dict):
        o = {}
        for k, v in x.items():
            o.update(flat(v, pre + k + '.'))
        return o
    if isinstance(x, list):
        o = {}
        for i, v in enumerate(x):
            o.update(flat(v, pre + '%d.' % i))
        return o
    return {pre[:-1]: x}


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC

    # (1) the bundle: the dir is its tar; the patches and the harness are in it
    with tarfile.open(os.path.join(R30, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        r30 = {m.name: (m.mode, tf.extractfile(m).read()) for m in members}
    for name in r30:
        p = os.path.join(R30, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == r30[name][1], 'round-30 bundle dir != its tar: ' + name
    assert len(r30) == 34 and all(n in r30 for n in PORTED) and 'run_ab_sync.sh' in r30, len(r30)
    b64 = base64.b64encode(open(os.path.join(R30, 'BUNDLE.tar.xz'), 'rb').read()).decode('ascii')
    assert hashlib.sha256(b64.encode()).hexdigest()[:12] == BID
    h = r30['run_ab_sync.sh'][1].decode()
    anchors = ['WITH_D0="${INKLING2_AB_D0:-0}"', 't="new-d0$r"; [[ -n "$lab" ]] && t="new-$lab-d0$r"',
               'run_bench "$SERVER_NEW" "$t" 0 "${VENVS[$k]}" || FAIL=1', 'run_bench "$SERVER_OLD" "old-d0$r" 0 "$OLD_ENV" || FAIL=1',
               'log "candidate binaries differ from the fixed stack"', 'log "done (failed arms: $FAIL)"']
    assert all(h.count(a) == 1 for a in anchors), [a for a in anchors if h.count(a) != 1]
    subprocess.run(['bash', '-n', os.path.join(R30, 'run_ab_sync.sh')], check=True)
    print('(1) the round-30 bundle %s: dir == tar (34 files), the 14 Metal-side patches and the harness in it, the depth-0 switch and '
          'the depth-0 arms present once each, bash -n passes' % BID)

    # (2) the baseline arm's tree: the checks round 33 ran on the commit it measured, at REV
    P.inputs(REV)
    assert git('rev-parse', 'origin/inkling2-fleet-sync', cwd=P.SYNC).strip() == REV, 'the review branch moved'
    assert git('rev-parse', 'HEAD', cwd=P.SYNC).strip() == REV, 'sync-main is not at REV'
    print('(2) REV %s is the head of the review branch and of sync-main' % REV[:8])

    # (3) the candidate tree: the review branch's prepared tip + the 14 patches, in order
    scratch = os.path.join(P.SYNC, '.deps/m3uns-port-scratch')
    subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'add', '--detach', scratch, P.NEW_TIP], check=True, capture_output=True)
    try:
        for name in PORTED:
            p = os.path.join(R30, name)
            subprocess.run(['git', '-C', scratch, 'apply', '--check', p], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', p], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree = git('write-tree', cwd=scratch).strip()
    finally:
        subprocess.run(['git', '-C', P.LLAMA, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    want = json.load(open(os.path.join(R30, 'MANIFEST.json')))['sync_tree']
    assert tree == want == '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e', ('the candidate tree', tree, want)
    print('(3) prepared tip %s (tree %s) + the 14 Metal-side patches applied in order = tree %s: the tree rounds 30 and 31 measured '
          'as the sync arm at depth 7' % (P.NEW_TIP[:8], P.NEW_TREE[:12], tree[:12]))

    # (4) the spec
    old = json.load(open(SRC_SPEC))
    new = json.loads(json.dumps(old))
    ol = old['runtime']['command'].split('\n')
    nl = list(ol)
    for prefix, line in CHANGED_LINES:
        idx = [i for i, l in enumerate(nl) if l.startswith(prefix)]
        assert len(idx) == 1, (prefix, idx)
        nl[idx[0]] = line
    assert len(nl) == len(ol) and all(a == b for a, b in zip(ol, nl) if not any(b.startswith(p) for p, _ in CHANGED_LINES))
    new['runtime']['command'] = '\n'.join(nl)
    env = new['runtime']['env']
    env.update({'INKLING2_CANDIDATE': CAND, 'INKLING2_PATCHES': ' '.join(PORTED), 'INKLING2_NEW_ENV': 'metal:',
                'INKLING2_AB_D0': '1', 'JIANYANG_COMMIT': REV})
    new['runtime']['flags']['candidate'] = CAND
    new['runtime']['flags']['ref'] = 'branch:inkling2-fleet-sync'
    new['runtime']['workspace']['repos'][0]['rev'] = REV
    new['name'] = NAME
    a, b = flat(old), flat(new)
    assert set(a) == set(b), 'the key sets differ'
    changed = {k for k in a if a[k] != b[k]}
    assert changed == CHANGED_PATHS, sorted(changed ^ CHANGED_PATHS)
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == list(range(1, 11)) and all(v for _, v in chunks), 'bundle chunks'
    assert hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID, 'the chunks are not the bundle'
    assert new['runtime']['flags']['bundle_digest'] == BID and new['target']['nodes'] == [NODE]
    assert new['budget']['max_duration_s'] == 14400 and new['target']['executor'] == 'lab' and new['target']['num_nodes'] == 1
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_SWEEP'] == '0' and env['INKLING2_OLD_ENV'] == ''
    assert new['runtime']['command'].count('read_bundle.sh') == 1 and new['runtime']['command'].count('run_ab_sync.sh') == 1
    print('(4) the spec: the round-30 spec of %s with four export lines, the name, five env values, two flags and the revision '
          'changed (%d leaves); %d chunks = bundle %s; budget %d s' % (NODE, len(changed), len(chunks), BID, new['budget']['max_duration_s']))
    print('    %s -> result file record/results/%s.json' % (NAME, NAME.replace('skippy-inkling2-', '')))
    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return 0
    fd = os.open(OUT_SPEC, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(new, indent=1, sort_keys=True) + '\n')
    assert json.load(open(OUT_SPEC)) == new, 'spec read-back'
    assert (os.stat(OUT_SPEC).st_mode & 0o777) == 0o600
    print('WROTE %s (mode 600)' % os.path.relpath(OUT_SPEC, ROOT))
    return 0


if __name__ == '__main__':
    sys.exit(main())
