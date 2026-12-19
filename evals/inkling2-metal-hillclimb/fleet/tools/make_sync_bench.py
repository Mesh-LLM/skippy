#!/usr/bin/env python3
"""Round 30, the sync bench: the cleanly-porting part of the kept fleet stack on main's pin.

OLD = the repository's own queue at the pinned revision (no bundle patches in the base).
NEW = the same tree + the nine kept patches that apply cleanly on main's llama.cpp pin
      (INKLING2_PATCHES), applied in harness order.

Builds one bundle (harness run_ab_sync.sh + the nine patches + the bench + the collectors +
the archive prompt) from the verified round-27 bundle, validates that the nine patches apply
in order on the prepared main-pinned tree, and derives one spec per lab node from the latest
spec of that node (only the candidate, the patch list, the arms, the harness name, the bundle
chunks, the revision and the name may differ).

Dry run by default; --write refuses to overwrite an existing bundle dir or spec.
"""
import base64
import calendar
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R27 = os.path.join(ROOT, 'recovery-src/bundles/8f4a1385f678')
SYNC = os.path.join(ROOT, 'sync-main')
LLAMA = os.path.join(SYNC, '.deps/llama.cpp')
PREPARED = '9c7bb40ddd6d69a178b078bd09fc0d14f001e1de'   # main's pin + main's queue (prepare-llama.sh pinned)
REV = 'db181d1a983d00b3cb0680820b508252f708c785'          # origin/inkling2-fleet-sync
FIXED_MTIME = calendar.timegm(time.strptime('2026-12-10 10:50:00', '%Y-%m-%d %H:%M:%S'))
CHUNK = 11000
OLD_HARNESS = 'run_ab_m5pro15.sh'
NEW_HARNESS = 'run_ab_sync.sh'
SYNC_PATCHES = os.path.join(SYNC, 'llama_cpp/patches')
# the tree that main + the campaign queue (true order) + the fourteen bundle patches produces, and that
# main + the same entries applied by the harness in order + the bundle patches produces (verified identical)
SYNC_TREE = '07e94090b239eec7285cff5b3bf5d3b8e97a3e1e'
MERGED_TIP = '41900c9715eb77ea0f3cce20a910ce61adad1f1c'   # main's pin + the merged queue (prepare-llama.sh pinned)
# the campaign queue entries of inkling2-dspark-parity (bc348d14) that main lacks, renumbered past main's queue
QUEUE = ['0089-metal-fuse-row-l2-clip-chains.patch', '0090-cmake-stamp-metallib-checksum-into-embed-wrapper.patch',
         '0091-metal-fuse-convolve-residue.patch', '0092-metal-fuse-attention-output-gate.patch',
         '0093-metal-absorb-clip-row-reduction.patch', '0094-metal-fuse-situ-epilogue.patch',
         '0095-metal-fuse-full-situ-activation.patch', '0096-metal-fuse-control-epilogue.patch',
         '0097-metal-fuse-mix-concat-cascade.patch', '0098-metal-mul-mv-id-tuning-knobs.patch',
         '0099-metal-soa-read-path-for-repacked-iq4-nl-experts.patch',
         'model_support/0033-models-batch-inkling2-ctrl-gf.patch',
         'model_support/0034-models-batch-inkling2-attn-projections.patch',
         'model_support/0035-models-repack-inkling2-iq4-nl-experts-for-the-soa-gemv.patch']

# the kept bundle patches that apply on main's tree after the campaign queue entries, in harness order
# (the port test on the campaign queue's own tree: 14 of 21; series, widthlog, slotorder and the drafters wait)
PORTED = ['dspark-opprofile.patch', 'dspark-fusionstats.patch', 'dspark-chunking.patch', 'dspark-unfused.patch',
          'dspark-classrun.patch', 'dspark-fusion3d.patch', 'dspark-widebin.patch', 'dspark-ctltanh.patch',
          'dspark-relbias.patch', 'dspark-mixtail.patch', 'dspark-convstore.patch', 'dspark-iq2kernel-cgoh.patch',
          'dspark-iq2xxs-m1-default.patch', 'dspark-iq2xxs-m2-default.patch']
PATCHES_STR = ' '.join([q.rsplit('/', 1)[-1] for q in QUEUE] + PORTED)
EXTRAS = ['bench_dspark.py', 'timeline_collect.py', 'class_collect.py', 'cmd_collect.py', 'archive.txt']
ARMS = 'sync:'

HEADER = [
    '# Round 30, the sync bench (2026-12-10). OLD = main as it stands at the pinned revision (main\'s llama.cpp pin',
    '# + main\'s own patch queue; no bundle patches in the base). NEW = the same tree + INKLING2_PATCHES in order: the',
    '# fourteen campaign queue entries that main lacks (the eight metal fusions of the Inkling 2 chains, the metallib',
    '# stamp, the MUL_MV_ID tuning knobs, the SoA read path, the three batched inkling2 projections), then the fourteen',
    '# kept fleet bundle patches that apply after them (instrumentation, fusions, the IQ2 expert kernel and its M1/M2',
    '# defaults). The resulting tree equals the merged queue + the bundle patches (tree %s).' % SYNC_TREE,
    '# Derived from run_ab_m5pro15.sh: the 17 base apply_patch lines are removed and the drafter-source build check',
    '# matches the repository\'s own drafter (dspark*.cpp). Protocol, settle, validity and collection are unchanged.',
]

# device, source spec (latest spec of the node), node
DEVS = [
    ('m5pro-a', 'r27-m5pro-a.json', 'macmini-g2hg9f'),
    ('m5pro-b', 'r27-m5pro-b.json', 'macmini-hk732f'),
    ('m1ultra', 'r27-m1ultra.json', 'macstudio-2l0352'),
    ('m2air', 'job_9sw57h37z32qbe7.json', 'macbookair-jxgfd4'),
    ('m3ultra', 'job_vdj5ktnmexy78kh.json', 'macstudio-4f19n3'),
    ('m6b', 'job_j62xavvaf1rnsyt.json', 'macmini-2x4jx1'),
]
FIXED = {'INKLING2_CTX': '4096', 'INKLING2_REPS': '3', 'INKLING2_ARM_REPS': '6', 'INKLING2_AB_ENV_ONLY': '0',
         'INKLING2_AB_D0': '0', 'INKLING2_SWEEP': '0'}


def git(*args, cwd):
    return subprocess.run(['git', '-C', cwd] + list(args), check=True, capture_output=True, text=True).stdout


def main():
    write = '--write' in sys.argv

    # 1. the round-27 bundle dir is byte-identical to its tar
    with tarfile.open(os.path.join(R27, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        r27 = {m.name: (m.mode, tf.extractfile(m).read()) for m in members}
        order = [m.name for m in members]
    for name in r27:
        p = os.path.join(R27, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == r27[name][1], 'r27 dir != tar: ' + name
    assert len(order) == 28, len(order)
    print('r27 bundle dir verified byte-identical to BUNDLE.tar.xz (28 files)')

    # 2. the harness: no base patches, a build check that matches the repository's own drafter
    old_h = r27[OLD_HARNESS][1].decode()
    lines = old_h.split('\n')
    assert lines[0] == '#!/usr/bin/env bash'
    s = lines.index('log "applying the DSpark drafter patch series, the instrumentation and the kept patches (the fixed stack)"')
    e = lines.index('log "building the kept-stack server"')
    base = [l for l in lines[s + 1:e] if l.startswith('apply_patch ')]
    assert len(base) == 17 and all(not l for l in lines[s + 1:e] if not l.startswith('apply_patch ')), 'unexpected lines in the base block'
    body = lines[s + 1:e]
    new_lines = (lines[:1] + HEADER + lines[1:s]
                 + ['log "OLD = the repository\'s own queue at the pinned revision (no bundle patches in the base)"']
                 + body[:-len(base)] + lines[e:])
    new_h = '\n'.join(new_lines)
    check_old = 'grep -q \'inkling2-dspark\' "$OUT/llama-build/src/CMakeFiles/llama.dir/build.make"'
    check_new = 'grep -q \'dspark\' "$OUT/llama-build/src/CMakeFiles/llama.dir/build.make"'
    check_full = [l for l in lines if check_old in l]
    assert len(check_full) == 1
    new_h = new_h.replace(check_old, check_new)
    assert new_h.count(check_old) == 0 and new_h.count(check_new) == 1
    assert 'apply_patch dspark-' not in new_h and new_h.count('apply_patch "$p" "candidate"') == 1
    assert len(new_h.split('\n')) == len(lines) - 17 + len(HEADER)
    assert sorted(set(new_h.split('\n')) - set(lines)) == sorted(set(HEADER) | {check_full[0].replace(check_old, check_new), new_lines[s + len(HEADER)]})
    print('harness: 17 base apply_patch lines removed, drafter build check -> %s, +%d header lines' % (check_new[9:22], len(HEADER)))

    # 3. the campaign entries + the bundle patches apply in order on the prepared main-pinned tree (scratch
    #    worktree) and produce exactly the tree of the merged queue + the bundle (the equivalence asserted above)
    assert git('cat-file', '-t', PREPARED, cwd=LLAMA).strip() == 'commit', 'main-prepared tip missing from the clone'
    scratch = os.path.join(SYNC, '.deps/port-scratch')
    subprocess.run(['git', '-C', LLAMA, 'worktree', 'add', '--detach', scratch, PREPARED], check=True, capture_output=True)
    qbytes = {}
    try:
        for rel in QUEUE:
            p = os.path.join(SYNC_PATCHES, rel)
            qbytes[rel.rsplit('/', 1)[-1]] = open(p, 'rb').read()
            subprocess.run(['git', '-C', scratch, 'apply', '--check', p], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', p], check=True, capture_output=True)
        for name in PORTED:
            subprocess.run(['git', '-C', scratch, 'apply', '--check', os.path.join(R27, name)], check=True, capture_output=True)
            subprocess.run(['git', '-C', scratch, 'apply', os.path.join(R27, name)], check=True, capture_output=True)
        git('add', '-A', cwd=scratch)
        tree = git('write-tree', cwd=scratch).strip()
        assert tree == SYNC_TREE, 'tree %s != the recorded equivalence %s' % (tree, SYNC_TREE)
        changed = [c for c in git('status', '--short', cwd=scratch).split('\n') if c]
    finally:
        subprocess.run(['git', '-C', LLAMA, 'worktree', 'remove', '--force', scratch], check=True, capture_output=True)
    print('the %d campaign entries + %d bundle patches apply in order on %s; tree %s (== merged queue %s + bundle)' %
          (len(QUEUE), len(PORTED), PREPARED[:8], tree[:12], MERGED_TIP[:8]))

    # 4. file set and order: the r27 tar order restricted to the ported patches and the bench tooling
    files = [n for n in order if n in PORTED or n in EXTRAS]
    assert len(files) == len(PORTED) + len(EXTRAS) == 19, files
    content = {n: r27[n] for n in files}
    for q in QUEUE:   # the campaign entries first, in queue order (core, then model_support)
        name = q.rsplit('/', 1)[-1]
        assert name not in content
        content[name] = (0o644, qbytes[name])
    files = [q.rsplit('/', 1)[-1] for q in QUEUE] + files
    files.insert(files.index('bench_dspark.py'), NEW_HARNESS)
    content[NEW_HARNESS] = (r27[OLD_HARNESS][0], new_h.encode())

    # 5. deterministic tar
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
    assert all(chunks)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:xz') as tf:
        got_names = [m.name for m in tf.getmembers()]
        got = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    assert got_names == files and all(got[n] == content[n][1] for n in files)
    print('bundle %s: %d files, tar.xz %d B, b64 %d chars, %d chunks of %d; round-trip verified' %
          (bid, len(files), len(tar_bytes), len(b64), len(chunks), CHUNK))

    # 6. one spec per node from the latest spec of that node
    specs = {}
    for dev, src, node in DEVS:
        full = json.load(open(os.path.join(ROOT, 'recovery-src/specs', src)))
        spec = json.loads(json.dumps(full['spec'] if 'spec' in full else full))   # recovered specs are bare dicts
        cand = 'fleet-r30-sync-%s' % dev
        old_lines = spec['runtime']['command'].split('\n')
        # the bundle chunks travel in the spec's env dict (read_bundle.sh concatenates $BUNDLE_i);
        # a command that also exports them inline gets the inline block replaced in place
        bundle_idx = [i for i, l in enumerate(old_lines) if l.startswith('export BUNDLE_')]
        assert bundle_idx == [] or bundle_idx == list(range(bundle_idx[0], bundle_idx[0] + len(bundle_idx))), 'bundle lines not contiguous'
        b0, nb = (bundle_idx[0], len(bundle_idx)) if bundle_idx else (len(old_lines), 0)
        exports = dict(l[len('export '):].split('=', 1) for l in old_lines if l.startswith('export INKLING2_'))
        for k, v in FIXED.items():
            assert exports.get(k) == '"%s"' % v, (dev, k, exports.get(k))
        assert 'export INKLING2_DEPTH_SWEEP' not in old_lines, dev
        harness_lines = [l for l in old_lines if l.startswith('bash "$WORK/') and l.endswith('.sh"')]
        assert harness_lines == ['bash "$WORK/%s"' % OLD_HARNESS], (dev, harness_lines)
        keep = old_lines[:b0] + old_lines[b0 + nb:]
        keep = ['export INKLING2_CANDIDATE="%s"' % cand if l.startswith('export INKLING2_CANDIDATE=') else l for l in keep]
        keep = ['export INKLING2_PATCHES="%s"' % PATCHES_STR if l.startswith('export INKLING2_PATCHES=') else l for l in keep]
        keep = ['export INKLING2_NEW_ENV="%s"' % ARMS if l.startswith('export INKLING2_NEW_ENV=') else l for l in keep]
        keep = ['export INKLING2_OLD_ENV=""' if l.startswith('export INKLING2_OLD_ENV=') else l for l in keep]
        keep = ['bash "$WORK/%s"' % NEW_HARNESS if l == 'bash "$WORK/%s"' % OLD_HARNESS else l for l in keep]
        changed = [l for l in keep if l not in old_lines]
        assert 4 <= len(changed) <= 5, (dev, changed)      # OLD_ENV may already be empty
        assert all(any(l.startswith(p) for p in ('export INKLING2_CANDIDATE=', 'export INKLING2_PATCHES=',
                                                 'export INKLING2_NEW_ENV=', 'bash "$WORK/')) for l in changed), (dev, changed)
        assert all(l.startswith(('export INKLING2_CANDIDATE=', 'export INKLING2_PATCHES=', 'export INKLING2_NEW_ENV=',
                                 'export INKLING2_OLD_ENV=', 'bash "$WORK/')) for l in changed), (dev, changed)
        assert 'export BUNDLE_' not in '\n'.join(keep)
        new_lines = (keep[:b0] + ['export BUNDLE_%d="%s"' % (i, c) for i, c in enumerate(chunks, 1)] + keep[b0:]) if nb else keep
        spec['runtime']['command'] = '\n'.join(new_lines)
        spec['name'] = 'skippy-inkling2-ab15-fleet-r30-sync-%s-%s' % (dev, bid)
        env = spec['runtime']['env']
        for k in [k for k in list(env) if k.startswith('BUNDLE_')]:
            del env[k]
        env.update({'INKLING2_CANDIDATE': cand, 'INKLING2_PATCHES': PATCHES_STR, 'INKLING2_NEW_ENV': ARMS,
                    'INKLING2_OLD_ENV': '', 'JIANYANG_COMMIT': REV})
        for i, ch in enumerate(chunks, 1):
            env['BUNDLE_%d' % i] = ch
        spec['runtime']['flags']['candidate'] = cand
        spec['runtime']['flags']['bundle_digest'] = bid
        old_budget = spec['budget']['max_duration_s']
        spec['budget']['max_duration_s'] = max(old_budget, 14400)
        assert spec['target']['nodes'] == [node], (dev, spec['target'])
        spec['runtime']['workspace']['repos'][0]['rev'] = REV
        assert spec['runtime']['workspace']['repos'][0]['url'] == 'https://github.com/Mesh-LLM/skippy.git'
        assert spec['runtime']['command'].count('read_bundle.sh') == 1
        specs[dev] = spec
        print('spec %-8s %s' % (dev, spec['name']))
        print('             node %s | source %s | budget %d -> %d | %d bundle chunks | %d env keys' %
              (node, src, old_budget, spec['budget']['max_duration_s'], len(chunks), len(env)))

    if not write:
        print('dry run OK - nothing written; re-run with --write')
        return

    bdir = os.path.join(ROOT, 'recovery-src/bundles', bid)
    assert not os.path.exists(bdir), 'bundle dir already exists: ' + bdir
    os.makedirs(bdir)
    for name in files:
        p = os.path.join(bdir, name)
        open(p, 'wb').write(content[name][1])
        os.chmod(p, content[name][0])
    open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'wb').write(tar_bytes)
    manifest = {
        'bundle': bid, 'round': 'r30-sync', 'job': None, 'job_name': None, 'id_check': ['sha256_b64'],
        'digests': {'sha256_b64': hashlib.sha256(b64.encode()).hexdigest(), 'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
                    'sha256_xz': hashlib.sha256(tar_bytes).hexdigest(), 'sha1_xz': hashlib.sha1(tar_bytes).hexdigest()},
        'queue_sha256': {q.rsplit('/', 1)[-1]: hashlib.sha256(qbytes[q.rsplit('/', 1)[-1]]).hexdigest() for q in QUEUE},
        'files': files, 'rev': REV, 'prepared_llama': PREPARED, 'sync_tree': SYNC_TREE, 'merged_tip': MERGED_TIP,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1) + '\n')
    for dev in specs:
        p = os.path.join(ROOT, 'recovery-src/specs/r30-sync-%s.json' % dev)
        assert not os.path.exists(p), 'spec already exists: ' + p
        open(p, 'w').write(json.dumps(specs[dev], indent=1, sort_keys=True) + '\n')
        os.chmod(p, 0o600)
        assert json.load(open(p)) == specs[dev], 'spec read-back'
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    for name in files:
        assert open(os.path.join(bdir, name), 'rb').read() == content[name][1]
    print('WROTE bundle %s (%d files + BUNDLE.tar.xz + MANIFEST.json) and 6 specs (mode 600)' % (bid, len(files)))


if __name__ == '__main__':
    main()
