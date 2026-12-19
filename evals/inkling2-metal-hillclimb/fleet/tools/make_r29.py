#!/usr/bin/python3
"""make_r29.py - build the round-29 step-2 bundle and the three specs (dry run by default).

usage: make_r29.py [--write]

Registered in Part A of record/FLEET.md, '#### Round 29 - step 2' (2026-12-10T12:29:41Z), before this tool existed.

Sources (all durable):
  - the round-27 bundle recovery-src/bundles/8f4a1385f678 (the 17 base patches, the 4 drafter patches, the collectors,
    archive.txt, the 17-patch-base harness run_ab_m5pro15.sh); its extracted files are verified byte-identical to its
    BUNDLE.tar.xz before use.
  - the round-29 candidate recovery-src/r29-candidate/dspark-favec-fleet-rows.patch (tools/make_r29_patch.py).
  - the spec templates: the round-27 specs of the two M5 Pro nodes (m5pro-a job_j76qky2q7ktmtj6, m5pro-b
    job_3yhjk7x41fa0a7r) and the round-28 spec of the M6 b (job_j62xavvaf1rnsyt).

The r29 bundle = the r27 bundle with the round-27 candidate file replaced by the round-29 candidate, in the same
position; the harness is byte-identical. INKLING2_PATCHES = the four drafter patches + the candidate, applied after
the seventeen base patches (the kept stack of 21 + the candidate).

The specs differ from their templates ONLY in: the name, INKLING2_CANDIDATE, INKLING2_PATCHES, INKLING2_NEW_ENV (the
arms), the proof grep of the KNOBPROOF loop (gains FA_VEC_CFG|FA_VEC_PICK, head 24), the budget (14400 s) and the
bundle chunks. The tool asserts that line by line and never prints an env value or a chunk.

The bundle id = first 12 hex of sha256 of the base64 text of the tar.xz; chunks of 11000 characters, BUNDLE_1..n.

Writes (with --write; refuses to overwrite anything):
  recovery-src/bundles/<bundle id>/   the files + BUNDLE.tar.xz + MANIFEST.json
  recovery-src/specs/r29-favec-<dev>.json   one per device, mode 600
"""
import base64
import calendar
import hashlib
import io
import json
import os
import sys
import tarfile
import time

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R27 = os.path.join(ROOT, 'recovery-src/bundles/8f4a1385f678')
CAND = os.path.join(ROOT, 'recovery-src/r29-candidate/dspark-favec-fleet-rows.patch')
CAND_SHA = '240a88ef037ee742dc1b7771a1421d0bc6b46b22124229f38bc4d173dfcbfec2'
REV = 'ebd048c8ffbea5c4932ebcaf4ac1b43a0388695d'
FIXED_MTIME = calendar.timegm(time.strptime('2026-12-10 12:40:00', '%Y-%m-%d %H:%M:%S'))
CHUNK = 11000
CAND_NAME = 'dspark-favec-fleet-rows.patch'
R27_CAND = 'dspark-iq4-m5-default.patch'
DRAFTER = ('dspark-devtokens.patch dspark-devtokens-default.patch '
           'dspark-nologits.patch dspark-nologits-default.patch')
PATCHES_STR = DRAFTER + ' ' + CAND_NAME
OLD_PROOF = """grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING' "$f" | sort -u | head -12"""
NEW_PROOF = """grep -E 'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|FA_VEC_CFG|FA_VEC_PICK' "$f" | sort -u | head -24"""
M5_ARMS = 'defaults:;table:GGML_METAL_FA_VEC_CFG=1,4;alt:GGML_METAL_FA_VEC_CFG=4,4'
NODES = {'m5pro-a': 'macmini-g2hg9f', 'm5pro-b': 'macmini-hk732f', 'm6b': 'macmini-2x4jx1'}
ARMS = {'m5pro-a': M5_ARMS, 'm5pro-b': M5_ARMS, 'm6b': 'defaults:;table:GGML_METAL_FA_VEC_CFG=1,1;alt:GGML_METAL_FA_VEC_CFG=4,4'}
# device, template job, the template's INKLING2_CANDIDATE, the template's INKLING2_PATCHES, the template's INKLING2_NEW_ENV
TEMPLATES = [
    ('m5pro-a', 'job_j76qky2q7ktmtj6', 'fleet-r27-m5default-m5pro-a', DRAFTER + ' ' + R27_CAND,
     'defaults:;stock:GGML_METAL_MUL_MV_ID_NSG=2'),
    ('m5pro-b', 'job_3yhjk7x41fa0a7r', 'fleet-r27-m5default-m5pro-b', DRAFTER + ' ' + R27_CAND,
     'defaults:;stock:GGML_METAL_MUL_MV_ID_NSG=2'),
    ('m6b', 'job_j62xavvaf1rnsyt', 'fleet-r28-exact-m6b', DRAFTER,
     'defaults:;off:GGML_METAL_IQ2XXS_MV=off;ru:GGML_METAL_IQ2XXS_MV=ru;ruoh:GGML_METAL_IQ2XXS_MV=ru_oh'),
]
CHANGED_ENV = ('INKLING2_CANDIDATE', 'INKLING2_PATCHES', 'INKLING2_NEW_ENV')


def main():
    write = '--write' in sys.argv

    # 1. the candidate, exactly the file make_r29_patch.py built
    cand_bytes = open(CAND, 'rb').read()
    assert hashlib.sha256(cand_bytes).hexdigest() == CAND_SHA, 'candidate sha mismatch'
    print('candidate %s sha256 %s OK' % (CAND_NAME, CAND_SHA[:12]))

    # 2. the r27 bundle: recovered dir must be byte-identical to its tar
    with tarfile.open(os.path.join(R27, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        r27 = {m.name: (m.mode, tf.extractfile(m).read()) for m in members}
        order = [m.name for m in members]
    assert len(order) == 28 and len(set(order)) == 28, len(order)   # 22 patch files + 6 companion files
    for name in r27:
        p = os.path.join(R27, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == r27[name][1], 'r27 dir != tar: ' + name
    print('r27 bundle dir verified byte-identical to BUNDLE.tar.xz (%d files)' % len(order))

    # 3. the harness: unchanged, the seventeen base patches
    h = r27['run_ab_m5pro15.sh'][1].decode()
    s = h.index('applying the DSpark drafter patch series')
    e = h.index('building the kept-stack server')
    base_lines = [l for l in h[s:e].split('\n') if l.startswith('apply_patch ')]
    assert len(base_lines) == 17, 'expected 17 base patches, got %d' % len(base_lines)
    assert base_lines[-1].startswith('apply_patch dspark-iq2xxs-m2-default.patch')
    assert CAND_NAME not in h and R27_CAND not in h
    print('harness: byte-identical to the r27 harness (17 base apply_patch lines)')

    # 4. file set and order: the r27 tar order with the candidate replaced in place
    files = list(order)
    assert files.count(R27_CAND) == 1 and CAND_NAME not in files
    files[files.index(R27_CAND)] = CAND_NAME
    for d in DRAFTER.split():
        assert d in files, d
    content = dict(r27)
    del content[R27_CAND]
    content[CAND_NAME] = (r27[R27_CAND][0], cand_bytes)
    assert sorted(content) == sorted(files) and len(files) == 28

    # 5. build the tar deterministically (fixed mtime, uid/gid 0, no names, USTAR)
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
    assert all(chunks), 'empty chunk'
    print('bundle %s: %d files, tar.xz %d B, b64 %d chars, %d chunks of %d' %
          (bid, len(files), len(tar_bytes), len(b64), len(chunks), CHUNK))

    # 6. the tar round-trips: same order, same bytes
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:xz') as tf:
        got_names = [m.name for m in tf.getmembers()]
        got = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    assert got_names == files
    for name in files:
        assert got[name] == content[name][1], 'roundtrip: ' + name
    print('tar round-trip verified (member order and bytes)')

    # 7. the three specs from their templates
    specs = {}
    for dev, jid, old_cand, old_patches, old_env in TEMPLATES:
        full = json.load(open(os.path.join(ROOT, 'recovery-src/specs/%s.json' % jid)))
        tpl = full['spec'] if 'spec' in full else full
        spec = json.loads(json.dumps(tpl))
        cand = 'fleet-r29-favec-%s' % dev
        spec['name'] = 'skippy-inkling2-ab15-fleet-r29-favec-%s-%s' % (dev, bid)
        old_lines = spec['runtime']['command'].split('\n')
        new_lines = list(old_lines)
        want = {
            'export INKLING2_CANDIDATE="%s"' % old_cand: 'export INKLING2_CANDIDATE="%s"' % cand,
            'export INKLING2_PATCHES="%s"' % old_patches: 'export INKLING2_PATCHES="%s"' % PATCHES_STR,
            'export INKLING2_NEW_ENV="%s"' % old_env: 'export INKLING2_NEW_ENV="%s"' % ARMS[dev],
        }
        used = set()
        for i, l in enumerate(old_lines):
            if l in want:
                new_lines[i] = want[l]
                used.add(l)
            elif OLD_PROOF in l:
                assert l.count(OLD_PROOF) == 1
                new_lines[i] = l.replace(OLD_PROOF, NEW_PROOF)
                used.add('proof')
        assert used == set(want) | {'proof'}, ('template lines not all found', dev, sorted(set(want) - used))
        changed = sorted((old_lines[i], new_lines[i]) for i in range(len(old_lines)) if old_lines[i] != new_lines[i])
        assert len(changed) == 4, (dev, len(changed))
        spec['runtime']['command'] = '\n'.join(new_lines)
        assert NEW_PROOF in spec['runtime']['command'] and OLD_PROOF not in spec['runtime']['command']
        env = spec['runtime']['env']
        tenv = tpl['runtime']['env']
        for k in CHANGED_ENV:
            assert env[k] == tenv[k], (dev, k)
        env['INKLING2_CANDIDATE'] = cand
        env['INKLING2_PATCHES'] = PATCHES_STR
        env['INKLING2_NEW_ENV'] = ARMS[dev]
        for k in [k for k in list(env) if k.startswith('BUNDLE_')]:
            del env[k]
        for i, ch in enumerate(chunks, 1):
            env['BUNDLE_%d' % i] = ch
        assert {k: v for k, v in env.items() if k not in CHANGED_ENV and not k.startswith('BUNDLE_')} == \
               {k: v for k, v in tenv.items() if k not in CHANGED_ENV and not k.startswith('BUNDLE_')}, dev
        spec['runtime']['flags']['candidate'] = cand
        spec['runtime']['flags']['bundle_digest'] = bid
        old_budget = spec['budget']['max_duration_s']
        spec['budget']['max_duration_s'] = 14400
        assert spec['target']['nodes'] == [NODES[dev]], (dev, spec['target']['nodes'])
        assert spec['runtime']['workspace']['repos'][0]['rev'] == REV
        assert env.get('JIANYANG_COMMIT') == REV
        assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
        assert env['INKLING2_AB_ENV_ONLY'] == '0' and env['INKLING2_SWEEP'] == '0'
        assert spec['runtime']['command'].count('read_bundle.sh') == 1
        assert spec['runtime']['command'].count('run_ab_m5pro15.sh') == 1
        rest = json.loads(json.dumps(spec))
        del rest['name'], rest['runtime']['command'], rest['runtime']['env'], rest['runtime']['flags'], rest['budget']
        trest = json.loads(json.dumps(tpl))
        del trest['name'], trest['runtime']['command'], trest['runtime']['env'], trest['runtime']['flags'], trest['budget']
        assert rest == trest, dev
        f2 = json.loads(json.dumps(spec['runtime']['flags']))
        f2['candidate'] = tpl['runtime']['flags']['candidate']
        f2['bundle_digest'] = tpl['runtime']['flags']['bundle_digest']
        assert f2 == tpl['runtime']['flags'], dev
        specs[dev] = spec
        print('spec %-7s %s' % (dev, spec['name']))
        print('             node %s, node_hw %s, budget %d -> 14400, %d chunks' %
              (NODES[dev], spec['runtime']['flags']['node_hw'], old_budget, len(chunks)))
        print('             command differs from its template in 4 lines: candidate, patch list, the arms, the proof grep')
        print('             arms: %s' % ARMS[dev])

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
        'bundle': bid,
        'job': None,
        'job_name': None,
        'id_check': ['sha256_b64'],
        'digests': {
            'sha256_b64': hashlib.sha256(b64.encode()).hexdigest(),
            'sha1_b64': hashlib.sha1(b64.encode()).hexdigest(),
            'sha256_xz': hashlib.sha256(tar_bytes).hexdigest(),
            'sha1_xz': hashlib.sha1(tar_bytes).hexdigest(),
        },
        'files': files,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    open(os.path.join(bdir, 'MANIFEST.json'), 'w').write(json.dumps(manifest, indent=1) + '\n')
    for dev in specs:
        p = os.path.join(ROOT, 'recovery-src/specs/r29-favec-%s.json' % dev)
        assert not os.path.exists(p), 'spec already exists: ' + p
        open(p, 'w').write(json.dumps(specs[dev], indent=1, sort_keys=True) + '\n')
        os.chmod(p, 0o600)
        assert json.load(open(p)) == specs[dev], 'spec read-back'
    assert open(os.path.join(bdir, 'BUNDLE.tar.xz'), 'rb').read() == tar_bytes
    for name in files:
        assert open(os.path.join(bdir, name), 'rb').read() == content[name][1]
    print('WROTE bundle %s (28 files + BUNDLE.tar.xz + MANIFEST.json) and 3 specs (mode 600)' % bid)


if __name__ == '__main__':
    main()
