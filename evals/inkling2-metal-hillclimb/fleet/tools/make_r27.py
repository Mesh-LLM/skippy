#!/usr/bin/python3
"""make_r27.py - build the round-27 bundle and the three fleet specs (dry run by default).

usage: make_r27.py [--write]

Sources (all durable):
  - the round-26 bundle recovery-src/bundles/0fd7985f79d5 (16 base + the round-26 patch + 4
    drafter patch files, the collectors, archive.txt, the 16-patch-base harness); its extracted
    files are verified byte-identical to its BUNDLE.tar.xz before use.
  - the re-based round-27 candidate recovery-src/r27-candidate/dspark-iq4-m5-default.patch
    (sha256 579b97dc0442...).
  - the round-24 specs of the same nodes (m5pro-a job_z4fctj7qskvzpw2, m5pro-b
    job_789vwwm97wg43b4, m1ultra job_swfe45etwkepnf3) as the spec templates.

The r27 harness = the r26 harness with ONE line inserted: the round-26 patch
dspark-iq2xxs-m2-default.patch becomes the 17th BASE patch (applied before bin-old is built),
so the old arm = the standing 17-patch stack; the spec's INKLING2_PATCHES = the 4 drafter
patches + the re-based candidate, exactly as pre-registered in Part A '## Round 27'.

The bundle id = first 12 hex of sha256 of the base64 text of the tar.xz (the scheme of every
fleet bundle); the chunks are 11000 characters, BUNDLE_1..n contiguous, read back in numeric
order by evals/inkling2-metal-hillclimb/job/read_bundle.sh.

The specs must differ from the round-24 templates ONLY in INKLING2_CANDIDATE, INKLING2_NEW_ENV
(the arms) and the bundle chunks (the pre-registered validation: 'the same command except the
patch list and the arms' - the patch list is identical here); the tool asserts that line by
line and never prints an env value or a chunk.

Writes (with --write; refuses to overwrite anything):
  recovery-src/bundles/<bundle id>/   the 28 files + BUNDLE.tar.xz + MANIFEST.json
  recovery-src/specs/r27-<dev>.json   one per device, mode 600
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
R26 = os.path.join(ROOT, 'recovery-src/bundles/0fd7985f79d5')
CAND = os.path.join(ROOT, 'recovery-src/r27-candidate/dspark-iq4-m5-default.patch')
CAND_SHA = '579b97dc04420841ea43a1d0c93cbb39fc76251241c0ec3c34de98d1a3d9576e'
REV = 'ebd048c8ffbea5c4932ebcaf4ac1b43a0388695d'
FIXED_MTIME = calendar.timegm(time.strptime('2026-12-10 09:50:00', '%Y-%m-%d %H:%M:%S'))
CHUNK = 11000
PATCHES_STR = ('dspark-devtokens.patch dspark-devtokens-default.patch '
               'dspark-nologits.patch dspark-nologits-default.patch dspark-iq4-m5-default.patch')
M2_LINE = ('apply_patch dspark-iq2xxs-m2-default.patch "iq2xxs-m2-default '
           '(kept in fleet round 26: the ru_oh gate_up kernel as the no-knob default of the M2 generation)"')

DEVS = [
    ('m5pro-a', 'job_z4fctj7qskvzpw2', 'macmini-g2hg9f',
     'defaults:;stock:GGML_METAL_MUL_MV_ID_NSG=2'),
    ('m5pro-b', 'job_789vwwm97wg43b4', 'macmini-hk732f',
     'defaults:;stock:GGML_METAL_MUL_MV_ID_NSG=2'),
    ('m1ultra', 'job_swfe45etwkepnf3', 'macstudio-2l0352',
     'defaults:;stock:GGML_METAL_MUL_MV_ID_NSG=2;iq4s2r8:GGML_METAL_MUL_MV_ID_NSG=2 GGML_METAL_MUL_MV_ID_NR0=8'),
]


def main():
    write = '--write' in sys.argv

    # 1. the re-based candidate, exactly the file the local correctness run used
    cand_bytes = open(CAND, 'rb').read()
    assert hashlib.sha256(cand_bytes).hexdigest() == CAND_SHA, 'candidate sha mismatch'
    print('candidate dspark-iq4-m5-default.patch sha256 579b97dc0442 OK')

    # 2. the r26 bundle: recovered dir must be byte-identical to its tar
    with tarfile.open(os.path.join(R26, 'BUNDLE.tar.xz'), 'r:xz') as tf:
        members = tf.getmembers()
        r26 = {m.name: (m.mode, tf.extractfile(m).read()) for m in members}
        order = [m.name for m in members]
    for name in r26:
        p = os.path.join(R26, name)
        assert os.path.isfile(p) and open(p, 'rb').read() == r26[name][1], 'r26 dir != tar: ' + name
    print('r26 bundle dir verified byte-identical to BUNDLE.tar.xz (%d files)' % len(order))

    # 3. the r27 harness: the round-26 patch becomes the 17th base patch
    old_h = r26['run_ab_m5pro15.sh'][1].decode()
    assert old_h.count('dspark-iq2xxs-m2-default') == 0
    m1_lines = [l for l in old_h.split('\n') if l.startswith('apply_patch dspark-iq2xxs-m1-default.patch')]
    assert len(m1_lines) == 1, m1_lines
    lines = old_h.split('\n')
    lines.insert(lines.index(m1_lines[0]) + 1, M2_LINE)
    new_h = '\n'.join(lines)
    assert new_h.count('dspark-iq2xxs-m2-default') == 1
    s = new_h.index('applying the DSpark drafter patch series')
    e = new_h.index('building the kept-stack server')
    base_lines = [l for l in new_h[s:e].split('\n') if l.startswith('apply_patch ')]
    assert len(base_lines) == 17, 'expected 17 base patches, got %d' % len(base_lines)
    assert base_lines[-1].startswith('apply_patch dspark-iq2xxs-m2-default.patch')
    assert len(new_h.split('\n')) == len(old_h.split('\n')) + 1
    print('r27 harness: 17 base apply_patch lines (m2-default last of base, before bin-old), +1 line vs r26')

    # 4. file set and order: the r26 tar order + the candidate right after the m2-default patch
    files = list(order)
    cand_name = 'dspark-iq4-m5-default.patch'
    assert cand_name not in files
    files.insert(files.index('dspark-iq2xxs-m2-default.patch') + 1, cand_name)
    content = dict(r26)
    content[cand_name] = (r26['dspark-iq2xxs-m2-default.patch'][0], cand_bytes)
    content['run_ab_m5pro15.sh'] = (r26['run_ab_m5pro15.sh'][0], new_h.encode())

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

    # 7. the three specs from the round-24 templates of the same nodes
    specs = {}
    for dev, jid, node, arms in DEVS:
        full = json.load(open(os.path.join(ROOT, 'recovery-src/specs/%s.json' % jid)))
        spec = json.loads(json.dumps(full['spec']))
        cand = 'fleet-r27-m5default-%s' % dev
        spec['name'] = 'skippy-inkling2-ab15-fleet-r27-m5default-%s-%s' % (dev, bid)
        old_lines = spec['runtime']['command'].split('\n')
        new_lines = list(old_lines)
        assert ('export INKLING2_PATCHES="%s"' % PATCHES_STR) in old_lines
        assert 'export INKLING2_CANDIDATE="fleet-r24-m5default-%s"' % dev in old_lines
        for i, l in enumerate(old_lines):
            if l == 'export INKLING2_CANDIDATE="fleet-r24-m5default-%s"' % dev:
                new_lines[i] = 'export INKLING2_CANDIDATE="%s"' % cand
            elif l.startswith('export INKLING2_NEW_ENV='):
                new_lines[i] = 'export INKLING2_NEW_ENV="%s"' % arms
        changed = [old_lines[i] for i in range(len(old_lines)) if old_lines[i] != new_lines[i]]
        # m5pro-b's r24 arms were already defaults:;stock:... so only the candidate line changes there
        assert 1 <= len(changed) <= 2, changed
        assert all(l.startswith(('export INKLING2_CANDIDATE=', 'export INKLING2_NEW_ENV=')) for l in changed)
        assert 'export INKLING2_CANDIDATE="%s"' % cand in new_lines
        assert any(l.startswith('export INKLING2_CANDIDATE=') for l in changed)
        assert 'export INKLING2_NEW_ENV="%s"' % arms in new_lines
        spec['runtime']['command'] = '\n'.join(new_lines)
        env = spec['runtime']['env']
        for k in [k for k in list(env) if k.startswith('BUNDLE_')]:
            del env[k]
        env['INKLING2_CANDIDATE'] = cand
        env['INKLING2_NEW_ENV'] = arms
        assert env['INKLING2_PATCHES'] == PATCHES_STR
        assert env.get('JIANYANG_COMMIT') == REV
        for i, ch in enumerate(chunks, 1):
            env['BUNDLE_%d' % i] = ch
        spec['runtime']['flags']['candidate'] = cand
        spec['runtime']['flags']['bundle_digest'] = bid
        old_budget = spec['budget']['max_duration_s']
        spec['budget']['max_duration_s'] = 14400
        assert spec['target']['nodes'] == [node]
        assert spec['runtime']['workspace']['repos'][0]['rev'] == REV
        assert spec['runtime']['command'].count('read_bundle.sh') == 1
        assert spec['runtime']['command'].count('run_ab_m5pro15.sh') == 1
        specs[dev] = spec
        print('spec %-9s %s' % (dev, spec['name']))
        print('            node %s, node_hw %s, quant %s, budget %d -> 14400' %
              (node, spec['runtime']['flags']['node_hw'], spec['runtime']['flags']['quant'], old_budget))
        print('            arms: %s' % arms)
        print('            command differs from the r24 template only in INKLING2_CANDIDATE + INKLING2_NEW_ENV; %d env keys' % len(env))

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
        p = os.path.join(ROOT, 'recovery-src/specs/r27-%s.json' % dev)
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
