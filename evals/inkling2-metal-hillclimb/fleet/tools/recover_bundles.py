#!/usr/bin/python3
"""recover_bundles.py - rebuild the patch bundles of the fleet jobs from their definitions on the lab.

usage: recover_bundles.py [--write]        dry run by default
A job definition carries its bundle as base64 chunks in BUNDLE_1..BUNDLE_n (the same chunks the job itself decodes with
evals/inkling2-metal-hillclimb/job/read_bundle.sh). This script never prints an env value; it lists and extracts files.
"""
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
PATH = '/opt/homebrew/bin:/usr/local/bin:/Users/jdumay/.local/bin:$HOME/.cargo/bin'


def bundle_of(job_id):
    p = subprocess.run(['/usr/bin/env', 'PATH=' + PATH, 'jy', 'job', job_id], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert p.returncode == 0, ('jy job failed', job_id, p.returncode)
    env = json.loads(p.stdout.decode())['spec']['runtime']['env']
    keys = sorted((k for k in env if re.fullmatch(r'BUNDLE_\d+', k)), key=lambda k: int(k.split('_')[1]))
    if not keys:
        return None, sorted(env.keys())
    assert [int(k.split('_')[1]) for k in keys] == list(range(1, len(keys) + 1)), ('unexpected bundle keys', keys)
    b64 = ''.join(env[k] for k in keys).encode()
    raw = base64.b64decode(b64)
    return b64, raw


def digests(b64, raw):
    out = {}
    for name, data in (('b64', b64), ('xz', raw)):
        out['sha256_' + name] = hashlib.sha256(data).hexdigest()
        out['sha1_' + name] = hashlib.sha1(data).hexdigest()
    return out


def main():
    write = '--write' in sys.argv
    jobs = json.load(open(D + '/fleet-jobs-all.json'))
    seen = {}
    for j in sorted(jobs, key=lambda x: x.get('ended_at') or '9'):
        m = re.search(r'-([0-9a-f]{12})$', j['name'])
        if m and j['status'] == 'succeeded' and m.group(1) not in seen:
            seen[m.group(1)] = j
    os.makedirs(D + '/recovery-src/bundles', exist_ok=True)
    for bid, j in sorted(seen.items(), key=lambda kv: kv[1]['created_at']):
        b64, envkeys = bundle_of(j['id'])
        if b64 is None:
            print('%s from %s (%s) | this job carries no BUNDLE_n chunks; env key names: %s' % (bid, j['id'], j['created_at'][:16], ', '.join(envkeys)[:400]))
            continue
        raw = envkeys
        dg = digests(b64, raw)
        how = [k for k, v in dg.items() if v.startswith(bid)]
        tf = tarfile.open(fileobj=io.BytesIO(raw), mode='r:xz')
        members = [m for m in tf.getmembers() if m.isfile()]
        names = [m.name for m in members]
        bad = [n for n in names if n.startswith('/') or '..' in n.split('/')]
        patches = [n for n in names if n.endswith('.patch')]
        print('%s from %s (%s) | id check: %s | %d files, %d patches, %d bytes | unsafe names: %d' % (
            bid, j['id'], j['created_at'][:16], how or 'NO DIGEST MATCHES', len(names), len(patches), sum(m.size for m in members), len(bad)))
        print('    ' + ', '.join(sorted(os.path.basename(n) for n in names))[:900])
        if write:
            assert not bad, ('unsafe member names', bad)
            out = D + '/recovery-src/bundles/%s' % bid
            os.makedirs(out, exist_ok=True)
            tf.extractall(out)
            open(out + '/BUNDLE.tar.xz', 'wb').write(raw)
            json.dump({'bundle': bid, 'job': j['id'], 'job_name': j['name'], 'id_check': how, 'digests': dg, 'files': names,
                       'recovered_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(out + '/MANIFEST.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
