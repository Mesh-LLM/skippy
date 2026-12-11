#!/usr/bin/python3
"""Round 35 - the M1 Ultra row of PR #404 (Part A '## Round 35' of record/FLEET.md): the spec of the one job.

The job is round 33's job for the M1 Ultra under a new name: bundle 717266a92ae1 (run_ab_prbench.sh + the collectors +
the fixture), the checkout at REV = the commit round 33 measured. Only the name and the candidate label differ.

usage: make_r35.py [--write]
  dry run by default: every check runs, nothing is written. --write writes the spec; refuses to overwrite it.
Checks, in order: (1) at REV the checkout is main plus the fourteen entries, the bundle is the round-30 one byte for
byte, the harness is the gate's and the registered local gate passed with these files (tools/make_prbench.inputs - the
checks round 33 ran on the commit it measured); (2) the build inputs at REV equal those of the review branch's head (the
commit PR #404 shows); REV is on the review branch; (3) the spec is the round-33 spec of the M1 Ultra with four leaves
changed: the name, the command's INKLING2_CANDIDATE line, the env value and the flag; the three bundle chunks are the
round-33 ones (their digest is the bundle id); nothing else differs.
No spec content is printed. The spec holds environment values: it is never copied anywhere but recovery-src/specs.
"""
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_prbench as P  # noqa: E402  (the checks round 33 ran on the commit it measured)
from make_m3uns_c1 import flat, git  # noqa: E402

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
REV = 'ac10ed375d586ca50cf7124375cdebf49a86ba2a'          # the commit round 33 measured (its build inputs == the PR head's)
BID = '717266a92ae1'
CAND = 'fleet-r35-m1ultra'
NAME = 'skippy-inkling2-ab15-fleet-r35-m1ultra-%s' % BID
NODE = 'macstudio-2l0352'
SRC_SPEC = os.path.join(ROOT, 'recovery-src/specs/r33-prbench-m1ultra.json')
OUT_SPEC = os.path.join(ROOT, 'recovery-src/specs/r35-m1ultra.json')
CHANGED_PATHS = {'name', 'runtime.command', 'runtime.env.INKLING2_CANDIDATE', 'runtime.flags.candidate'}


def main():
    write = '--write' in sys.argv
    assert not os.path.exists(OUT_SPEC), 'the spec already exists: ' + OUT_SPEC

    # (1) the checks of round 33, at the commit round 33 measured
    P.inputs(REV, harness_only=True)
    # (2) the build inputs at REV equal those of the review branch's head
    head = git('rev-parse', 'origin/inkling2-fleet-sync', cwd=P.SYNC).strip()
    subprocess.run(['git', '-C', P.SYNC, 'merge-base', '--is-ancestor', REV, head], check=True)
    P.check_inputs_unchanged(REV, head)
    print('(2) the build inputs at %s equal those of the review branch\'s head %s (PR #404\'s code)' % (REV[:8], head[:8]))

    # (3) the spec
    old = json.load(open(SRC_SPEC))
    new = json.loads(json.dumps(old))
    ol = old['runtime']['command'].split('\n')
    nl = list(ol)
    idx = [i for i, l in enumerate(nl) if l.startswith('export INKLING2_CANDIDATE=')]
    assert len(idx) == 1, idx
    nl[idx[0]] = 'export INKLING2_CANDIDATE="%s"' % CAND
    assert len(nl) == len(ol) and [i for i, (a, b) in enumerate(zip(ol, nl)) if a != b] == idx
    new['runtime']['command'] = '\n'.join(nl)
    new['runtime']['env']['INKLING2_CANDIDATE'] = CAND
    new['runtime']['flags']['candidate'] = CAND
    new['name'] = NAME
    a, b = flat(old), flat(new)
    assert set(a) == set(b), 'the key sets differ'
    changed = {k for k in a if a[k] != b[k]}
    assert changed == CHANGED_PATHS, sorted(changed ^ CHANGED_PATHS)
    env = new['runtime']['env']
    chunks = sorted((int(k[7:]), v) for k, v in env.items() if k.startswith('BUNDLE_'))
    assert [i for i, _ in chunks] == [1, 2, 3] and all(v for _, v in chunks), 'bundle chunks'
    assert hashlib.sha256(''.join(v for _, v in chunks).encode()).hexdigest()[:12] == BID, 'the chunks are not the bundle'
    assert new['runtime']['flags']['bundle_digest'] == BID and new['target']['nodes'] == [NODE]
    assert env['JIANYANG_COMMIT'] == REV and new['runtime']['workspace']['repos'][0]['rev'] == REV
    assert env['INKLING2_AB_D0'] == '1' and env['INKLING2_PATCHES'] == '' and env['INKLING2_NEW_ENV'] == 'change:'
    assert env['INKLING2_ARM_REPS'] == '6' and env['INKLING2_REPS'] == '3' and env['INKLING2_CTX'] == '4096'
    assert new['runtime']['command'].count('run_ab_prbench.sh') == 1 and new['budget']['max_duration_s'] == 14400
    print('(3) the spec: the round-33 spec of %s with four leaves changed (%s); 3 chunks = bundle %s; budget 14400 s' % (
        NODE, ', '.join(sorted(changed)), BID))
    print('    %s -> result file record/results/fleet-r35-m1ultra.json' % NAME)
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
