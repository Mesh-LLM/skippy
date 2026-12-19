#!/usr/bin/python3
"""Round 34 (climb M3U-NS), climb round c3: the harness of the op-level profile job = the c2 harness + the NODEPROF record
(Part A 'Round 34, climb round c3' of record/FLEET.md, registered 2026-12-12T00:57:38Z BEFORE this derivation).

The one edit, inside the depth sweep's record section (after `dump_tail 'OPCMD ' 1500`): a `RECORDS <arm> NODEPROF count=<n>` line and
`dump_tail 'NODEPROF' 700` - the last 700 NODEPROF lines of the server log (the NODEPROF_DUMP header and one cumulative line per group
kind; 167 kinds locally), unchanged, between RECORDS_BEGIN / RECORDS_END markers (the harness's round-17 code path).

usage: nodeprof_harness.py [--write] [--gate <dir>]
  dry run by default. --write writes the derived harness to <gate>/run_ab_sync.sh (default r34-local/gate-nodeprof; mode 755; refuses to
  overwrite) after: the c2 harness is the bundle's file (sha256 checked), the edit applies once, a second derivation is equal, `bash -n` passes.
"""
import hashlib
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2_harness as C  # noqa: E402  (the c2 harness = the round-30 harness + INKLING2_SWEEP_EXTRA_DEPTH)

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
C2 = os.path.join(ROOT, 'recovery-src/bundles/e56817b4c437/run_ab_sync.sh')
C2_SHA = 'bb206545ee64b985498ca7364d2d69aadcd20ac986d05e133366752c13e921f3'   # the file the c2 gate ran (r34-local/gate/run.sh printed it)
ANCHOR = "    dump_tail 'OPCMD ' 1500\n"
INSERT = ('    echo "RECORDS $b NODEPROF count=$(grep -c "^NODEPROF" "$f" || true)"\n'
          "    dump_tail 'NODEPROF' 700\n")


def derive(c2_text):
    assert c2_text.count(ANCHOR) == 1, c2_text.count(ANCHOR)
    assert 'NODEPROF' not in c2_text
    out = c2_text.replace(ANCHOR, ANCHOR + INSERT, 1)
    assert out.count(INSERT) == 1 and out.replace(INSERT, '', 1) == c2_text
    return out


def c2_harness_text():
    t = open(C2, encoding='utf-8').read()
    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == C2_SHA, 'the c2 harness file changed'
    assert t == C.derive(C.round30_harness()), 'the c2 harness is not the derived one'
    return t


def main():
    write = '--write' in sys.argv
    gate = os.path.join(ROOT, 'r34-local/gate-nodeprof')
    if '--gate' in sys.argv:
        gate = sys.argv[sys.argv.index('--gate') + 1]
    new = derive(c2_harness_text())
    assert new == derive(open(C2, encoding='utf-8').read()), 'the second derivation differs'
    tmp = '/tmp/dir1/nodeprof-harness.sh'
    os.makedirs('/tmp/dir1', exist_ok=True)
    open(tmp, 'w').write(new)
    subprocess.run(['bash', '-n', tmp], check=True)
    hsha = hashlib.sha256(new.encode('utf-8')).hexdigest()
    print('the c3 harness = the c2 harness + the NODEPROF record (one asserted insertion, a second derivation equal, bash -n passes); '
          '%d lines, sha256 %s' % (new.count('\n'), hsha))
    out = os.path.join(gate, 'run_ab_sync.sh')
    if write:
        assert not os.path.exists(out), 'refuses to overwrite ' + out
        os.makedirs(gate, exist_ok=True)
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
        with os.fdopen(fd, 'w') as f:
            f.write(new)
        assert open(out, encoding='utf-8').read() == new and os.access(out, os.X_OK)
        print('WROTE %s (mode 755)' % os.path.relpath(out, ROOT))
    else:
        print('dry run - nothing written (target %s)' % os.path.relpath(out, ROOT))
    return 0


if __name__ == '__main__':
    sys.exit(main())
