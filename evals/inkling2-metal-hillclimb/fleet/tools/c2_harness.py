#!/usr/bin/python3
"""c2_harness.py - the harness of climb round c2 (M3U-NS): the round-30 run_ab_sync.sh with ONE new variable.

INKLING2_SWEEP_EXTRA_DEPTH (default 7 = round 17's behaviour) sets the depth of the depth sweep's instrumented arms
(INKLING2_SWEEP_EXTRA); c2 sets 0 for a depth-0 profile (Part A 'Round 34, climb round c2', registered 2026-12-11T15:00:03Z).

usage: c2_harness.py [--write <path>]
  prints the sha256 of the derived text; --write also writes it to <path> (never an existing file).
derive(src) is pure: the same source gives the same text. Every replacement is asserted to match exactly once; a second,
independent derivation (the same function on the source read again) must equal the first - both callers check it.
"""
import hashlib
import os
import subprocess
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
R30 = os.path.join(ROOT, 'recovery-src/bundles/e2416e016c21')

# (old, new): each `old` must occur exactly once in the round-30 harness
EDITS = [
    ('#   INKLING2_PRESTAGE_DIR=<dir> : after the sha256 check the harness clones both GGUFs into this node-local cache\n',
     '#   INKLING2_SWEEP_EXTRA_DEPTH=<d> : the depth of the INKLING2_SWEEP_EXTRA arms (default 7 = round 17\'s behaviour;\n'
     '#                            round 34 c2 sets 0 for a depth-0 profile; tags sweep-x-<label>-d<d>[-r2]).\n'
     '#   INKLING2_PRESTAGE_DIR=<dir> : after the sha256 check the harness clones both GGUFs into this node-local cache\n'),
    ('  # optional instrumented arms at depth 7 (INKLING2_SWEEP_EXTRA "label:K=V K=V;label2:K=V"), 2 runs each, interleaved over\n',
     '  # optional instrumented arms at depth INKLING2_SWEEP_EXTRA_DEPTH (default 7; INKLING2_SWEEP_EXTRA "label:K=V K=V;label2:K=V"),\n'
     '  # 2 runs each, interleaved over\n'),
    ('  for i in 1 2; do\n'
     '    r=""; [[ "$i" -gt 1 ]] && r="-r$i"\n'
     '    k=0\n'
     '    while [[ "$k" -lt "${#XLABELS[@]}" ]]; do\n'
     '      run_bench "$SERVER_NEW" "sweep-x-${XLABELS[$k]}-d7$r" 7 "${XENVS[$k]}" || FAIL=1\n',
     '  XDEPTH="${INKLING2_SWEEP_EXTRA_DEPTH:-7}"\n'
     '  if [[ -n "$SWEEP_EXTRA" ]]; then\n'
     '    [[ "$XDEPTH" =~ ^[0-9]+$ ]] || { log "FATAL: bad depth \'$XDEPTH\' in INKLING2_SWEEP_EXTRA_DEPTH"; exit 1; }\n'
     '  fi\n'
     '  for i in 1 2; do\n'
     '    r=""; [[ "$i" -gt 1 ]] && r="-r$i"\n'
     '    k=0\n'
     '    while [[ "$k" -lt "${#XLABELS[@]}" ]]; do\n'
     '      run_bench "$SERVER_NEW" "sweep-x-${XLABELS[$k]}-d$XDEPTH$r" "$XDEPTH" "${XENVS[$k]}" || FAIL=1\n'),
]
# lines that must be present exactly once in the derived harness
ANCHORS = ['XDEPTH="${INKLING2_SWEEP_EXTRA_DEPTH:-7}"',
           'run_bench "$SERVER_NEW" "sweep-x-${XLABELS[$k]}-d$XDEPTH$r" "$XDEPTH" "${XENVS[$k]}" || FAIL=1',
           'run_bench "$SERVER_NEW" "sweep-d$d$r" "$d" "$SENV" || FAIL=1',
           'for f in "$OUT"/server-sweep-x-*.log; do',
           "dump_tail 'OPPROFILE ctx=' 400", "dump_tail 'OPPIPE ' 300",
           'python3 "$WORK/class_collect.py" "$f" || log "class_collect failed on $b"']


def derive(src):
    out = src
    for old, new in EDITS:
        assert out.count(old) == 1, ('edit anchor', out.count(old), old[:70])
        out = out.replace(old, new)
    assert all(out.count(a) == 1 for a in ANCHORS), [a for a in ANCHORS if out.count(a) != 1]
    assert 'sweep-x-${XLABELS[$k]}-d7$r" 7 ' not in out
    return out


def round30_harness():
    return open(os.path.join(R30, 'run_ab_sync.sh'), encoding='utf-8').read()


def main():
    write = None
    if '--write' in sys.argv:
        write = sys.argv[sys.argv.index('--write') + 1]
        assert not os.path.exists(write), 'refuses to overwrite ' + write
    src = round30_harness()
    new = derive(src)
    assert new == derive(round30_harness()), 'the second derivation differs'
    a, b = src.split('\n'), new.split('\n')
    removed = [l for l in a if l not in new]
    added = [l for l in b if l not in src]
    tmp = None
    if write is None:
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix='.sh')
        os.write(fd, new.encode('utf-8'))
        os.close(fd)
    else:
        fd = os.open(write, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(new)
        assert open(write, encoding='utf-8').read() == new, 'read-back'
        tmp = write
    r = subprocess.run(['bash', '-n', tmp], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    if write is None:
        os.remove(tmp)
    print('derived harness: %d lines (source %d); %d lines removed, %d added; bash -n passes; sha256 %s%s' % (
        len(b), len(a), len(removed), len(added), hashlib.sha256(new.encode('utf-8')).hexdigest(),
        '' if write is None else '; WROTE ' + write))
    return 0


if __name__ == '__main__':
    sys.exit(main())
