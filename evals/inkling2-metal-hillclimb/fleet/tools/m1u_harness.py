#!/usr/bin/python3
"""m1u_harness.py - the harness of the M1 Ultra no-speculation climb (M1U-NS, Part A 'Round 36' of record/FLEET.md, registered
2026-12-11T18:56:16Z BEFORE the harness): the round-30 run_ab_sync.sh with two changes.

1. INKLING2_WARMUP_MIN (minutes; default 0 = the round-30 behaviour): a sustained warm-up right before the timed phase - bin-old and
   bin-new alternating, depth 0 then depth 7, tags warmup-sustain-<arm>-d<depth>-<n> (warm-ups, never arms).
2. A `state` log line before and after every run: the three load averages, the limits macOS reports (pmset -g therm) and the three
   processes with the highest CPU use (name and per cent only); after the run also its wall time.

usage: m1u_harness.py [--write <path>]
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

NODE_STATE = (
    '# round 36: the state of the node next to a run - the load averages, the limits macOS reports (nothing when it reports none) and the\n'
    '# three processes with the highest CPU use at that moment (name and per cent only, never a command line).\n'
    'node_state() {\n'
    '  printf \'load %s | therm %s | top %s\' "$(uptime | sed \'s/.*load averages*: //\')" \\\n'
    '    "$(pmset -g therm 2>/dev/null | grep -E \'Limit|Available_CPUs\' | sed \'s/^ *//; s/  */ /g\' | tr \'\\n\' \';\')" \\\n'
    '    "$(ps -Ao pcpu=,comm= -r 2>/dev/null | head -3 | awk \'{c=$1; $1=""; n=split($0, a, "/"); printf "%s %s; ", c, a[n]}\')"\n'
    '}\n')
SUSTAIN = (
    '# ---- optional sustained warm-up (round 36): the node under continuous load right before the timed phase ----------------\n'
    '# INKLING2_WARMUP_MIN (minutes, default 0 = none): after the warm-up above, bin-old and bin-new alternate - depth 0, then\n'
    '# depth 7 - until at least that long has passed (tags warmup-sustain-<arm>-d<depth>-<n>: warm-ups, never arms), so the\n'
    '# timed runs start from the sustained state of the node and not from its first minutes of load.\n'
    'WARM_MIN="${INKLING2_WARMUP_MIN:-0}"\n'
    '[[ "$WARM_MIN" =~ ^[0-9]+$ ]] || { log "FATAL: bad INKLING2_WARMUP_MIN \'$WARM_MIN\'"; exit 1; }\n'
    'if [[ "$WARM_MIN" -gt 0 ]]; then\n'
    '  ws0=$SECONDS; wn=0\n'
    '  while [[ $(( SECONDS - ws0 )) -lt $(( WARM_MIN * 60 )) ]]; do\n'
    '    wn=$(( wn + 1 ))\n'
    '    for d in 0 7; do\n'
    '      run_bench "$SERVER_OLD" "warmup-sustain-old-d$d-$wn" "$d" "$OLD_ENV" || log "sustained warm-up failed (ignored)"\n'
    '      k=0\n'
    '      while [[ "$k" -lt "$NV" ]]; do\n'
    '        lab="${VLABELS[$k]}"\n'
    '        run_bench "$SERVER_NEW" "warmup-sustain-$lab-d$d-$wn" "$d" "${VENVS[$k]}" || log "sustained warm-up failed (ignored)"\n'
    '        k=$(( k + 1 ))\n'
    '      done\n'
    '    done\n'
    '  done\n'
    '  log "sustained warm-up: $(( SECONDS - ws0 )) s over $wn rounds (>= ${WARM_MIN} min)"\n'
    'fi\n\n')

# (old, new): each `old` must occur exactly once in the round-30 harness
EDITS = [
    ('#   INKLING2_PRESTAGE_DIR=<dir> : after the sha256 check the harness clones both GGUFs into this node-local cache\n',
     '#   INKLING2_WARMUP_MIN=<minutes> : (round 36) a sustained warm-up right before the timed phase - default 0 = none\n'
     '#   INKLING2_PRESTAGE_DIR=<dir> : after the sha256 check the harness clones both GGUFs into this node-local cache\n'),
    ('log() { printf \'[%s] %s\\n\' "$(date -u +%H:%M:%S)" "$*"; }\n',
     'log() { printf \'[%s] %s\\n\' "$(date -u +%H:%M:%S)" "$*"; }\n\n' + NODE_STATE),
    ('  log "bench $tag ($(basename "$(dirname "$server")") depth $depth${xenv:+ env $xenv}) load: $(uptime | sed \'s/.*load averages*: //\')"\n',
     '  log "bench $tag ($(basename "$(dirname "$server")") depth $depth${xenv:+ env $xenv}) load: $(uptime | sed \'s/.*load averages*: //\')"\n'
     '  local _t0=$SECONDS\n'
     '  log "state before $tag: $(node_state)"\n'),
    ('      log "$tag FAILED"; tail -n 5 "$OUT/result-$tag.json"; return 1; }\n  return 0\n}\n',
     '      log "$tag FAILED"; tail -n 5 "$OUT/result-$tag.json"; return 1; }\n'
     '  log "state after $tag: $(( SECONDS - _t0 )) s; $(node_state)"\n  return 0\n}\n'),
    ('# the arms, interleaved (old, then every candidate variant), to cancel node drift\n', SUSTAIN +
     '# the arms, interleaved (old, then every candidate variant), to cancel node drift\n'),
]
# lines that must be present exactly once in the derived harness
ANCHORS = ['node_state() {', 'log "state before $tag: $(node_state)"',
           'log "state after $tag: $(( SECONDS - _t0 )) s; $(node_state)"', 'WARM_MIN="${INKLING2_WARMUP_MIN:-0}"',
           'run_bench "$SERVER_OLD" "warmup-sustain-old-d$d-$wn" "$d" "$OLD_ENV"',
           'run_bench "$SERVER_NEW" "warmup-sustain-$lab-d$d-$wn" "$d" "${VENVS[$k]}"',
           'log "sustained warm-up: $(( SECONDS - ws0 )) s over $wn rounds (>= ${WARM_MIN} min)"',
           '# the arms, interleaved (old, then every candidate variant), to cancel node drift',
           'run_bench "$SERVER_OLD" "old-d7$r" 7 "$OLD_ENV" || FAIL=1', 'run_bench "$SERVER_OLD" "old-d0$r" 0 "$OLD_ENV" || FAIL=1']


def derive(src):
    out = src
    for old, new in EDITS:
        assert out.count(old) == 1, ('edit anchor', out.count(old), old[:70])
        out = out.replace(old, new)
    assert all(out.count(a) == 1 for a in ANCHORS), [a for a in ANCHORS if out.count(a) != 1]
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
