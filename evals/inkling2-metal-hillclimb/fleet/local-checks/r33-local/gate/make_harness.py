#!/usr/bin/python3
"""Derive the round-33 harness (run_ab_prbench.sh) from the round-30 harness (run_ab_sync.sh, the round-30 bundle's copy).

Five functional differences, each anchored on text that must occur exactly once:
  1. the header comment: what the two binaries are (main / this change), the four arms;
  2. WITH_D0 fixed to 1 (the depth-0 arms always run);
  3. build_server(): a source dir, a build tree of its own and a dest dir (nothing is shared between the two binaries);
  4. the build section: two prepared trees from one checkout - this change = the checkout's own queue; main = that queue
     without the fourteen entries this change adds (each removed by its exact name after its sha256 is checked), prepared in a
     local clone by the repository's own scripts/prepare-llama.sh - each checked against its recorded tree hash; no bundle
     patch may take part; the two binaries must differ;
  5. exactly one candidate arm ("change:", no extra environment on either server); both servers are warmed at both depths.
Protocol, settle, validity and collection are unchanged.
usage: make_harness.py <origin.sh> <dest.sh> [--rev <commit>]
       (the fourteen entries and their sha256 are read from the review branch at <commit>, default HEAD of sync-main)
"""
import hashlib
import os
import subprocess
import sys

SYNC = '/Users/jdumay/skippy-fleet-hillclimb/sync-main'
SRC, DST = sys.argv[1], sys.argv[2]
REV = sys.argv[sys.argv.index('--rev') + 1] if '--rev' in sys.argv else 'HEAD'
NEW_TREE = '30f38176c332305cfc71163bb3dc57094c3a7b94'   # main's pin + the checkout's queue (the review branch at REV)
OLD_TREE = '24461faebf6bca11599060534b7c19688c0c3bab'   # main's pin + main's queue
PIN = '918fe468dbaae80bcdaf975c1b368023f2578ead'
ENTRIES = [
    'patches/0089-metal-fuse-row-l2-clip-chains.patch',
    'patches/0090-cmake-stamp-metallib-checksum-into-embed-wrapper.patch',
    'patches/0091-metal-fuse-convolve-residue.patch',
    'patches/0092-metal-fuse-attention-output-gate.patch',
    'patches/0093-metal-absorb-clip-row-reduction.patch',
    'patches/0094-metal-fuse-situ-epilogue.patch',
    'patches/0095-metal-fuse-full-situ-activation.patch',
    'patches/0096-metal-fuse-control-epilogue.patch',
    'patches/0097-metal-fuse-mix-concat-cascade.patch',
    'patches/0098-metal-mul-mv-id-tuning-knobs.patch',
    'patches/0099-metal-soa-read-path-for-repacked-iq4-nl-experts.patch',
    'patches/model_support/0033-models-batch-inkling2-ctrl-gf.patch',
    'patches/model_support/0034-models-batch-inkling2-attn-projections.patch',
    'patches/model_support/0035-models-repack-inkling2-iq4-nl-experts-for-the-soa-gemv.patch',
]
digests = {}
for rel in ENTRIES:
    b = subprocess.run(['git', '-C', SYNC, 'show', '%s:llama_cpp/%s' % (REV, rel)], check=True, capture_output=True).stdout
    digests[rel] = hashlib.sha256(b).hexdigest()

L = open(SRC, encoding='utf-8').read()
assert L.endswith('\n')
X = L.split('\n')
assert X[-1] == ''
X = X[:-1]


def one(pred, what):
    idx = [i for i, l in enumerate(X) if pred(l)]
    assert len(idx) == 1, (what, idx)
    return idx[0]


# 1. the header: the round-30 description (eight lines) -> the round-33 description
a = one(lambda l: l.startswith('# Round 30, the sync bench (2026-12-10). OLD = main as it stands'), 'header start')
b = one(lambda l: l == '# matches the repository\'s own drafter (dspark*.cpp). Protocol, settle, validity and collection are unchanged.', 'header end')
assert b == a + 7, (a, b)
X[a:b + 1] = [
    '# Round 33, the PR table bench (2026-12-10). OLD = main: main\'s llama.cpp pin + main\'s own patch queue - the pin file and',
    '# the patch queue of this checkout without the fourteen entries this change adds. NEW = this change: the same pin + the',
    '# checkout\'s whole queue (main\'s queue + the fourteen entries), what scripts/prepare-llama.sh pinned prepares from the',
    '# review branch. No bundle patch takes part (INKLING2_PATCHES and INKLING2_BASE_PATCHES must be empty); each tree is prepared',
    '# through the repository\'s own script, checked against its recorded tree hash and built in a build tree of its own.',
    '# Four arms, interleaved INKLING2_ARM_REPS times: old-d7 (main, with speculation), new-change-d7 (this change, with',
    '# speculation), new-change-d0 (this change, target only = no speculation), old-d0 (main, no speculation).',
    '# Derived from run_ab_sync.sh (round 30): the build section and build_server() (source dir, build tree and dest dir of its',
    '# own for each binary), WITH_D0 fixed to 1, one candidate arm exactly, warm-ups of both binaries at both depths.',
    '# Protocol, settle, validity and collection are unchanged.',
]
# the rounds 1-11 description of OLD / NEW (stale since round 30) -> what the two binaries are here
c = one(lambda l: l.startswith('# In-job driver: one A/B on a Mac mini M5 Pro 48 GB'), 'driver start')
d = one(lambda l: l == '#         (new-<label>-d7) on the same candidate binary.', 'driver end')
assert d == c + 10, (c, d)
X[c:d + 1] = [
    '# In-job driver: one A/B on a lab node (the fleet: M1 Ultra, M2 Air, M3 Ultra, two M5 Pro, M6).',
    '#   OLD = main\'s tree (bin-old); NEW = this change\'s tree (bin-new). INKLING2_NEW_ENV "label:K=V K=V" gives one arm',
    '#         per variant (new-<label>-d7, and with the depth-0 arms new-<label>-d0) on the candidate binary, the K=V pairs',
    '#         exported for the candidate\'s server process only; INKLING2_OLD_ENV does the same for OLD.',
]

# 2. the depth-0 arms always run
i = one(lambda l: l.startswith('WITH_D0="${INKLING2_AB_D0:-0}"'), 'WITH_D0')
X[i] = 'WITH_D0=1   # round 33: the depth-0 arms always run (INKLING2_AB_D0 is not read)'

# 3. build_server: a source dir, a build tree of its own and a dest dir
a = one(lambda l: l.startswith('build_server() { # dest-dir mode(clean|incremental)'), 'build_server')
b = next(j for j in range(a + 1, len(X)) if X[j] == '}')
assert not any(l.startswith('build_server()') for l in X[b + 1:])
X[a:b + 1] = '''build_server() { # src-dir build-dir dest-dir - a clean build tree of its own for each binary; nothing is shared
  local name; name="$(basename "$3")"
  rm -rf "$2"
  cmake -S "$1" -B "$2" \\
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_UI_GZIP=OFF \\
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_METAL=ON \\
    -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ \\
    > "$OUT/cmake-$name.log" 2>&1 || { log "FATAL: cmake configure failed ($name)"; tail -n 30 "$OUT/cmake-$name.log"; exit 1; }
  grep -q 'dspark' "$2/src/CMakeFiles/llama.dir/build.make" || {
    log "FATAL: the drafter source is not in the build ($name)"; exit 1; }
  cmake --build "$2" --target llama-server -j 8 \\
    > "$OUT/build-$name.log" 2>&1 || { log "FATAL: build failed ($name)"; tail -n 30 "$OUT/build-$name.log"; exit 1; }
  mkdir -p "$3"
  cp "$2/bin/llama-server" "$3/" || exit 1
  cp "$2/bin/"*.dylib "$3/" 2>/dev/null || true
  # make the copy self-contained: its dylibs must load from its own directory,
  # never from the build tree that the next build overwrites
  local f rp
  for f in "$3"/*; do
    # drop every rpath the linker wrote (the build tree; the path may contain
    # spaces, so the list is read line by line), then add the copy's own directory
    while IFS= read -r rp; do
      [[ -n "$rp" ]] && install_name_tool -delete_rpath "$rp" "$f" 2>/dev/null
    done < <(otool -l "$f" | grep -A2 LC_RPATH | grep ' path ' | sed 's/.* path //; s/ (offset.*//')
    install_name_tool -add_rpath @loader_path "$f" || { log "FATAL: rpath rewrite failed for $f"; exit 1; }
  done
  local resolved phys
  resolved="$(cd "$3" && DYLD_PRINT_LIBRARIES=1 ./llama-server --version 2>&1 | grep -m1 'libggml-metal' || true)"
  phys="$(cd "$3" && pwd -P)"
  log "rpath check $name: ${resolved:-NO METAL DYLIB IN THE LOAD LOG}"
  case "$resolved" in
    *"$3"*|*"$phys"*) ;;
    *) log "FATAL: $3/llama-server does not load its own libggml-metal (rpaths: $(otool -l "$3/llama-server" | grep -A2 LC_RPATH | grep ' path ' | tr '\\n' ';'))"; exit 1 ;;
  esac
}'''.split('\n')

# 4. the build section: two prepared trees from one checkout
a = one(lambda l: l.startswith('# ---- build: the fixed stack and the candidate - from the same tree'), 'build section start')
b = one(lambda l: l == 'log "new server: $SERVER_NEW (env: ${NEW_ENV:-none})"', 'build section end')
NEW = []
NEW += '''# ---- build: two source trees from one checkout - main and this change ----------------------------------
# Round 33 compares this change (the patch queue of the review branch) with main. Nothing from a bundle enters either
# tree: INKLING2_PATCHES and INKLING2_BASE_PATCHES must be empty. The repository's own scripts/prepare-llama.sh prepares
# both trees (pinned, the same pin file):
#   this change = the checkout's queue as it stands: main's queue + the fourteen entries this change adds;
#   main        = that queue without the fourteen entries, each removed by its exact name after its sha256 is checked, and
#                 without their lines in model_support/series - prepared in a local clone of the checkout's llama.cpp.
# One queue on one pin gives one tree, so each prepared tree is checked against the tree hash recorded from the same
# preparation before the jobs were submitted. The two servers are built in build trees of their own.
[[ -z "$PATCHES" ]] || { log "FATAL: INKLING2_PATCHES is not empty: round 33 builds the two queues alone"; exit 1; }
[[ -z "${INKLING2_BASE_PATCHES:-}" ]] || { log "FATAL: INKLING2_BASE_PATCHES is not empty: round 33 builds the two queues alone"; exit 1; }
[[ "$ENV_ONLY" == "0" ]] || { log "FATAL: INKLING2_AB_ENV_ONLY must be 0"; exit 1; }
NEW_TREE="__NEW_TREE__"   # main's pin + the checkout's queue
OLD_TREE="__OLD_TREE__"   # main's pin + main's queue
tree_of() { # dir - the tree hash of the working tree as it stands (a private index file; the checkout's own index is not touched)
  local idx="$OUT/.tree-index.$$" t
  rm -f "$idx"
  GIT_INDEX_FILE="$idx" git -C "$1" read-tree HEAD > /dev/null 2>&1 || true
  GIT_INDEX_FILE="$idx" git -C "$1" add -A > /dev/null 2>&1 || true
  t="$(GIT_INDEX_FILE="$idx" git -C "$1" write-tree 2>/dev/null || echo UNKNOWN)"
  rm -f "$idx"
  printf '%s\\n' "$t"
}
log "skippy checkout: $(git rev-parse HEAD)"
log "preparing this change's tree: the repository's own queue at the pinned revision"
if ! bash scripts/prepare-llama.sh pinned > "$OUT/prepare.log" 2>&1; then
  log "FATAL: prepare-llama failed (this change)"; tail -n 30 "$OUT/prepare.log"; exit 1
fi
tree_new="$(tree_of .deps/llama.cpp)"
log "this change: prepared tip $(git -C .deps/llama.cpp rev-parse HEAD), source tree $tree_new, $(git -C .deps/llama.cpp rev-list --count __PIN__..HEAD) entries on the pin"
[[ "$tree_new" == "$NEW_TREE" ]] || { log "FATAL: this change's prepared tree is not the recorded one ($NEW_TREE)"; exit 1; }
MAINQ="$OUT/main-queue/llama_cpp"
rm -rf "$OUT/main-queue"
python3 - llama_cpp "$MAINQ" <<'PYQ' || exit 1
import hashlib, os, shutil, sys
root, dst = sys.argv[1], sys.argv[2]
# the fourteen entries this change adds: path under llama_cpp/ -> sha256 of the committed file
NEW = {
__DIGESTS__}
shutil.copytree(root, dst)
for rel, want in sorted(NEW.items()):
    p = os.path.join(dst, rel)
    got = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    if got != want:
        sys.exit('%s: sha256 %s is not the committed one %s' % (rel, got, want))
    os.remove(p)
series = os.path.join(dst, 'patches/model_support/series')
lines = open(series).read().split('\\n')
gone = {os.path.basename(r) for r in NEW if r.startswith('patches/model_support/')}
keep = [l for l in lines if os.path.basename(l.strip()) not in gone]
assert len(lines) - len(keep) == len(gone) == 3, (len(lines), len(keep))
open(series, 'w').write('\\n'.join(keep))
print('main queue: removed %d entries and %d series lines' % (len(NEW), len(lines) - len(keep)))
PYQ
n_core="$(find "$MAINQ/patches" -maxdepth 1 -type f -name '*.patch' | wc -l | tr -d ' ')"
n_ms="$(find "$MAINQ/patches/model_support" -maxdepth 1 -type f -name '*.patch' | wc -l | tr -d ' ')"
n_gen="$(find "$MAINQ/patches/generated" -maxdepth 1 -type f -name '*.patch' | wc -l | tr -d ' ')"
log "main's queue: $n_core top-level entries, $n_ms model_support, $n_gen generated"
[[ "$n_core" == "88" && "$n_ms" == "32" && "$n_gen" == "81" ]] || { log "FATAL: main's queue does not have the expected 88 / 32 / 81 entries"; exit 1; }
log "preparing main's tree: main's pin file and main's queue, in a local clone of the checkout's llama.cpp"
git clone --quiet --no-checkout .deps/llama.cpp "$OUT/llama-main" || { log "FATAL: the local clone for main's tree failed"; exit 1; }
if ! LLAMA_PATCH_DIR="$MAINQ/patches" LLAMA_PIN_FILE="$MAINQ/upstream.txt" LLAMA_WORKDIR="$OUT/llama-main" \\
     bash scripts/prepare-llama.sh pinned > "$OUT/prepare-main.log" 2>&1; then
  log "FATAL: prepare-llama failed (main)"; tail -n 30 "$OUT/prepare-main.log"; exit 1
fi
tree_old="$(tree_of "$OUT/llama-main")"
log "main: prepared tip $(git -C "$OUT/llama-main" rev-parse HEAD), source tree $tree_old, $(git -C "$OUT/llama-main" rev-list --count __PIN__..HEAD) entries on the pin"
[[ "$tree_old" == "$OLD_TREE" ]] || { log "FATAL: main's prepared tree is not the recorded one ($OLD_TREE)"; exit 1; }
log "building main's server"
build_server "$OUT/llama-main" "$OUT/build-old" "$OUT/bin-old"
log "building this change's server"
build_server "$PWD/.deps/llama.cpp" "$OUT/build-new" "$OUT/bin-new"
SERVER_OLD="$OUT/bin-old/llama-server"
SERVER_NEW="$OUT/bin-new/llama-server"
[[ -x "$SERVER_OLD" && -x "$SERVER_NEW" ]] || { log "FATAL: a server binary is missing"; exit 1; }
CHANGED=0
for b in $( { (cd "$OUT/bin-old" && ls) ; (cd "$OUT/bin-new" && ls) ; } | sort -u ); do
  if [[ ! -f "$OUT/bin-old/$b" ]]; then log "only in this change's build: $b"; CHANGED=1
  elif [[ ! -f "$OUT/bin-new/$b" ]]; then log "only in main's build: $b"; CHANGED=1
  elif cmp -s "$OUT/bin-old/$b" "$OUT/bin-new/$b"; then log "the same bytes in both builds: $b"
  else log "different bytes in the two builds: $b"; CHANGED=1; fi
done
[[ "$CHANGED" == "1" ]] || { log "FATAL: the two queues built the same binaries (bin-new == bin-old)"; exit 1; }
log "the binaries differ: bin-old is main's build, bin-new is this change's build"'''.split('\n')
NEW += [
    'log "old server: $SERVER_OLD"',
    'log "new server: $SERVER_NEW (env: ${NEW_ENV:-none})"',
]
block = '\n'.join(NEW)
block = block.replace('__NEW_TREE__', NEW_TREE).replace('__OLD_TREE__', OLD_TREE).replace('__PIN__', PIN)
block = block.replace('__DIGESTS__', '\n'.join("    '%s': '%s'," % (rel, digests[rel]) for rel in ENTRIES) + '\n')
X[a:b + 1] = block.split('\n')

# 5. exactly one candidate arm, no environment on either server
i = one(lambda l: l == 'NV=${#VENVS[@]}', 'NV')
X[i + 1:i + 1] = [
    '[[ "$NV" == "1" && "${VLABELS[0]:-}" == "change" && -z "${VENVS[0]:-}" ]] || {',
    '  log "FATAL: round 33 runs exactly one candidate arm, labelled change, with no extra environment (INKLING2_NEW_ENV=\\"change:\\")"; exit 1; }',
    '[[ -z "$OLD_ENV" ]] || { log "FATAL: INKLING2_OLD_ENV must be empty: round 33 compares the two queues alone"; exit 1; }',
]
# 5b. the warm-ups of this change at depth 0 and of main at both depths
i = one(lambda l: l == '# the arms, interleaved (old, then every candidate variant), to cancel node drift', 'arms comment')
X[i:i] = '''# round 33: this change at depth 0 and main at both depths get the same warm-up before their first timed run
k=0
while [[ "$k" -lt "$NV" ]]; do
  lab="${VLABELS[$k]}"; wt="warmup-d0"; [[ -n "$lab" ]] && wt="warmup-$lab-d0"
  run_bench "$SERVER_NEW" "$wt" 0 "${VENVS[$k]}" || log "warm-up failed (ignored)"
  k=$((k + 1))
done
run_bench "$SERVER_OLD" "warmup-old" 7 "$OLD_ENV" || log "warm-up failed (ignored)"
run_bench "$SERVER_OLD" "warmup-old-d0" 0 "$OLD_ENV" || log "warm-up failed (ignored)"
'''.split('\n')[:-1]

TEXT = '\n'.join(X)
assert TEXT.count('[[ -z "${INKLING2_BASE_PATCHES:-}" ]]') == 1 and TEXT.count('WITH_D0=1') == 1 \
    and TEXT.count('apply_patch "$p" "candidate"') == 0, (TEXT.count('INKLING2_BASE_PATCHES'), TEXT.count('WITH_D0=1'), TEXT.count('apply_patch "$p" "candidate"'))
assert not any('llama-build"' in l for l in X if 'cmake' in l) and X.count('log "the binaries differ: bin-old is main\'s build, bin-new is this change\'s build"') == 1
out = '\n'.join(X) + '\n'
open(DST, 'w', encoding='utf-8').write(out)
os.chmod(DST, 0o755)
print('written %s: %d lines (origin %d); the fourteen entries read from %s' % (DST, len(X), L.count('\n'), REV[:8]))
