#!/usr/bin/python3
"""Derive the round-31 harness from the round-30 harness (run_ab_sync.sh, the round-30 bundle's copy).

Only three functional differences, each anchored on text that must occur exactly once:
  1. the header comment (the round-30 description) -> the round-31 description;
  2. BASE_PATCHES (INKLING2_BASE_PATCHES) defined beside PATCHES and applied in order before the OLD build;
  3. log_tree: the tree hash of the source tree is logged before each build (a private index file; the
     checkout's own index is not touched) - evidence only, no effect on the build.
Protocol, settle, validity and collection are unchanged. Usage: make_harness.py <origin.sh> <dest.sh>
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
L = open(src, encoding='utf-8').read()
assert L.endswith('\n')
X = L.split('\n')
assert X[-1] == ''
X = X[:-1]


def one(pred, what):
    idx = [i for i, l in enumerate(X) if pred(l)]
    assert len(idx) == 1, (what, idx)
    return idx[0]


# 1. the header: from the round-30 title line through the 'Derived from run_ab_m5pro15.sh' sentence
a = one(lambda l: l.startswith('# Round 30, the sync bench (2026-12-10). OLD = main as it stands'), 'header start')
b = one(lambda l: l == '# matches the repository\'s own drafter (dspark*.cpp). Protocol, settle, validity and collection are unchanged.', 'header end')
assert b == a + 7, (a, b)   # eight header lines, 2..9 of the origin
X[a:b + 1] = [
    '# Round 31, the remaining port (2026-12-10). OLD = the round-30 stack: main\'s tree at the pinned revision',
    '# (main\'s llama.cpp pin + main\'s own patch queue, prepared by scripts/prepare-llama.sh pinned) + the twenty-eight',
    '# entries of round 30 applied in order before the first build (INKLING2_BASE_PATCHES: the fourteen campaign queue',
    '# entries that main lacks, then the fourteen kept fleet bundle patches; tree 07e94090b239eec7285cff5b3bf5d3b8e97a3e1e).',
    '# NEW = the same tree + INKLING2_PATCHES in order: the seven fleet patches ported onto that tree (series, widthlog,',
    '# slotorder, devtokens, devtokens-default, nologits, nologits-default; tree 7a8e2fde2a8942cda12ffd70e1fc1b190b41678b).',
    '# Derived from run_ab_sync.sh (round 30): the base list INKLING2_BASE_PATCHES is applied before the OLD build and',
    '# the source tree hash is logged before each build. Record names keep the harness convention: old-d7 is the',
    '# registered arm `sync`, new-<label>-d7 (INKLING2_NEW_ENV "full:") is the registered arm `full`. Protocol, settle,',
    '# validity and collection are unchanged.',
]

# 2. the base list, defined beside PATCHES
i = one(lambda l: l.startswith('PATCHES="${INKLING2_PATCHES:-}"'), 'PATCHES definition')
X.insert(i + 1, 'BASE_PATCHES="${INKLING2_BASE_PATCHES:-}"  # base patch file names in $WORK, applied in order before the OLD build')

# 3. log_tree, defined before build_server
i = one(lambda l: l.startswith('build_server() { # dest-dir mode(clean|incremental)'), 'build_server')
X[i:i] = [
    'log_tree() { # label - the tree hash of the source tree as it stands (a private index file; the checkout\'s own',
    '           # index is not touched). Evidence only: nothing below reads it.',
    '  local idx="$OUT/.tree-index.$$" t',
    '  rm -f "$idx"',
    '  GIT_INDEX_FILE="$idx" git -C .deps/llama.cpp read-tree HEAD > /dev/null 2>&1 || true',
    '  GIT_INDEX_FILE="$idx" git -C .deps/llama.cpp add -A > /dev/null 2>&1 || true',
    '  t="$(GIT_INDEX_FILE="$idx" git -C .deps/llama.cpp write-tree 2>/dev/null || echo UNKNOWN)"',
    '  rm -f "$idx"',
    '  log "source tree ($1): $t"',
    '}',
    '',
]

# 2b. the base patches before the OLD build; 3b. the tree log before each build
i = one(lambda l: l == 'log "OLD = the repository\'s own queue at the pinned revision (no bundle patches in the base)"', 'OLD log')
X[i:i + 1] = [
    'log "OLD = the repository\'s own queue at the pinned revision + the base patches ($(echo $BASE_PATCHES | wc -w | tr -d \' \') files, INKLING2_BASE_PATCHES)"',
    'for p in $BASE_PATCHES; do',
    '  log "applying the base patch $p"',
    '  apply_patch "$p" "base"',
    'done',
    'log_tree "base - the OLD build (arm sync)"',
]
i = one(lambda l: l == '  log "building the candidate server (incremental: same build tree)"', 'NEW build log')
X.insert(i, '  log_tree "base + candidate - the NEW build (arm full)"')

assert 'BASE_PATCHES' in '\n'.join(X) and X.count('log_tree "base - the OLD build (arm sync)"') == 1
out = '\n'.join(X) + '\n'
open(dst, 'w', encoding='utf-8').write(out)
import os
os.chmod(dst, 0o755)
print('written %s: %d lines (origin %d)' % (dst, len(X), L.count('\n')))
