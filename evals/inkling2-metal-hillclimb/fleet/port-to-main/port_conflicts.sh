#!/usr/bin/env bash
# Size the conflicts: walk the stack cumulatively; for each conflicting patch leave
# the 3-way result with markers in place, count conflict hunks per file, record, reset.
set -u
SK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
L="$SK/.deps/llama.cpp"
B="${BUNDLE_DIR:-/Users/jdumay/skippy-fleet-hillclimb/recovery-src/bundles/8f4a1385f678}"
OUT="$SK/PORT-CONFLICTS.txt"
STACK="series widthlog opprofile fusionstats chunking unfused classrun fusion3d widebin slotorder ctltanh relbias mixtail convstore iq2kernel-cgoh iq2xxs-m1-default devtokens devtokens-default nologits nologits-default iq2xxs-m2-default"
git -C "$L" am --abort >/dev/null 2>&1 || true
git -C "$L" reset -q --hard sync-base
git -C "$L" clean -fdxq
: > "$OUT"
for p in $STACK; do
  f="$B/dspark-$p.patch"
  log="$(mktemp)"
  if git -C "$L" apply --3way "$f" >"$log" 2>&1; then
    git -C "$L" add -A
    git -C "$L" -c user.name=port-test -c user.email=port-test@local commit -q -m "port-test: dspark-$p"
    echo "$p: applied" >> "$OUT"
  else
    n=0
    for file in $(git -C "$L" diff --name-only --diff-filter=U); do
      c=$(grep -c '^<<<<<<< ' "$L/$file" 2>/dev/null || echo 0)
      echo "    $file: $c conflict hunks" >> "$OUT"
      n=$((n+c))
    done
    rej=$(grep -c -E 'does not exist in index|lacks the necessary blob' "$log")
    echo "$p: CONFLICT ($n hunks${rej:+, $rej missing-preimage errors})" >> "$OUT"
    git -C "$L" reset -q --hard HEAD; git -C "$L" clean -fdxq
  fi
  rm -f "$log"
done
git -C "$L" reset -q --hard sync-base
git -C "$L" clean -fdxq
cat "$OUT"
