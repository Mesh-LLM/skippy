#!/usr/bin/env bash
# Port feasibility test: apply the kept fleet stack (bundle 8f4a1385f678 base list,
# in harness order) on the main-pinned, queue-applied llama.cpp tree, cumulatively.
# Read-only with respect to the skippy repo; resets the llama.cpp tree at the end.
# Writes PORT-TEST-PARITY.txt + port-logs/<patch>.log next to this script.
set -u
SK="/Users/jdumay/skippy-fleet-hillclimb/sync-main"
L="/Users/jdumay/skippy-fleet-hillclimb/sync-main/.deps/llama-parity"
B="${BUNDLE_DIR:-/Users/jdumay/skippy-fleet-hillclimb/recovery-src/bundles/8f4a1385f678}"
OUT="$SK/PORT-TEST-PARITY.txt"
LOGS="$SK/port-logs-parity"
mkdir -p "$LOGS"
STACK="series widthlog opprofile fusionstats chunking unfused classrun fusion3d widebin slotorder ctltanh relbias mixtail convstore iq2kernel-cgoh iq2xxs-m1-default devtokens devtokens-default nologits nologits-default iq2xxs-m2-default"
git -C "$L" am --abort >/dev/null 2>&1 || true
git -C "$L" reset -q --hard HEAD
git -C "$L" clean -fdxq
BASE="$(git -C "$L" rev-parse HEAD)"
git -C "$L" tag -f parity-base "$BASE" >/dev/null
: > "$OUT"
ok=0; conf=0; rej=0
for p in $STACK; do
  f="$B/dspark-$p.patch"
  log="$LOGS/$p.log"
  if git -C "$L" apply --3way "$f" >"$log" 2>&1; then
    r=APPLIED
  elif grep -q '^Applied patch .* with conflicts\.' "$log" || [ -n "$(git -C "$L" diff --name-only --diff-filter=U)" ]; then
    r=CONFLICT
  else
    r=REJECT
  fi
  files="$(git -C "$L" diff --name-only --diff-filter=U | tr '\n' ' ')"
  echo "$p: $r${files:+  conflicts: $files}" | tee -a "$OUT"
  case "$r" in
    APPLIED)
      ok=$((ok+1))
      git -C "$L" add -A
      git -C "$L" -c user.name=port-test -c user.email=port-test@local commit -q -m "port-test: dspark-$p"
      ;;
    CONFLICT)
      conf=$((conf+1))
      git -C "$L" reset -q --hard HEAD; git -C "$L" clean -fdxq
      ;;
    REJECT)
      rej=$((rej+1))
      grep -E 'error:|patch failed|does not exist|lacks the necessary' "$log" | head -8 | sed 's/^/    /' | tee -a "$OUT"
      git -C "$L" reset -q --hard HEAD; git -C "$L" clean -fdxq
      ;;
  esac
done
echo "--- applied=$ok conflict=$conf reject=$rej (base $BASE)" | tee -a "$OUT"
git -C "$L" reset -q --hard "$BASE"
git -C "$L" clean -fdxq
echo "tree reset to $BASE"
