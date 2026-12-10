#!/usr/bin/env bash
# Round-30 local correctness check (M5 Max): main's tree (main's queue at the pinned revision) + the fourteen
# campaign queue entries + the fourteen kept bundle patches, exactly as the job applies them.
# Build and correctness only - the local tokens/s never count (the campaign's standing rule).
# Log: sync-local/correctness.log (the harness log); arms old-d7 + new-sync-d7, 1 rep, settle skipped.
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/sync-local"
SK="$S/sync-main"
BID="${1:-e2416e016c21}"
B="$S/recovery-src/bundles/$BID"
SPEC="$S/recovery-src/specs/r30-sync-m5pro-a.json"
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.patch "$B"/*.py "$B"/*.sh "$B"/archive.txt "$L/work/"
# the patch list and the harness name are read from the real spec (never retyped)
PATCHES="$(/usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); s=d.get("spec",d); print(s["runtime"]["env"]["INKLING2_PATCHES"])' "$SPEC")"
HARNESS="$(/usr/bin/python3 -c 'import json,sys,re; d=json.load(open(sys.argv[1])); s=d.get("spec",d); print(re.findall(r"bash \"\$WORK/(\S+\.sh)\"", s["runtime"]["command"])[0])' "$SPEC")"
cd "$SK" || exit 90
# main's own queue: the checkout carries the merged queue, the job under test pins db181d1a (main's queue)
export LLAMA_PATCH_DIR="$SK/.deps/main-patches/llama_cpp/patches" LLAMA_PIN_FILE="$SK/.deps/main-patches/llama_cpp/upstream.txt"
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_PATCHES="$PATCHES"
export INKLING2_NEW_ENV="sync:" INKLING2_OLD_ENV=""
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="fleet-r30-sync-local"
echo "sync-local: start $(date -u +%FT%TZ) bundle $BID harness $HARNESS patches $(echo $PATCHES | wc -w | tr -d ' ')"
bash "$L/work/$HARNESS"
rc=$?
echo "sync-local: harness rc=$rc end $(date -u +%FT%TZ)"
exit $rc
