#!/usr/bin/env bash
# Round-31 local gate (registered in Part A before any code): the round-30 stack (arm `sync` = the harness's old-d7)
# against the same tree + the seven ported patches (arm `full` = new-full-d7), with the real patch lists.
#   MODE=repo  (the JOB's configuration, the default): the checkout's own queue (llama_cpp/patches of the review branch:
#              prepare-llama.sh pinned applies the whole queue: the top-level files = main's queue + the eleven core
#              campaign entries, and model_support/ = main's + the three campaign entries; patched tip 41900c97) and
#              INKLING2_BASE_PATCHES = the round-30 list minus those fourteen names = the fourteen portable patches.
#              The fourteen queue files (eleven top-level, three under model_support/) must be byte-identical to the
#              round-30 bundle's (P2). A first attempt of 21:30Z with the three model_support entries in the base failed
#              at once (`0033 ... does not apply`: the queue had already applied them) - nothing was built.
#   MODE=mainq (the first run of 21:21Z, kept for reference): main's own queue only (LLAMA_PATCH_DIR of the round-30
#              gate) and INKLING2_BASE_PATCHES = the round-30 list (twenty-eight names read from the round-30 spec).
#   In both modes the source tree of the two builds must be 07e94090... (sync) and 7a8e2fde... (full) - the harness logs them.
#   candidate = the seven names in r31-local/out/R31-PATCHES.txt (the files of branch r31-port).
# Build and correctness only - the local tokens/s never count (the campaign's standing rule).
# Modelled on sync-local/run.sh (the round-30 local gate). Run from anywhere. GATE_DRY=1: everything but the harness.
# Log: r31-local/gate/correctness-$MODE.log. Digests: applied-$MODE.sha256 (every patch file applied from the work dir),
# port-out.sha256 (the seven in r31-local/out), repo-queue.sha256 (the fourteen queue entries the checkout carries, repo mode).
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r31-local/gate"
SK="$S/sync-main"
B="$S/recovery-src/bundles/e2416e016c21"            # the round-30 bundle (collectors, the 28)
SPEC="$S/recovery-src/specs/r30-sync-m5pro-a.json"   # the round-30 spec: only INKLING2_PATCHES is read from it
P="$S/r31-local/out"                                 # the seven ported patches (branch r31-port)
LIST="$P/R31-PATCHES.txt"
MODE="${MODE:-repo}"
[[ "$MODE" == "repo" || "$MODE" == "mainq" ]] || { echo "MODE must be repo or mainq"; exit 89; }
[[ -f "$L/run_ab_r31.sh" && -f "$LIST" ]] || { echo "missing the harness or the patch list"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
# the seven, in their registered order
while IFS= read -r p; do
  [[ -n "$p" ]] || continue
  [[ -f "$P/$p" ]] || { echo "missing $P/$p"; exit 91; }
  cp "$P/$p" "$L/work/"
done < "$LIST"
SEVEN="$(tr '\n' ' ' < "$LIST" | sed 's/ *$//')"
[[ "$(echo $SEVEN | wc -w | tr -d ' ')" == "7" ]] || { echo "the list does not hold seven names: $SEVEN"; exit 92; }
cp "$L/run_ab_r31.sh" "$L/work/run_ab_r31.sh"
# the round-30 list is read from the real spec (never retyped)
R30="$(/usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); s=d.get("spec",d); print(s["runtime"]["env"]["INKLING2_PATCHES"])' "$SPEC")"
[[ "$(echo $R30 | wc -w | tr -d ' ')" == "28" ]] || { echo "the round-30 spec does not list 28 patches"; exit 93; }
cd "$SK" || exit 90
if [[ "$MODE" == "repo" ]]; then
  # the checkout's own queue: no LLAMA_PATCH_DIR / LLAMA_PIN_FILE (prepare-llama.sh reads the checkout's llama_cpp/)
  inq() { [[ -f "llama_cpp/patches/$1" || -f "llama_cpp/patches/model_support/$1" ]]; }
  BASE="$(for p in $R30; do inq "$p" || echo "$p"; done | tr '\n' ' ' | sed 's/ *$//')"
  FROMQ="$(for p in $R30; do inq "$p" && echo "$p"; done | tr '\n' ' ' | sed 's/ *$//')"
  [[ "$(echo $BASE | wc -w | tr -d ' ')" == "14" && "$(echo $FROMQ | wc -w | tr -d ' ')" == "14" ]] || { echo "repo mode expects 14 + 14, got: base $(echo $BASE | wc -w) from-queue $(echo $FROMQ | wc -w)"; exit 95; }
  : > "$L/repo-queue.sha256"
  n_ms=0
  for p in $FROMQ; do
    if [[ -f "llama_cpp/patches/$p" ]]; then
      cmp -s "llama_cpp/patches/$p" "$B/$p" || { echo "the queue entry $p is not byte-identical to the round-30 bundle's"; exit 96; }
      ( cd "$SK/llama_cpp/patches" && shasum -a 256 "$p" ) >> "$L/repo-queue.sha256"
    else
      cmp -s "llama_cpp/patches/model_support/$p" "$B/$p" || { echo "model_support/$p is not byte-identical to the round-30 bundle's"; exit 96; }
      ( cd "$SK/llama_cpp/patches/model_support" && shasum -a 256 "$p" | awk -v n="model_support/$p" '{print $1 "  " n}' ) >> "$L/repo-queue.sha256"
      n_ms=$((n_ms + 1))
    fi
  done
  [[ "$n_ms" == "3" ]] || { echo "repo mode expects three model_support entries among the fourteen queue entries, got $n_ms"; exit 98; }
  for p in $BASE; do
    [[ -f "$B/$p" ]] || { echo "missing $B/$p"; exit 94; }
    cp "$B/$p" "$L/work/"
  done
else
  export LLAMA_PATCH_DIR="$SK/.deps/main-patches/llama_cpp/patches" LLAMA_PIN_FILE="$SK/.deps/main-patches/llama_cpp/upstream.txt"
  BASE="$R30"
  cp "$B"/*.patch "$L/work/"
fi
for p in $BASE $SEVEN; do
  [[ -f "$L/work/$p" ]] || { echo "missing $L/work/$p"; exit 97; }
done
( cd "$L/work" && shasum -a 256 $BASE $SEVEN ) > "$L/applied-$MODE.sha256"
( cd "$P" && shasum -a 256 $SEVEN ) | sed 's#  #  port-out/#' > "$L/port-out.sha256"
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_BASE_PATCHES="$BASE" INKLING2_PATCHES="$SEVEN"
export INKLING2_NEW_ENV="full:" INKLING2_OLD_ENV=""
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="fleet-r31-local-gate"
echo "r31-local-gate[$MODE]: start $(date -u +%FT%TZ) base $(echo $BASE | wc -w | tr -d ' ') patches, candidate 7 patches, harness run_ab_r31.sh, checkout $(git rev-parse --short HEAD)"
if [[ "${GATE_DRY:-0}" == "1" ]]; then
  echo "GATE_DRY=1: stopping before the harness; $(ls "$L/work" | wc -l | tr -d ' ') files in work, $(wc -l < "$L/applied-$MODE.sha256" | tr -d ' ') digests"
  echo "base: $BASE"
  exit 0
fi
bash "$L/work/run_ab_r31.sh"
rc=$?
echo "r31-local-gate[$MODE]: harness rc=$rc end $(date -u +%FT%TZ)"
exit $rc
