#!/usr/bin/env bash
# Round-34 c2 local gate: the c2 harness (tools/c2_harness.py: the round-30 run_ab_sync.sh + INKLING2_SWEEP_EXTRA_DEPTH) in the
# JOB's configuration on this machine - the depth-sweep mode at depth 0 with the two instrumented arms, one repetition and no settle
# (INKLING2_ARM_REPS=1, INKLING2_REPS=1, INKLING2_SETTLE_MIN=0, INKLING2_SETTLE_MAX=0) - in the review branch's checkout (sync-main).
# Registered in Part A 'Round 34, climb round c2' (2026-12-11T15:00:03Z) before the harness was written.
# What it must show (tools/make_m3uns_c2.py reads this log): rc=0, `done (failed arms: 0)`, the three depth-0 arms (sweep-d0,
# sweep-x-cls-d0, sweep-x-pipe-d0) and the warm-up each with one ids value 280359ac9279c7e0, RECORDS lines for the two instrumented
# arms with OPPROFILE records and a CLASS summary (target context) for cls and OPPIPE records for pipe.
# The first prepare resets sync-main/.deps/llama.cpp (a generated tree: scripts/prepare-llama.sh does reset --hard and clean -fdx).
# Build and correctness only - the local tokens/s never count (the campaign's standing rule).
# Modelled on r33-local/gate/run.sh. Run from anywhere. Log: r34-local/gate/correctness.log
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r34-local/gate"
SK="$S/sync-main"
B="$S/recovery-src/bundles/e2416e016c21"   # the round-30 bundle: bench_dspark.py, the collectors and the archive fixture (byte-identical in the c2 bundle)
H="$L/run_ab_sync.sh"                      # written by tools/c2_harness.py --write (never edited by hand)
[[ -f "$H" && -f "$B/bench_dspark.py" ]] || { echo "missing the harness or the round-30 bundle"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
cp "$B"/dspark-*.patch "$L/work/"   # the fourteen candidate patches (the job reads them from its bundle)
cp "$H" "$L/work/run_ab_sync.sh"
cd "$SK" || exit 90
[[ -z "$(git status --porcelain)" ]] || { echo "sync-main is not clean:"; git status --porcelain | head -5; exit 93; }
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="m3uns-c2-local-gate" INKLING2_NEW_ENV="" INKLING2_OLD_ENV=""
export INKLING2_PATCHES="dspark-opprofile.patch dspark-fusionstats.patch dspark-chunking.patch dspark-unfused.patch dspark-classrun.patch dspark-fusion3d.patch dspark-widebin.patch dspark-ctltanh.patch dspark-relbias.patch dspark-mixtail.patch dspark-convstore.patch dspark-iq2kernel-cgoh.patch dspark-iq2xxs-m1-default.patch dspark-iq2xxs-m2-default.patch"
export INKLING2_AB_D0=1 INKLING2_AB_ENV_ONLY=0 INKLING2_SWEEP=0 INKLING2_CTX=4096 INKLING2_PORT=19582
export INKLING2_DEPTH_SWEEP="0"
export INKLING2_SWEEP_EXTRA="cls:SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1;pipe:SKIPPY_PIPELAT=1"
export INKLING2_SWEEP_EXTRA_DEPTH="0"
echo "r34-c2-local-gate: start $(date -u +%FT%TZ) checkout $(git rev-parse HEAD), harness $(shasum -a 256 "$H" | cut -c1-64), depth sweep 0 + instrumented arms cls and pipe at depth 0, one repetition"
bash "$L/work/run_ab_sync.sh"
rc=$?
for f in "$L"/out/server-sweep-x-*.log; do
  [[ -f "$f" ]] || continue
  b="$(basename "$f" .log)"
  for p in 'OPPROFILE ctx=' 'OPPROFILE_LAYER ' 'OPPIPE ' 'OPFUSION '; do
    echo "GATE_RECORDS $b $p count=$(grep -c "^$p" "$f" || true)"
  done
done
echo "r34-c2-local-gate: harness rc=$rc end $(date -u +%FT%TZ)"
exit $rc
