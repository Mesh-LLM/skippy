#!/usr/bin/env bash
# Round-36 r0 local gate: the M1U-NS harness (tools/m1u_harness.py: the round-30 run_ab_sync.sh + INKLING2_WARMUP_MIN + the state
# lines) in the JOB's configuration on this machine - the NULL A/B (INKLING2_AB_ENV_ONLY=1, no patch, INKLING2_NEW_ENV="null:INKLING2_NULL=1")
# at both depths with one repetition, no settle and a one-minute sustained warm-up (INKLING2_ARM_REPS=1, INKLING2_REPS=1,
# INKLING2_SETTLE_MIN=0, INKLING2_SETTLE_MAX=0, INKLING2_WARMUP_MIN=1) - in the review branch's checkout (sync-main).
# Registered in Part A 'Round 36' (2026-12-11T18:56:16Z) before the harness was written.
# What it must show (tools/make_m1uns_r0.py reads this log): rc=0, `done (failed arms: 0)`, no FATAL, `new server` = `old server`, one
# build, the warm-up, at least one sustained round, then the four arms old-d7 | new-null-d7 | new-null-d0 | old-d0 in that order, every
# run with one ids value 280359ac9279c7e0, a `state before` and a `state after` line per run.
# The first prepare resets sync-main/.deps/llama.cpp (a generated tree: scripts/prepare-llama.sh does reset --hard and clean -fdx).
# Build and correctness only - the local tokens/s never count (the campaign's standing rule).
# Modelled on r34-local/gate/run.sh. Run from anywhere. Log: r36-local/gate/correctness.log
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r36-local/gate"
SK="$S/sync-main"
B="$S/recovery-src/bundles/e2416e016c21"   # the round-30 bundle: bench_dspark.py, the collectors and the archive fixture (byte-identical in the r0 bundle)
H="$L/run_ab_sync.sh"                      # written by tools/m1u_harness.py --write (never edited by hand)
[[ -f "$H" && -f "$B/bench_dspark.py" ]] || { echo "missing the harness or the round-30 bundle"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
cp "$H" "$L/work/run_ab_sync.sh"
cd "$SK" || exit 90
[[ -z "$(git status --porcelain)" ]] || { echo "sync-main is not clean:"; git status --porcelain | head -5; exit 93; }
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0 INKLING2_WARMUP_MIN=1
export INKLING2_CANDIDATE="m1uns-r0-local-gate" INKLING2_NEW_ENV="null:INKLING2_NULL=1" INKLING2_OLD_ENV="" INKLING2_PATCHES=""
export INKLING2_AB_D0=1 INKLING2_AB_ENV_ONLY=1 INKLING2_SWEEP=0 INKLING2_CTX=4096 INKLING2_PORT=19583
echo "r36-r0-local-gate: start $(date -u +%FT%TZ) checkout $(git rev-parse HEAD), harness $(shasum -a 256 "$H" | cut -c1-64), null A/B at both depths with one repetition and a one-minute sustained warm-up"
bash "$L/work/run_ab_sync.sh"
rc=$?
echo "r36-r0-local-gate: harness rc=$rc end $(date -u +%FT%TZ)"
exit $rc
