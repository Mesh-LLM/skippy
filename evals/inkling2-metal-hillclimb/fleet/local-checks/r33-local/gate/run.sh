#!/usr/bin/env bash
# Round-33 local gate: the PR table bench's harness (run_ab_prbench.sh) in the JOB's configuration on this machine - one
# interleaved repetition and no settle (INKLING2_ARM_REPS=1, INKLING2_REPS=1, INKLING2_SETTLE_MIN=0, INKLING2_SETTLE_MAX=0)
# - in the review branch's checkout (sync-main).
# What it must show (tools/make_prbench.py reads it): this change's prepared tree 30f38176..., main's prepared tree
# 24461fae... (tip 9c7bb40d...), the two binaries differ, the four arms (old-d7, new-change-d7, new-change-d0, old-d0) and
# the four warm-ups each with one ids value, `done (failed arms: 0)`, rc=0.
# The first prepare resets sync-main/.deps/llama.cpp (a generated tree: scripts/prepare-llama.sh does reset --hard and
# clean -fdx). Build and correctness only - the local tokens/s never count (the campaign's standing rule).
# Modelled on r31-local/gate/run.sh. Run from anywhere. Log: r33-local/gate/correctness.log
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r33-local/gate"
SK="$S/sync-main"
B="$S/recovery-src/bundles/e2416e016c21"   # the round-30 bundle: bench_dspark.py, the collectors and the archive fixture
[[ -f "$L/run_ab_prbench.sh" ]] || { echo "missing the harness"; exit 90; }
rm -rf "$L/work" "$L/out"
mkdir -p "$L/work" "$L/out"
ln -s "$S/worktree/target/inkling2-ab/models" "$L/out/models"
cp "$B"/*.py "$B"/archive.txt "$L/work/"
cp "$L/run_ab_prbench.sh" "$L/work/run_ab_prbench.sh"
cd "$SK" || exit 90
[[ -z "$(git status --porcelain)" ]] || { echo "sync-main is not clean:"; git status --porcelain | head -5; exit 93; }
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$L/out"
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="fleet-r33-local-gate" INKLING2_PATCHES="" INKLING2_NEW_ENV="change:" INKLING2_OLD_ENV=""
export INKLING2_AB_D0=1 INKLING2_AB_ENV_ONLY=0
echo "r33-local-gate: start $(date -u +%FT%TZ) checkout $(git rev-parse HEAD), four arms x 1 repetition, harness run_ab_prbench.sh"
bash "$L/work/run_ab_prbench.sh"
rc=$?
echo "r33-local-gate: harness rc=$rc end $(date -u +%FT%TZ)"
exit $rc
