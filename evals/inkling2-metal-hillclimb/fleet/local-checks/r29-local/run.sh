#!/usr/bin/env bash
# Round-29 step-2 local correctness check (M5 Max, GPU family 10): the kept stack (the seventeen base patches + the
# four drafter patches) + the candidate dspark-favec-fleet-rows.patch, exactly as the job applies them.
# Build and correctness only - the local tokens/s never count (the campaign's standing rule).
# The patch list, the arms, the harness name and the proof grep are read from the real spec (never retyped).
# usage: [R29_LOCAL_SPEC=<device>] run.sh [<bundle id> [<run number>]]      default spec: m5pro-a; bundle b4c2f1b83a40; run 1
#        [R29_LOCAL_BUNDLE_DIR=<directory>] [R29_LOCAL_CANDIDATE_PATCH=<file name>]      the kept-file check (see below)
# Log: r29-local/correctness<run>.log (this script's output and the harness log); arms old | defaults | table | alt,
# one repetition each, settle skipped. LOCALRESULT lines are complete summaries (never cut): tag, tps, draft,
# accepted, ids.
set -uo pipefail
S=/Users/jdumay/skippy-fleet-hillclimb
L="$S/r29-local"
BID="${1:-b4c2f1b83a40}"
RUN="${2:-1}"
# Optional, for the kept-file check after the step-2 verdicts (unset = the recorded behaviour of runs 1 and 2): a bundle
# directory outside recovery-src/bundles/ (the files of the measured bundle plus the kept patch), and another name for
# the LAST patch of the spec's list - the candidate's place.
B="${R29_LOCAL_BUNDLE_DIR:-$S/recovery-src/bundles/$BID}"
KEEP="${R29_LOCAL_CANDIDATE_PATCH:-}"
DEV="${R29_LOCAL_SPEC:-m5pro-a}"
SPEC="$S/recovery-src/specs/r29-favec-$DEV.json"
[[ -f "$SPEC" ]] || { echo "FATAL: no spec for '$DEV'"; exit 90; }
OUT="$L/out$RUN"
rm -rf "$L/work" "$OUT"
mkdir -p "$L/work" "$OUT"
ln -s "$S/worktree/target/inkling2-ab/models" "$OUT/models"
cp "$B"/*.patch "$B"/*.py "$B"/*.sh "$B"/archive.txt "$L/work/"
# four fields on one line, the multi-word patch list last (read gives the rest of the line to the last name)
LINE="$(/usr/bin/python3 - "$SPEC" <<'PY'
import json, re, sys
d = json.load(open(sys.argv[1])); s = d.get("spec", d)
h = re.findall(r'bash "\$WORK/(\S+\.sh)"', s["runtime"]["command"])
assert len(h) == 1, h
g = re.search(r"grep -E '([^']+)' \"\$f\"", s["runtime"]["command"])
e = s["runtime"]["env"]
print(h[0], e["INKLING2_NEW_ENV"], g.group(1), e["INKLING2_PATCHES"])
PY
)"
read -r HARNESS ARMS PROOF PATCHES <<< "$LINE"
if [[ -n "$KEEP" ]]; then
    PATCHES="$(/usr/bin/python3 - "$PATCHES" "$KEEP" <<'PY'
import sys
names = sys.argv[1].split()
assert len(names) == 5 and names[-1] == 'dspark-favec-fleet-rows.patch', names
sys.stdout.write(' '.join(names[:4] + [sys.argv[2]]))
PY
    )" || { echo "FATAL: the last patch of the spec is not the candidate, or the list is not five names"; exit 90; }
    [[ -f "$B/$KEEP" ]] || { echo "FATAL: the kept patch '$KEEP' is not a file of $B"; exit 90; }
    echo "r29-local: bundle directory $B (the files of $BID plus the kept patch $KEEP in the candidate's place)"
fi
# the harness must be the shell script of the bundle, never a patch file
[[ "$HARNESS" == *.sh && -f "$L/work/$HARNESS" ]] || { echo "FATAL: harness '$HARNESS' is not a file of the bundle"; exit 90; }
head -1 "$L/work/$HARNESS" | grep -q 'bash' || { echo "FATAL: $HARNESS is not a bash script"; exit 90; }
[[ "$(echo $PATCHES | wc -w | tr -d ' ')" == "5" ]] || { echo "FATAL: expected five patch names, got '$PATCHES'"; exit 90; }
cd "$S/worktree" || exit 90
export JIANYANG_WORK_DIR="$L/work" JIANYANG_ARTIFACT_DIR="$OUT"
export INKLING2_PATCHES="$PATCHES"
export INKLING2_NEW_ENV="$ARMS" INKLING2_OLD_ENV=""
export INKLING2_ARM_REPS=1 INKLING2_REPS=1 INKLING2_SETTLE_MIN=0 INKLING2_SETTLE_MAX=0
export INKLING2_CANDIDATE="fleet-r29-favec-local"
echo "r29-local run $RUN: start $(date -u +%FT%TZ) bundle $BID harness $HARNESS spec $DEV (the arms of that spec; run on the local M5 Max)"
echo "r29-local: patches $PATCHES"
echo "r29-local: arms $ARMS"
echo "r29-local: proof grep $PROOF"
echo "r29-local: load $(uptime | sed 's/.*load averages*: //') (a loaded machine is irrelevant to correctness)"
if [[ "${R29_LOCAL_PARSE_ONLY:-0}" == "1" ]]; then echo "r29-local: parse only - the harness is not run"; exit 0; fi
bash "$L/work/$HARNESS"
rc=$?
for f in "$OUT"/server-*.log; do
  [ -f "$f" ] || continue
  t="$(basename "$f" .log)"
  echo "KNOBPROOF tag=${t#server-} $(grep -E "$PROOF" "$f" | sort -u | head -24 | tr '\n' ';' | sed 's/;$/ /; s/;/ ; /g')"
done
for f in "$OUT"/result-*.json; do
  [ -f "$f" ] || continue
  grep -h '^INKLING2_RESULT ' "$f" | tail -1 | R29_TAG="$(basename "$f" .json)" /usr/bin/python3 -c '
import json, os, sys
d = json.loads(sys.stdin.read().split(" ", 1)[1])
print("LOCALRESULT %s tag=%s reps=%s tps=%.2f draft=%s accepted=%s ids=%s" % (
    os.environ["R29_TAG"], d["tag"], d["reps"], d["median_tps"], d["draft_n"], d["draft_n_accepted"], ",".join(sorted(set(d["ids_sha"])))))'
done
echo "r29-local run $RUN: harness rc=$rc end $(date -u +%FT%TZ)"
exit $rc
