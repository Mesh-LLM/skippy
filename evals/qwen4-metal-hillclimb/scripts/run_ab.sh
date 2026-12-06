#!/usr/bin/env bash
# Same-node A/B of two Skippy revisions on Qwen4 decode, llama.cpp layer only.
#   The job checks out the control revision at $CTL_DIR and the candidate at the job repo.
#   Each tree runs `just llama-prepare` and builds llama-bench and llama-simple (Release, Metal).
#   Gate: llama-simple greedy text from both trees must be byte-identical, or the candidate is
#   rejected before any timing (set QWEN4_AB_EXPECT_DIFF=1 for a declared lossy candidate).
#   Timing: tg128, interleaved control/candidate, QWEN4_AB_ROUNDS rounds; then a per-op profile
#   of the candidate (instrumented copy of its tree).
# Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
CTL_DIR="${CTL_DIR:-$REPO/../skippy-ctl}"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ROUNDS="${QWEN4_AB_ROUNDS:-5}"
PROMPT="${QWEN4_AB_PROMPT:-Write a Python function that merges overlapping intervals, then explain its complexity.}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
[[ -f "$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.ok" ]] || { log "FATAL: staged model missing"; exit 1; }

build_tree() { # build_tree NAME REPO_DIR [instrument] -> sets BIN_<NAME>
  local name="$1" dir="$2" inst="${3:-}" w
  ( cd "$dir" && just llama-prepare ) >"$OUT/prepare_$name.log" 2>&1 || { tail -n 30 "$OUT/prepare_$name.log"; return 1; }
  mkdir -p "$REPO/target"; w="$REPO/target/ab-$name"; rm -rf "$w"; cp -R "$dir/.deps/llama.cpp" "$w"; rm -rf "$w/build"
  if [[ -n "$inst" ]]; then python3 "$HERE/../instr/instr.py" "$w" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || return 1; fi
  cmake -S "$w" -B "$w/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake_$name.log" 2>&1 || { tail -n 30 "$OUT/cmake_$name.log"; return 1; }
  cmake --build "$w/build" --target llama-bench llama-simple -j 8 >"$OUT/build_$name.log" 2>&1 || { grep -E "error" "$OUT/build_$name.log" | head -n 20; return 1; }
  log "built $name: skippy $(git -C "$dir" rev-parse --short HEAD), llama.cpp $(git -C "$dir/.deps/llama.cpp" rev-parse --short HEAD)"
  eval "BIN_$name=\"$w/build/bin\""
}

build_tree ctl "$CTL_DIR" || exit 1
build_tree cand "$REPO" || exit 1

greedy() { "$1/llama-simple" -m "$M" -ngl 999 -n 128 "$PROMPT" 2>/dev/null; }
greedy "$BIN_ctl" > "$OUT/greedy_ctl.txt"; greedy "$BIN_cand" > "$OUT/greedy_cand.txt"
if cmp -s "$OUT/greedy_ctl.txt" "$OUT/greedy_cand.txt"; then
  echo "QWEN4_GATE greedy identical ($(wc -c < "$OUT/greedy_ctl.txt") bytes, sha $(shasum -a 256 "$OUT/greedy_ctl.txt" | cut -c1-16))"
else
  echo "QWEN4_GATE greedy DIFFERS"; diff "$OUT/greedy_ctl.txt" "$OUT/greedy_cand.txt" | head -n 20
  [[ "${QWEN4_AB_EXPECT_DIFF:-0}" == 1 ]] || { log "REJECT: greedy output changed"; exit 2; }
fi
[[ -s "$OUT/greedy_ctl.txt" ]] || { log "FATAL: empty greedy output"; exit 1; }

tg() { # tg ARM BIN ROUND
  "$2/llama-bench" -m "$M" -ngl 999 -fa 1 -p 0 -n 128 -r 3 -o json >"$OUT/tg_$1_$3.json" 2>"$OUT/tg_$1_$3.err" || { tail -n 5 "$OUT/tg_$1_$3.err"; return 1; }
  python3 -c 'import json,sys; r=json.load(open(sys.argv[1]))[0]; print("QWEN4_AB %s %d %.2f %.2f" % (sys.argv[2], int(sys.argv[3]), r["avg_ts"], r["stddev_ts"]))' "$OUT/tg_$1_$3.json" "$1" "$3"
}
for r in $(seq 1 "$ROUNDS"); do
  if (( r % 2 )); then tg ctl "$BIN_ctl" "$r"; tg cand "$BIN_cand" "$r"; else tg cand "$BIN_cand" "$r"; tg ctl "$BIN_ctl" "$r"; fi
done
grep -h "^QWEN4_AB" /dev/null >/dev/null
python3 - "$OUT" <<'PY'
import glob,json,statistics,sys
v={"ctl":[],"cand":[]}
for f in glob.glob(sys.argv[1]+"/tg_*_*.json"):
    arm=f.split("/tg_")[1].split("_")[0]
    v[arm].append(json.load(open(f))[0]["avg_ts"])
c,d=statistics.median(v["ctl"]),statistics.median(v["cand"])
print("QWEN4_AB_SUMMARY " + json.dumps({"ctl_median": round(c,2), "cand_median": round(d,2), "delta_pct": round((d/c-1)*100,2),
      "ctl": sorted(round(x,2) for x in v["ctl"]), "cand": sorted(round(x,2) for x in v["cand"])}))
PY

if [[ "${QWEN4_AB_PROFILE:-1}" == 1 ]]; then
  build_tree candprof "$REPO" instrument || exit 0
  GI_OP_PROFILE=1 "$BIN_candprof/llama-bench" -m "$M" -ngl 999 -fa 1 -p 0 -n 32 -r 1 2>&1 | grep -E "^GI_PROF" > "$OUT/opprof_cand.txt"
  sed 's/^/QWEN4_OPPROF /' "$OUT/opprof_cand.txt" | head -n 40
fi
log done
