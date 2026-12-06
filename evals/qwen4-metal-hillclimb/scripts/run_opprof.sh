#!/usr/bin/env bash
# Qwen4 decode attribution with llama-bench, no Skippy server in the loop.
#   1. Build llama-bench from Skippy's prepared llama.cpp (pin + patch queue), instrumented
#      with an env-gated GPU idle tracker (GI_GPU_IDLE) and a serialized per-op profiler
#      (GI_OP_PROFILE). With neither variable set the binary runs the stock encode path,
#      so it is also the control.
#   2. tg128 interleaved: Skippy llama.cpp vs upstream llama.cpp release on the same weights.
#   3. GPU busy share and idle gaps per decode step; per-op GPU time table.
# Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
UP=/Users/Shared/qwen4-hillclimb/llama-b12969
REPS="${QWEN4_TG_REPS:-3}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

[[ -f "$M" && -f "$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.ok" ]] || { log "FATAL: staged model missing; run run_baseline.sh first"; exit 1; }
UPB="$(find "$UP" -name llama-bench -type f | head -n 1)"
[[ -x "$UPB" ]] || { log "FATAL: upstream llama-bench missing"; exit 1; }

cd "$REPO"
log "prepare llama.cpp"; just llama-prepare >"$OUT/prepare.log" 2>&1 || { tail -n 30 "$OUT/prepare.log"; exit 1; }
W="$REPO/target/qwen4-instr"; mkdir -p "$REPO/target"; rm -rf "$W"; cp -R .deps/llama.cpp "$W"; rm -rf "$W/build"
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || { tail -n 30 "$OUT/cmake.log"; exit 1; }
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep -E "error" "$OUT/build.log" | head -n 20; exit 1; }
SKB="$W/build/bin/llama-bench"
log "built $SKB at $(git -C "$REPO" rev-parse --short HEAD), patched llama.cpp $(git -C .deps/llama.cpp rev-parse --short HEAD)"

tg() { # tg LABEL BIN [ENV...]
  local label="$1" bin="$2"; shift 2
  local out; out="$(env "$@" "$bin" -m "$M" -ngl 999 -fa 1 -p 0 -n 128 -r 3 -o json 2>"$OUT/tg_$label.err")"
  echo "$out" > "$OUT/tg_$label.json"
  python3 -c 'import json,sys; r=json.load(open(sys.argv[1]))[0]; print("QWEN4_RESULT tg128 %s" % json.dumps({"arm": sys.argv[2], "avg_ts": round(r["avg_ts"],2), "stddev_ts": round(r["stddev_ts"],2)}))' "$OUT/tg_$label.json" "$label" || tail -n 5 "$OUT/tg_$label.err"
  grep -o 'GI_GPU_IDLE.*' "$OUT/tg_$label.err" | tail -n 1 | sed "s/^/QWEN4_IDLE $label /"
}
for r in $(seq 1 "$REPS"); do tg "skippy_r$r" "$SKB"; tg "upstream_r$r" "$UPB"; done
tg skippy_idle "$SKB" GI_GPU_IDLE=1
log "per-op profile"
GI_OP_PROFILE=1 "$SKB" -m "$M" -ngl 999 -fa 1 -p 0 -n 32 -r 1 2>&1 | grep -E "^GI_PROF" > "$OUT/opprof.txt"
sed 's/^/QWEN4_OPPROF /' "$OUT/opprof.txt" | head -n 70
log done
