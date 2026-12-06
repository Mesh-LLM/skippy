#!/usr/bin/env bash
# DFlash2 verify: per-pair matvec (mul_mv_id) vs expert-grouped mul_mm_id for small token
# counts. llama-server from Skippy's tree with an env knob for the switch-over; 8 greedy
# coding prompts per setting, interleaved twice. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"; D="$MODELS/Qwen4-35B-A3B-DFlash2-RadixArk-BF16.gguf"
PORT=19377; BASE="http://127.0.0.1:$PORT"; EXTRA='{"chat_template_kwargs":{"reasoning_effort":"low"}}'
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" >/dev/null || exit 1
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_dflash2.sh" || exit 1
cd "$REPO" && just llama-prepare >"$OUT/prepare.log" 2>&1 || exit 1
mkdir -p "$REPO/target"; W="$REPO/target/qwen4-mmid"; rm -rf "$W"; cp -R .deps/llama.cpp "$W"; rm -rf "$W/build"
python3 "$HERE/../instr/mmid_knob.py" "$W" || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-server -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LS="$W/build/bin/llama-server"; SP=""
run() { # run TAG THRESHOLD
  GGML_METAL_MM_ID_MIN_TOKENS="$2" "$LS" -m "$M" -c 16384 -np 1 -ngl 999 -fa on --jinja --no-webui --host 127.0.0.1 --port "$PORT" \
    -md "$D" -ngld 999 --spec-type draft-dflash2 --spec-draft-n-max 7 >"$OUT/srv_$1.log" 2>&1 &
  SP=$!; local i; for i in $(seq 1 900); do curl -sf -m 3 "$BASE/health" >/dev/null 2>&1 && break; sleep 1; done
  python3 "$HERE/code_bench.py" "$BASE" q "$1" "$OUT/texts" "$EXTRA" | grep SUMMARY
  kill -INT $SP; wait $SP 2>/dev/null
}
for r in 1 2; do for t in 32 16 8 4 2; do run "thr${t}_r$r" "$t"; done; done
log done
