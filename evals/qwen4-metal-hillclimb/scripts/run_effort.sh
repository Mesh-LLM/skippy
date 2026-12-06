#!/usr/bin/env bash
# Qwen4 + DFlash2 acceptance and speed by reasoning effort (off, low, high, default), llama-server
# from Skippy's tree, 8 greedy coding prompts, 512 tokens each. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"; D="$MODELS/Qwen4-35B-A3B-DFlash2-RadixArk-BF16.gguf"
PORT=19387; BASE="http://127.0.0.1:$PORT"
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" >/dev/null || exit 1
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_dflash2.sh" || exit 1
cd "$REPO" && just llama-prepare >"$OUT/prepare.log" 2>&1 || exit 1
W=.deps/llama.cpp
cmake -S "$W" -B "$W/build-srv" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build-srv" --target llama-server -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
"$W/build-srv/bin/llama-server" -m "$M" -c 16384 -np 1 -ngl 999 -fa on --jinja --no-webui --host 127.0.0.1 --port "$PORT" \
  -md "$D" -ngld 999 --spec-type draft-dflash2 --spec-draft-n-max 7 >"$OUT/srv.log" 2>&1 &
SP=$!; for i in $(seq 1 900); do curl -sf -m 3 "$BASE/health" >/dev/null 2>&1 && break; sleep 1; done
for r in 1 2; do
  for e in off low high; do
    python3 "$HERE/code_bench.py" "$BASE" q "eff_${e}_r$r" "$OUT/texts" "{\"chat_template_kwargs\":{\"reasoning_effort\":\"$e\"}}" | grep SUMMARY
  done
  python3 "$HERE/code_bench.py" "$BASE" q "eff_default_r$r" "$OUT/texts" "{}" | grep SUMMARY
done
kill -INT $SP; wait $SP 2>/dev/null
