#!/usr/bin/env bash
# Upper bounds for removing classes of Qwen4 decode work: llama-bench tg128 with Metal
# skipping the named ops at encode time (GI_SKIP_OP=op1,op2). Outputs are garbage; only the
# timing is meaningful, as the most that fusing or removing those ops could ever save.
# Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
cd "$REPO" && just llama-prepare >"$OUT/prepare.log" 2>&1 || { tail -n 30 "$OUT/prepare.log"; exit 1; }
mkdir -p "$REPO/target"; W="$REPO/target/qwen4-skip"; rm -rf "$W"; cp -R .deps/llama.cpp "$W"; rm -rf "$W/build"
python3 "$HERE/../instr/skip.py" "$W" || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build" --target llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LB_ARGS="${QWEN4_SKIP_LB_ARGS:--p 0 -n 128}"
# avg_ts for tg is tokens/s; for "-p 8 -n 0" it is prompt tokens/s of an 8-token batch (a verify pass)
lb() { env GI_SKIP_OP="$1" "$W/build/bin/llama-bench" -m "$M" -ngl 999 -fa 1 $LB_ARGS -r 5 -o csv 2>/dev/null | tail -n 1 | awk -F, '{gsub(/"/,""); print $(NF-1)}'; }
SMALL="SCALE,SILU,SIGMOID,SOFTPLUS"
HC="DSV4_HC_PRE,DSV4_HC_POST"
STATE="GET_ROWS,CPY,CONCAT,SET_ROWS,CONT"
ELEM="MUL,ADD,SWIGLU,RMS_NORM"
ATTN="FLASH_ATTN_EXT,SOFT_MAX,TOP_K,TOP_K_MASK,LIGHTNING_INDEXER,ROPE"
ALL="$SMALL,$HC,$STATE,$ELEM,$ATTN,GATED_DELTA_NET,SSM_CONV,SSM_CONV_UPDATE"
MM_DENSE="MUL_MAT"
for r in 1 2; do
  for arm in "" "$SMALL" "$HC" "$STATE" "$ELEM" "$ATTN" "GATED_DELTA_NET,SSM_CONV,SSM_CONV_UPDATE" "$ALL" "MUL_MAT_ID" "$MM_DENSE" "$ALL,MUL_MAT_ID"; do
    echo "QWEN4_SKIP round=$r args=[$LB_ARGS] skip=[${arm:-none}] ts=$(lb "$arm")"
  done
done
log done
