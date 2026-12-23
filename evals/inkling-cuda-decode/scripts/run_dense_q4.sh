#!/usr/bin/env bash
# Serve A/B of the target GGUF against a copy whose dense (non-expert) weights matching DENSE_PATTERN are
# requantized to DENSE_TYPE with llama-quantize --tensor-type; every other tensor is copied byte for byte.
# The kit patches llama-quantize so a tensor keeps its type unless a --tensor-type pattern names it (stock
# llama-quantize would also requantize everything else to the ftype's rules). Same server config as the
# standing best (release CLI, chooser off, graph slots 8/0, few-row tail off). Reports INKLING_SERVE_SUMMARY
# per target in serve-<file>.txt; the quantize log lists every tensor with its shape and type.
# DENSE_COMBO_DRAFT=<path> adds a third arm: the requantized target with that drafter.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
SRC_NAME="Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}"
M0="$MODELS/$SRC_NAME.gguf"; M1="$MODELS/$SRC_NAME-dense${DENSE_TYPE:-q4_K}.gguf"
TYPE="${DENSE_TYPE:-q4_K}"
# the matmul weights of every block that are not experts, routers, conv kernels, clip scales or loop tensors
PATTERN="${DENSE_PATTERN:-^blk\.[0-9]+\.(attn_(gate|k|out|post_conv|q|rel|sink_proj|v|k_conv_proj|v_conv_proj)|ffn_(gate|down|up))\.weight$}"
PATTERNS=(--tensor-type "$PATTERN=$TYPE")
[[ "${DENSE_OUTPUT_HEAD:-1}" == 1 ]] && PATTERNS+=(--tensor-type "^output\.weight$=$TYPE")
L="$LLAMA_WORKDIR"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
if [[ ! -s "$M1" ]]; then
  mkdir -p "$PWD/inkling-work"; Q="$PWD/inkling-work/llama-quant-dense"; rm -rf "$Q"; cp -a "$L" "$Q"; rm -rf "$Q"/build*
  log "patch llama-quantize: keep a tensor's type unless a --tensor-type pattern names it"
  python3 - "$Q/src/llama-quant.cpp" <<'EOF' || exit 1
import pathlib, sys
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old = "        // otherwise, use the standard logic\n        if (!manual && !params->pure) { new_type = llama_tensor_get_type_impl(qs, new_type, tensor, params->ftype, tm.category); }"
assert s.count(old) == 1, s.count(old)
new = "        // otherwise, use the standard logic\n        if (!manual) { return tensor->type; } // kit: copy untouched tensors byte for byte\n" + old[len("        // otherwise, use the standard logic\n"):]
p.write_text(s.replace(old, new))
EOF
  log "build llama-quantize"
  cmake -S "$Q" -B "$Q/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/qcmake.log" 2>&1 || { tail -n 20 "$OUT/qcmake.log"; exit 1; }
  cmake --build "$Q/build" --target llama-quantize -j 16 >"$OUT/qbuild.log" 2>&1 || { grep -m 20 -E 'error' "$OUT/qbuild.log"; exit 1; }
  log "requantize the dense weights to $TYPE: $PATTERN"
  "$Q/build/bin/llama-quantize" --allow-requantize "${PATTERNS[@]}" "$M0" "$M1" q4_K_M >"$OUT/quantize-dense.log" 2>&1 || { tail -n 20 "$OUT/quantize-dense.log"; exit 1; }
  log "source types:"; grep -E 'type = ' "$OUT/quantize-dense.log" | sed 's/.*type = *//' | awk '{print $1}' | sort | uniq -c
  log "changed tensors:"; grep 'converting to' "$OUT/quantize-dense.log" | sed 's/.*\] //' | cut -c1-120
  log "fallbacks:"; grep -c 'falling back' "$OUT/quantize-dense.log"
  ls -la "$M0" "$M1"
fi
run() { local m="$1" d="${2:-}"; rm -f "$OUT/serve.txt"
  log "serve with $(basename "$m")${d:+ + $(basename "$d")}"
  SERVE_MODEL="$m" SERVE_RELEASE=1 SERVE_SKIP_OFF=1 SERVE_ROUNDS="${DENSE_ROUNDS:-1}" SERVE_REPEATS="${DENSE_REPEATS:-3}" INKLING_PROMPTS=wide \
    SERVE_DFLASH_ENVS="SKIPPY_DFLASH_CHOOSER=0 LLAMA_GRAPH_SLOTS=8 LLAMA_GRAPH_SLOTS_MIN_NODES=0 GGML_CUDA_MMQ_FEW_TAIL_OFF=1 ${DENSE_EXTRA_ENV:-DEFAULT=1}" \
    SERVE_DRAFT="${d:-$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf}" bash "$HERE/run_serve.sh"
  [[ -s "$OUT/serve.txt" ]] && cp "$OUT/serve.txt" "$OUT/serve-$(basename "$m" .gguf)$( [[ -n "$d" ]] && echo "-$(basename "$d" .gguf | sed 's/.*Draft-//')" ).txt"
}
run "$M0"; run "$M1"
[[ -n "${DENSE_COMBO_DRAFT:-}" ]] && run "$M1" "$DENSE_COMBO_DRAFT"
log done
