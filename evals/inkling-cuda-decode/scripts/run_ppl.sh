#!/usr/bin/env bash
# Perplexity of the stock target against the dense-requantized one (run_dense_q4.sh makes it), with
# llama-perplexity built from the prepared llama.cpp tree, on a fixed text chunk. PPL_FILE: a text file
# already on the machine (else the wikitext-2 raw test set is downloaded). Reports INKLING_PPL per model and exits
# nonzero when a model's perplexity run fails or prints no final estimate. The requant is the one the current
# DENSE_* settings name (common.sh dense_target), and only with the .conv record of a completed conversion.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
dense_target "$MODELS"
L="$LLAMA_WORKDIR"; UBS="${PPL_UBS:-512}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
conv_valid "$M1" "$DENSE_RECORD" || { log "missing $M1 for $DENSE_RECORD (run run_dense_q4.sh first)"; exit 1; }
TXT="${PPL_FILE:-}"
if [[ -z "$TXT" ]]; then
  TXT="$MODELS/wikitext-2-raw-test.txt"
  if [[ ! -s "$TXT" ]]; then
    # the parquet needs pyarrow: take it from PyPI into a job-local venv when the system lacks it
    PY=python3; python3 -c "import pyarrow" 2>/dev/null || { python3 -m venv "$PWD/pv" && "$PWD/pv/bin/pip" install -q pyarrow && PY="$PWD/pv/bin/python"; }
    curl -fsSL -m 600 -o "$TXT.parquet" "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet" || { log "text download failed"; exit 1; }
    "$PY" "$HERE/parquet_to_text.py" "$TXT.parquet" "$TXT" || { log "text conversion failed"; exit 1; }
  fi
fi
[[ -s "$TXT" ]] || { log "no text file"; exit 1; }
mkdir -p "$PWD/inkling-work"; Q="$PWD/inkling-work/llama-ppl"; rm -rf "$Q"; cp -a "$L" "$Q"; rm -rf "$Q"/build*
log "build llama-perplexity"
cmake -S "$Q" -B "$Q/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 >"$OUT/pplcmake.log" 2>&1 || { tail -n 20 "$OUT/pplcmake.log"; exit 1; }
cmake --build "$Q/build" --target llama-perplexity -j 16 >"$OUT/pplbuild.log" 2>&1 || { grep -m 20 -E 'error' "$OUT/pplbuild.log"; exit 1; }
rc=0
for m in "$M0" "$M1"; do
  log "perplexity of $(basename "$m") on $(basename "$TXT") ($UBS rows per chunk)"
  pl="$OUT/ppl-$(basename "$m" .gguf).log"
  if ! "$Q/build/bin/llama-perplexity" -m "$m" -ngl 999 -f "$TXT" -b "$UBS" -ub "$UBS" -c "$UBS" --chunks 8 -t 16 >"$pl" 2>&1 \
    || ! grep -q 'Final estimate:' "$pl"; then
    echo "INKLING_PPL_FAILED $(basename "$m" .gguf)"; tail -n 20 "$pl"; rc=1; continue
  fi
  grep -E 'Final estimate:|CPU time per token|tokens per second|chunks processed' "$pl" | sed "s/^/INKLING_PPL $(basename "$m" .gguf) /"
done
log done
exit "$rc"
