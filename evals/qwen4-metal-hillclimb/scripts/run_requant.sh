#!/usr/bin/env bash
# EVALUATION ONLY: requantise Qwen4 UD-Q4_K_M's 8-bit dense weights (experts copied unchanged,
# importance matrix from the same Unsloth release) and measure decode/verify speed and KL
# divergence against the original on a code corpus. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
IM="$MODELS/imatrix_unsloth.gguf"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" >/dev/null || exit 1
[[ -f "$IM.ok" ]] || { curl -fsSL --retry 5 "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd/imatrix_unsloth.gguf_file" -o "$IM" && echo "47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694  $IM" | shasum -a 256 -c - && touch "$IM.ok"; } || exit 1
cd "$REPO" && just llama-prepare >"$OUT/prepare.log" 2>&1 || exit 1
L=.deps/llama.cpp
cmake -S "$L" -B "$L/build-rq" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$L/build-rq" --target llama-quantize llama-perplexity llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
B="$REPO/$L/build-rq/bin"
# corpus: Skippy's own Rust and C++ sources (public), ~5 chunks of 2048 tokens
find "$REPO/crates" "$REPO/$L/src" -name '*.rs' -o -name '*.cpp' | sort | head -n 400 | xargs cat > "$OUT/corpus.txt" 2>/dev/null
log "corpus $(wc -c < "$OUT/corpus.txt") bytes"
python3 "$HERE/gguf_tensors.py" <(head -c 33554432 "$M") > "$OUT/header.json" || exit 1
KB="$OUT/kld_base.bin"
"$B/llama-perplexity" -m "$M" -f "$OUT/corpus.txt" -c 2048 --chunks 5 -ngl 999 -fa on --kl-divergence-base "$KB" >"$OUT/ppl_base.log" 2>&1
grep -E "Final estimate|PPL" "$OUT/ppl_base.log" | tail -n 2 | sed 's/^/QWEN4_RQ base /'
bench() { # bench TAG MODEL
  "$B/llama-bench" -m "$2" -ngl 999 -fa 1 -p 0 -n 128 -r 3 -o csv 2>/dev/null | tail -n 1 | awk -F, -v t="$1" '{gsub(/"/,""); print "QWEN4_RQ " t " tg128 " $(NF-1)}'
  "$B/llama-bench" -m "$2" -ngl 999 -fa 1 -p 8 -n 0 -d 1024 -r 3 -o csv 2>/dev/null | tail -n 1 | awk -F, -v t="$1" '{gsub(/"/,""); print "QWEN4_RQ " t " pp8@1024 " $(NF-1)}'
}
bench orig "$M"
for v in "dense5 Q5_K Q6_K" "dense4 Q4_K Q6_K"; do
  set -- $v; tag=$1; dt=$2; ht=$3; V="$MODELS/Qwen4-35B-A3B-eval-$tag.gguf"
  python3 "$HERE/requant_types.py" "$OUT/header.json" "$dt" "$ht" "$OUT/types_$tag.txt"
  "$B/llama-quantize" --allow-requantize --imatrix "$IM" --tensor-type-file "$OUT/types_$tag.txt" "$M" "$V" Q4_K_M >"$OUT/quant_$tag.log" 2>&1 || { log "quantize $tag failed"; tail -n 15 "$OUT/quant_$tag.log"; continue; }
  log "$tag size $(ls -la "$V" | awk '{print $5}')"
  bench "$tag" "$V"
  "$B/llama-perplexity" -m "$V" -f "$OUT/corpus.txt" -c 2048 --chunks 5 -ngl 999 -fa on --kl-divergence-base "$KB" --kl-divergence >"$OUT/kld_$tag.log" 2>&1
  grep -E "Mean    KLD|Mean KLD|Same top p|Mean.*PPL\(Q\)|99.0%   KLD|Maximum KLD" "$OUT/kld_$tag.log" | sed "s/^/QWEN4_RQ $tag /" | head -n 8
  [[ "$tag" == dense4 ]] && rm -f "$V"
done
rm -f "$KB"
log done
