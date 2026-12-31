#!/usr/bin/env bash
# Measure how far a CUDA candidate moves the model's next-token distributions (KL divergence) at small ubatches.
#   KLD_OFF="NAME=1"   environment that turns the candidate off (required); the off arm at the same ubatch is the base
#   KLD_UBS="8 4"      ubatches to check; KLD_CHUNKS=8 chunks of 512 tokens
# Reports INKLING_KLD lines: arm, ubatch, mean KLD, same-top-token %, PPL. Exits nonzero when a perplexity run
# fails (INKLING_KLD_FAILED); a ubatch whose base run fails is not compared.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
L="$LLAMA_WORKDIR"; WORK="${INKLING_WORK:-$PWD/inkling-work}"; mkdir -p "$WORK"
OFF="${KLD_OFF:?KLD_OFF=NAME=1 is required}"; CH="${KLD_CHUNKS:-8}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
S="$WORK/llama-kld"; rm -rf "$S"; cp -a "$L" "$S"; rm -rf "$S"/build*
log "build"
cmake -S "$S" -B "$S/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/cmake.log" 2>&1 || { tail -n 20 "$OUT/cmake.log"; exit 1; }
cmake --build "$S/build" --target llama-perplexity -j 16 >"$OUT/build.log" 2>&1 || { grep -m 30 -E 'error' "$OUT/build.log"; exit 1; }
B="$S/build/bin"
T="$WORK/kld.txt"; find "$S/docs" "$S/tools" -name '*.md' | sort | xargs cat > "$T"; log "text $(wc -c < "$T") bytes"
ppl() { env "$@" "$B/llama-perplexity" -m "$M" -ngl 999 -fa on -f "$T" -c 512 --chunks "$CH" -b 512 $PARGS; }
summ() { # arm ub log
  local kld top p
  kld=$(grep -E '^Mean +KLD:' "$3" | awk '{print $3}'); top=$(grep -E '^Same top p:' "$3" | awk '{print $4}')
  # the base run prints "Final estimate: PPL = x"; a --kl-divergence run prints "Mean PPL(Q) : x ± y"
  p=$(grep -oE 'Final estimate: PPL = [0-9.]+' "$3" | awk '{print $5}')
  [ -z "$p" ] && p=$(grep -E '^Mean +PPL\(Q\) *:' "$3" | head -n 1 | cut -d: -f2 | awk '{print $1}')
  echo "INKLING_KLD arm=$1 ub=$2 mean_kld=${kld:-na} same_top=${top:-na} ppl=${p:-na}"
}
rc=0
# run_ppl LOG ENV...: llama-perplexity with PARGS; fails when it exits nonzero
run_ppl() { local log="$1"; shift; ppl "$@" >"$log" 2>&1 && return 0; echo "INKLING_KLD_FAILED log=$(basename "$log")"; tail -n 20 "$log"; rc=1; return 1; }
for ub in ${KLD_UBS:-8 4}; do
  base="$WORK/base-$ub.kld"
  log "ub=$ub base (off)"
  PARGS="-ub $ub --kl-divergence-base $base" run_ppl "$OUT/base-$ub.txt" $OFF || continue
  summ base "$ub" "$OUT/base-$ub.txt"
  for arm in off on; do
    if [[ $arm == on ]]; then e=DEFAULT=1; else e="$OFF"; fi
    PARGS="-ub $ub --kl-divergence-base $base --kl-divergence" run_ppl "$OUT/kld-$arm-$ub.txt" $e \
      && summ "$arm" "$ub" "$OUT/kld-$arm-$ub.txt"
  done
  # how far a different kernel path moves it anyway: the large-ubatch MMQ path against the same base
  PARGS="-ub 512 --kl-divergence-base $base --kl-divergence" run_ppl "$OUT/kld-ub512-vs-$ub.txt" $OFF \
    && summ ub512 "$ub" "$OUT/kld-ub512-vs-$ub.txt"
  rm -f "$base"
done
exit "$rc"
