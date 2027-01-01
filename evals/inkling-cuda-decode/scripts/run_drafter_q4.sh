#!/usr/bin/env bash
# Serve A/B of the DFlash2 drafter file against a Q4_0 requant of it (--pure: every tensor Q4_0), same server config
# otherwise (release CLI, chooser off, graph slots 8/0). Reports INKLING_SERVE_SUMMARY per drafter in serve-<file>.txt.
# Q4_TAG names the requant (Q4_TAG=-mix is run_dense_q4.sh's q4mix drafter) and Q4_OPTS sets its llama-quantize
# options. The requant is renamed into place only after llama-quantize succeeds, and its .conv record holds the
# options, so a partial file or one made with other options is never reused. Exits nonzero at the first failed arm.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
D0="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"; D1="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q4_0${Q4_TAG:-}.gguf"
OPTS="${Q4_OPTS---allow-requantize --pure}"
RECORD="source=$(basename "$D0") type=Q4_0 opts=$OPTS"
L="$LLAMA_WORKDIR"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
if conv_valid "$D1" "$RECORD"; then
  log "reusing $D1 ($RECORD)"
else
  rm -f "$D1.conv"; TMP1="$D1.$$.partial"; trap 'rm -f "$TMP1"' EXIT
  mkdir -p "$PWD/inkling-work"; Q="$PWD/inkling-work/llama-quant"; rm -rf "$Q"; cp -a "$L" "$Q"; rm -rf "$Q"/build*
  log "build llama-quantize"
  cmake -S "$Q" -B "$Q/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/qcmake.log" 2>&1 || { tail -n 20 "$OUT/qcmake.log"; exit 1; }
  cmake --build "$Q/build" --target llama-quantize -j 16 >"$OUT/qbuild.log" 2>&1 || { grep -m 20 -E 'error' "$OUT/qbuild.log"; exit 1; }
  log "quantize the drafter to Q4_0 ($OPTS)"
  # shellcheck disable=SC2086
  "$Q/build/bin/llama-quantize" $OPTS "$D0" "$TMP1" Q4_0 >"$OUT/quantize.log" 2>&1 || { tail -n 20 "$OUT/quantize.log"; exit 1; }
  [[ -s "$TMP1" ]] || { log "llama-quantize wrote nothing"; exit 1; }
  mv -f "$TMP1" "$D1" && conv_write "$D1" "$RECORD" || { log "could not publish $D1"; exit 1; }
  grep -E 'llama_model_loader: - type' "$OUT/quantize.log" | sed 's/.*- type *//' | awk '{print $1}' | sort | uniq -c
  ls -la "$D0" "$D1"
fi
for d in "$D0" "$D1"; do
  rm -f "$OUT/serve.txt"
  log "serve with $(basename "$d")"
  SERVE_DRAFT="$d" SERVE_RELEASE=1 SERVE_SKIP_OFF=1 SERVE_ROUNDS=1 SERVE_REPEATS="${Q4_REPEATS:-3}" INKLING_PROMPTS=wide \
    SERVE_DFLASH_ENVS="SKIPPY_DFLASH_CHOOSER=0 LLAMA_GRAPH_SLOTS=8 LLAMA_GRAPH_SLOTS_MIN_NODES=0 ${Q4_EXTRA_ENV:-DEFAULT=1}" \
    bash "$HERE/run_serve.sh"
  rc=$?
  if [[ $rc != 0 ]]; then
    [[ -s "$OUT/serve.txt" ]] && cp "$OUT/serve.txt" "$OUT/serve-$(basename "$d" .gguf).failed.txt"
    log "serve with $(basename "$d") failed (run_serve.sh exit $rc)"; exit 1
  fi
  cp "$OUT/serve.txt" "$OUT/serve-$(basename "$d" .gguf).txt"
done
log done
