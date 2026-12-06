#!/usr/bin/env bash
# Qwen4 + DFlash2 through Skippy serve on this node: no speculation vs --speculative-strategy
# dflash with the converted RadixArk draft, alternating, on 8 greedy coding prompts. Greedy text
# must be identical between the arms (speculation is lossless). The job's build step has run
# `just build backend="metal"`. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
SKIPPY="$REPO/target/debug/skippy"; BUNDLE="$REPO/target/debug/native-runtimes"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
D="$MODELS/Qwen4-35B-A3B-DFlash2-RadixArk-BF16.gguf"
DRUN="${QWEN4_DRAFT_FILE:-$D}"
PORT=19357; BASE="http://127.0.0.1:$PORT"; MODEL_ID=qwen4-35b-a3b
EXTRA='{"chat_template_kwargs":{"reasoning_effort":"low"}}'
ROUNDS="${QWEN4_SPEC_ROUNDS:-2}"; DMAX="${QWEN4_DFLASH_MAX:-7}"
SERVER_PID=""
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_dflash2.sh" || exit 1
[[ -f "$D.ok" ]] || { log "FATAL: draft missing"; exit 1; }
start() { # start TAG [extra skippy args...]; ARM_ENV (space-separated K=V) is applied to the server
  local tag="$1"; shift; local i ready=0
  env ${ARM_ENV:-} "$SKIPPY" --runtime-bundle "$BUNDLE" serve --model-path "$M" --model-id "$MODEL_ID" --ctx-size 16384 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 "$@" \
    >"$OUT/server_$tag.stdout.log" 2>"$OUT/server_$tag.stderr.log" &
  SERVER_PID=$!
  for i in $(seq 1 1800); do curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  if [[ "$ready" != 1 ]]; then log "server $tag not ready"; tail -n 30 "$OUT/server_$tag.stdout.log" "$OUT/server_$tag.stderr.log" | cut -c1-300; SERVER_PID=""; return 1; fi
  log "server $tag ready after ${i}s"
}
stop() { [[ -n "$SERVER_PID" ]] || return 0; kill -TERM "$SERVER_PID" 2>/dev/null; for i in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done; kill -KILL "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""; }
trap stop EXIT
arm() { # arm TAG args...
  local tag="$1"; shift
  start "$tag" "$@" || return 1
  python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" "$tag" "$OUT/texts" "$EXTRA"
  stop
}
if [[ -n "${QWEN4_DRAFT_QUANTS:-}" ]]; then
  # quantise the BF16 draft, then compare draft precisions under the same Skippy build
  ( cd "$REPO" && cmake -S .deps/llama.cpp -B .deps/llama.cpp/build-q -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DLLAMA_CURL=OFF >"$OUT/q-cmake.log" 2>&1 && \
    cmake --build .deps/llama.cpp/build-q --target llama-quantize -j 8 >"$OUT/q-build.log" 2>&1 ) || { log "FATAL: llama-quantize build"; exit 1; }
  Q="$REPO/.deps/llama.cpp/build-q/bin/llama-quantize"
  if [[ -n "${QWEN4_DRAFT_HEADS:-}" ]]; then
    # drafting-only output heads: Q8_0 draft layers + its own head at each listed type
    DH="${D%-BF16.gguf}-head-F16-v2.gguf"
    [[ -f "$DH" ]] || /Users/Shared/qwen4-hillclimb/dflash2-convert/venv/bin/python -c "import sys; sys.path.insert(0, '/Users/Shared/qwen4-hillclimb/dflash2-convert/llama.cpp-b12969/gguf-py'); sys.argv=['x','$D','$M','$DH']; exec(open('$HERE/add_draft_head.py').read())" >"$OUT/addhead.log" 2>&1 || { log "add head failed"; tail -n 15 "$OUT/addhead.log"; }
    for h in $QWEN4_DRAFT_HEADS; do
      DQ="${D%-BF16.gguf}-Q8_0-v2head$h.gguf"
      [[ -f "$DQ" ]] || "$Q" --output-tensor-type "$h" "$DH" "$DQ" Q8_0 >"$OUT/quant_head$h.log" 2>&1 || { log "quantize head $h failed"; tail -n 8 "$OUT/quant_head$h.log"; }
      ls -la "$DQ" 2>/dev/null | awk '{print "QWEN4_DRAFT_FILE", $5, $9}'
    done
    QWEN4_DRAFT_QUANTS="Q8_0 $(for h in $QWEN4_DRAFT_HEADS; do printf 'Q8_0-v2head%s ' "$h"; done)"
  fi
  for q in $QWEN4_DRAFT_QUANTS; do
    DQ="${D%-BF16.gguf}-$q.gguf"
    [[ -f "$DQ" ]] || "$Q" "$D" "$DQ" "$q" >"$OUT/quant_$q.log" 2>&1 || { log "quantize $q failed"; tail -n 8 "$OUT/quant_$q.log"; }
    ls -la "$DQ" 2>/dev/null | awk '{print "QWEN4_DRAFT_FILE", $5, $9}'
  done
  for r in $(seq 1 "$ROUNDS"); do
    [[ -n "${QWEN4_DRAFT_HEADS:-}" ]] || arm "draft_BF16_r$r" --speculative-strategy dflash --draft-model-path "$D" --dflash-max-tokens "$DMAX"
    for q in $QWEN4_DRAFT_QUANTS; do
      DQ="${D%-BF16.gguf}-$q.gguf"; [[ -f "$DQ" ]] || continue
      arm "draft_${q}_r$r" --speculative-strategy dflash --draft-model-path "$DQ" --dflash-max-tokens "$DMAX"
    done
  done
  log done; exit 0
fi
if [[ -n "${QWEN4_ENV_AB:-}" ]]; then
  # same build, control env vs candidate env, dflash both, interleaved
  for r in $(seq 1 "$ROUNDS"); do
    ARM_ENV="$QWEN4_ENV_AB" arm "ctl_r$r" --speculative-strategy dflash --draft-model-path "$DRUN" --dflash-max-tokens "$DMAX"
    ARM_ENV="${QWEN4_ENV_CAND:-}" arm "cand_r$r" --speculative-strategy dflash --draft-model-path "$DRUN" --dflash-max-tokens "$DMAX"
  done
  same=0; diff_n=0
  for f in "$OUT"/texts/ctl_r1-*.txt; do g="${f/ctl_r1-/cand_r1-}"; if cmp -s "$f" "$g"; then same=$((same+1)); else diff_n=$((diff_n+1)); fi; done
  echo "QWEN4_SPEC_GATE identical=$same differ=$diff_n"
  log done; exit 0
fi
if [[ -n "${QWEN4_DFLASH_SWEEP:-}" ]]; then
  arm off_sweep --speculative-strategy disabled
  for r in $(seq 1 "$ROUNDS"); do for dm in $QWEN4_DFLASH_SWEEP; do
    arm "dflash_m${dm}_r$r" --speculative-strategy dflash --draft-model-path "$D" --dflash-max-tokens "$dm"
  done; done
  log done; exit 0
fi
for r in $(seq 1 "$ROUNDS"); do
  arm "off_r$r" --speculative-strategy disabled
  arm "dflash_r$r" --speculative-strategy dflash --draft-model-path "$D" --dflash-max-tokens "$DMAX"
  grep -h "speculat\|dflash\|draft" "$OUT/server_dflash_r$r.stderr.log" "$OUT/server_dflash_r$r.stdout.log" 2>/dev/null | head -n 6 | cut -c1-250 | sed 's/^/QWEN4_SPEC_LOG /'
done
same=0; diff_n=0
for f in "$OUT"/texts/off_r1-*.txt; do
  g="${f/off_r1-/dflash_r1-}"; if cmp -s "$f" "$g"; then same=$((same+1)); else diff_n=$((diff_n+1)); fi
done
echo "QWEN4_SPEC_GATE identical=$same differ=$diff_n"
log done
