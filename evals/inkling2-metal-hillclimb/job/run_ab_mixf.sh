#!/usr/bin/env bash
# A/B job for the Inkling 2 Mini Metal hill climb, candidate 1 (row L2-clip fusion).
# This is the `command` of the `same-binary incremental A/B for graph-level candidates: the control phase
# disables only the new behaviour via its env toggle, everything else stays on.
#
# One binary, two configurations: control runs with GGML_METAL_FUSION_DISABLE=1
# (the unfused code paths of the same build), candidate runs with the fusions on
# (default). Both phases: warm-up, c1 greedy 1k/1k bench with >= 6 samples, and
# the fixed 20-prompt greedy quality set with full text in the log. The candidate
# also records c4, prefill 512 and TTFT. Fusion counters (GGML_METAL_FUSION_DEBUG)
# land in the server stderr logs and are echoed at the end.
# Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1
export GGML_METAL_FUSION_DEBUG=1
# keep fusions ON in both phases; the control toggles only the candidate behaviour

S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$S/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling2-hillclimb}"
mkdir -p "$OUT/quality-ab"
# INKLING2_QUALITY_ONLY=1: run just the two 20-prompt greedy quality sets
QUALITY_ONLY="${INKLING2_QUALITY_ONLY:-0}"
SKIPPY="$REPO/target/debug/skippy"
BUNDLE="$REPO/target/debug/native-runtimes"
PORT="${INKLING2_PORT:-19339}"
BASE="http://127.0.0.1:$PORT"
MODEL_ID="inkling2-mini"
HF_REPO="ggml-org/Inkling-2-Mini-GGUF"
HF_REVISION="0bdc580634ceac4c4d921f452777bf44228de9af"
CTX="${INKLING2_CTX:-12288}"
REPS="${INKLING2_REPS:-6}"
EXPECTED_SHA="cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"
SERVER_PID=""
FAIL=0

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
phase() {
  local name="$1"; shift
  local t0 rc
  t0="$(date +%s)"
  log "== phase $name"
  "$@"
  rc=$?
  if [[ "$rc" == 0 ]]; then log "== phase $name ok ($(( $(date +%s) - t0 )) s)"
  else log "== phase $name FAILED rc=$rc ($(( $(date +%s) - t0 )) s)"; FAIL=1; fi
  return 0
}

start() {
  # start TAG FUSION_ENV -> sets SERVER_PID; fails if not ready
  local tag="$1" fusion_env="$2" i ready=0
  [[ -z "$fusion_env" ]] || export "$fusion_env"
  "$SKIPPY" --runtime-bundle "$BUNDLE" --debug serve \
    --model-path "$MODEL" --model-id "$MODEL_ID" --ctx-size "$CTX" --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency "$CONC" \
    --speculative-strategy disabled --startup-timeout-secs 1500 \
    --telemetry-level summary \
    >"$OUT/server_ab_$tag.stdout.log" 2>"$OUT/server_ab_$tag.stderr.log" &
  SERVER_PID=$!
  for i in $(seq 1 1800); do
    if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  [[ -z "$fusion_env" ]] || unset "${fusion_env%%=*}"
  if [[ "$ready" != 1 ]]; then
    log "server $tag not ready; last stderr:"
    tail -n 30 "$OUT/server_ab_$tag.stderr.log" 2>/dev/null | cut -c1-400
    SERVER_PID=""
    return 1
  fi
  log "server $tag ready after ${i}s (pid $SERVER_PID)"
}
stop() {
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" i
  SERVER_PID=""
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && { log "server $pid ignored SIGTERM; SIGKILL"; kill -KILL "$pid" 2>/dev/null; }
  wait "$pid" 2>/dev/null
  log "server $pid stopped"
}
trap 'stop' EXIT

# ---- model --------------------------------------------------------------

# the harness stages the pinned model into $MODEL_DIR when the spec carries the
# model_package ref; fall back to the hf download path for local runs
MODEL=""
if [[ -n "${MODEL_DIR:-}" && -f "$MODEL_DIR/Inkling-2-Mini-IQ4_NL.gguf" ]]; then
  MODEL="$MODEL_DIR/Inkling-2-Mini-IQ4_NL.gguf"
fi
# the fleet-injected HF_TOKEN is revoked (401 -> "repo not found"); the model repo
# is public, so download anonymously from a writable cache dir
if [[ -z "$MODEL" && -x "$SKIPPY" ]]; then
  mkdir -p "$OUT/hf-home"
  if command -v hf >/dev/null 2>&1; then
    MODEL="$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" hf download "$HF_REPO" Inkling-2-Mini-IQ4_NL.gguf --revision "$HF_REVISION" 2>"$OUT/hf_download_ab.log" | awk '{sub(/^[[:space:]]*path:[[:space:]]*/, "")} /^\//{p=$0} END{print p}')"
  else
    python3 -m pip install --user -q huggingface_hub >>"$OUT/hf_download_ab.log" 2>&1 || true
    MODEL="$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" python3 - "$HF_REPO" Inkling-2-Mini-IQ4_NL.gguf "$HF_REVISION" 2>>"$OUT/hf_download_ab.log" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3]))
PY
)"
  fi
fi
if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
  log "model download failed; log tail:"
  tail -n 10 "$OUT/hf_download_ab.log" 2>/dev/null
  exit 1
fi
sha="$(shasum -a 256 "$MODEL" | awk '{print $1}')"
log "model $MODEL ($(stat -f %z "$MODEL" 2>/dev/null) bytes), sha256 ${sha:0:16}..."
if [[ "$sha" != "$EXPECTED_SHA" ]]; then
  log "FATAL: sha256 mismatch, expected $EXPECTED_SHA"
  exit 1
fi
others="$(ps -axo pid,pcpu,etime,command | grep -E '[s]kippy .*serve' | head -n 5)"
[[ -n "$others" ]] && { log "WARNING: other skippy servers on this host:"; echo "$others" | cut -c1-200; }

# ---- control: the accepted stack (both batchings env-disabled) -------------

CONC=1
if start ctl "INKLING2_MIX_DISABLE=1"; then
  if [[ "$QUALITY_ONLY" != 1 ]]; then
    phase ctl_c1 python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
      --phases sanity,c1 --reps "$REPS" --tag bench_ab_ctl_IQ4_NL --out "$OUT/bench_ab_ctl_IQ4_NL.json"
  fi
  phase ctl_quality python3 "$S/ab_quality.py" --base-url "$BASE" --max-tokens 512 --tag ab_ctl
fi
stop
pmset -g therm 2>/dev/null | tr '\n' ' '; echo


# ---- gf only: the batched ctrl gain/forget --------------------------------

CONC=1
if false; then
  if [[ "$QUALITY_ONLY" != 1 ]]; then
    phase gf_c1 python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
      --phases sanity,c1 --reps "$REPS" --tag bench_ab_gf_IQ4_NL --out "$OUT/bench_ab_gf_IQ4_NL.json"
  fi
  phase gf_quality python3 "$S/ab_quality.py" --base-url "$BASE" --max-tokens 512 --tag ab_gf
fi
stop
pmset -g therm 2>/dev/null | tr '\n' ' '; echo

# ---- candidate: both batchings on (default) -------------------------------

CONC=1
if start cand ""; then
  if [[ "$QUALITY_ONLY" != 1 ]]; then
    phase cand_c1 python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
      --phases sanity,c1 --reps "$REPS" --tag bench_ab_cand_IQ4_NL --out "$OUT/bench_ab_cand_IQ4_NL.json"
    phase cand_prefill python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
      --phases prefill,ttft --prefill-lengths 512 --tag bench_ab_cand_extra_IQ4_NL --out "$OUT/bench_ab_cand_extra_IQ4_NL.json"
  fi
  phase cand_quality python3 "$S/ab_quality.py" --base-url "$BASE" --max-tokens 512 --tag ab_cand
fi
stop
pmset -g therm 2>/dev/null | tr '\n' ' '; echo

CONC=4
if [[ "$QUALITY_ONLY" != 1 ]]; then
  if start cand4 ""; then
    phase cand_c4 python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
      --phases c4 --concurrency 4 --reps "$REPS" --tag bench_ab_cand_c4_IQ4_NL --out "$OUT/bench_ab_cand_c4_IQ4_NL.json"
  fi
fi
stop

# ---- fusion counters -----------------------------------------------------

for tag in ctl cand cand4; do
  log "fusion stats ($tag): $(grep -c 'fusion stats' "$OUT/server_ab_$tag.stdout.log" 2>/dev/null) marker(s); MUL+SQR / L2CLIP lines:"
  grep -E 'MUL\+SQR|SQRT\+SCALE\+FILL' "$OUT/server_ab_$tag.stdout.log" "$OUT/server_ab_$tag.stderr.log" 2>/dev/null | tail -n 4 | cut -c1-200
done

log "ab finished FAIL=$FAIL"
exit "$FAIL"
