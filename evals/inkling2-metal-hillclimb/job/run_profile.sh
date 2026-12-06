#!/usr/bin/env bash
# GPU profile of the current hill-climb stack: the server runs with Metal op-class
# splitting and debug telemetry on stderr, bench.py drives a warm 32 + 64-token
# window, and profile_from_spans.py analyses the spans into the by-class /
# by-signature breakdown. Prints the top signatures to the job log.
# This is the `command` of the `inkling2-metal-profile` template.
# Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1

S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$S/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling2-hillclimb}"
mkdir -p "$OUT/profile2"
SKIPPY="$REPO/target/debug/skippy"
BUNDLE="$REPO/target/debug/native-runtimes"
PORT="${INKLING2_PORT:-19339}"
BASE="http://127.0.0.1:$PORT"
MODEL_ID="inkling2-mini"
HF_REPO="ggml-org/Inkling-2-Mini-GGUF"
HF_REVISION="0bdc580634ceac4c4d921f452777bf44228de9af"
EXPECTED_SHA="cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"
SERVER_PID=""

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
phase() {
  local name="$1"; shift
  local t0 rc
  t0="$(date +%s)"
  log "== phase $name"
  "$@"
  rc=$?
  if [[ "$rc" == 0 ]]; then log "== phase $name ok ($(( $(date +%s) - t0 )) s)"
  else log "== phase $name FAILED rc=$rc ($(( $(date +%s) - t0 )) s)"; fi
  return 0
}

# ---- model ---------------------------------------------------------------

MODEL=""
mkdir -p "$OUT/hf-home"
if [[ -x "$SKIPPY" ]]; then
  if command -v hf >/dev/null 2>&1; then
    MODEL="$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" hf download "$HF_REPO" Inkling-2-Mini-IQ4_NL.gguf --revision "$HF_REVISION" 2>"$OUT/hf_download_profile.log" | awk '{sub(/^[[:space:]]*path:[[:space:]]*/, "")} /^\//{p=$0} END{print p}')"
  else
    python3 -m pip install --user -q huggingface_hub >>"$OUT/hf_download_profile.log" 2>&1 || true
    MODEL="$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" python3 - "$HF_REPO" Inkling-2-Mini-IQ4_NL.gguf "$HF_REVISION" 2>>"$OUT/hf_download_profile.log" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3]))
PY
)"
  fi
fi
if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
  log "model download failed"
  exit 1
fi
sha="$(shasum -a 256 "$MODEL" | awk '{print $1}')"
log "model $MODEL, sha256 ${sha:0:16}..."
if [[ "$sha" != "$EXPECTED_SHA" ]]; then
  log "FATAL: sha256 mismatch"
  exit 1
fi

# ---- profile server --------------------------------------------------------

start() {
  local i ready=0
  SKIPPY_TELEMETRY_STDERR=1 GGML_METAL_OP_PROFILE=1 \
  "$SKIPPY" --runtime-bundle "$BUNDLE" --debug serve \
    --model-path "$MODEL" --model-id "$MODEL_ID" --ctx-size 4096 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 \
    --speculative-strategy disabled --startup-timeout-secs 1500 \
    --telemetry-level debug --telemetry-queue-capacity 16384 \
    >"$OUT/server_profile2.stdout.log" 2>"$OUT/server_profile2.stderr.log" &
  SERVER_PID=$!
  for i in $(seq 1 1800); do
    if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    log "profile server not ready"
    tail -n 20 "$OUT/server_profile2.stderr.log" 2>/dev/null | cut -c1-300
    SERVER_PID=""
    return 1
  fi
  log "profile server ready (pid $SERVER_PID)"
}
stop() {
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" i
  SERVER_PID=""
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  log "server stopped"
}
trap 'stop' EXIT

if start; then
  phase profile_request python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
    --phases profile --warm 32 --profile-tokens 64 --tag profile2_request --out "$OUT/profile2/request.json"
fi
stop

window="$(python3 -c 'import json,sys; print("%d,%d" % tuple(json.load(open(sys.argv[1]))["profile"]["window_ns"]))' \
  "$OUT/profile2/request.json" 2>/dev/null)"
if [[ -n "$window" ]]; then
  phase profile python3 "$S/../scripts/profile_from_spans.py" "$OUT/server_profile2.stderr.log" --window "$window" \
    --tag profile2 --out "$OUT/profile2/profile.json"

  python3 - "$OUT/profile2/profile.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
bc = d.get("by_class", {})
print("INKLING2_RESULT profile2_classes " + json.dumps(
    {k: {"ms_per_step": v.get("ms_per_step"), "share_gpu_pct": v.get("share_gpu_pct"),
         "nodes_per_step": v.get("nodes_per_step")} for k, v in bc.items()}, separators=(",", ":")))
sigs = d.get("by_signature", [])
rows = [s for s in sigs if (s.get("ms_per_step") or 0) > 0.15]
rows.sort(key=lambda s: -(s.get("ms_per_step") or 0))
print("INKLING2_RESULT profile2_top " + json.dumps(
    [{"class": s.get("class"), "nodes": s.get("nodes_per_buffer"), "mb": s.get("input_mb_per_buffer"),
      "per_step": s.get("buffers_per_step"), "ms": s.get("ms_per_step")} for s in rows[:20]], separators=(",", ":")))
PY
else
  log "no profile window; request phase failed"
  exit 1
fi

log "profile2 done"
