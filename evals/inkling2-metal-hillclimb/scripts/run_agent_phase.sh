#!/usr/bin/env bash
# Cached agent-step run for the ANE goal's gate 1 (docs/design/SKIPPY_ANE_ACCELERATION_GOAL.md).
# Starts one Skippy server with prompt reuse enabled and runs agent_steps.py against it.
#
# Skippy's default --prefix-cache mode is `auto`, which resolves to disabled in the stage
# cache config; the goal's cached agent-loop scenario therefore requires an explicit
# --prefix-cache on. The no-cache contrast is the baseline job's agent_<quant>.json.
# Mirrors run_baseline.sh's server lifecycle so both records are comparable.
#
#   bash run_agent_phase.sh IQ4_NL agent_IQ4_NL_cached
# Env: PREFIX_CACHE (on|off|record|auto; default on), OUT (artifact dir; default the
#      baseline's target/inkling2-gate1), INKLING2_AGENT_CTX (65536),
#      INKLING2_AGENT_SESSIONS (8k,32k,64k), INKLING2_PORT (19337).
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
QUANT="${1:?usage: run_agent_phase.sh QUANT [TAG]}"
TAG="${2:-agent_${QUANT}_cached}"
OUT="${OUT:-$REPO/target/inkling2-gate1}"
PREFIX_CACHE="${PREFIX_CACHE:-on}"
CTX="${INKLING2_AGENT_CTX:-65536}"
SESSIONS="${INKLING2_AGENT_SESSIONS:-8k,32k,64k}"
PORT="${INKLING2_PORT:-19337}"
BASE="http://127.0.0.1:$PORT"
SKIPPY="$REPO/target/debug/skippy"
BUNDLE="$REPO/target/debug/native-runtimes"
MODEL_ID="inkling2-mini"
SERVER_PID=""

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" i
  SERVER_PID=""
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null
    for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    if kill -0 "$pid" 2>/dev/null; then log "server $pid ignored SIGTERM for 120s; SIGKILL"; kill -KILL "$pid" 2>/dev/null; fi
  fi
  wait "$pid" 2>/dev/null
  log "server $pid stopped"
}
trap 'stop_server' EXIT

mkdir -p "$OUT"
if [[ -n "${MODEL_PATH:-}" ]]; then
  model="$MODEL_PATH"
elif [[ -s "$OUT/model_${QUANT}.path" ]]; then
  model="$(cat "$OUT/model_${QUANT}.path")"
else
  echo "no model path: set MODEL_PATH or run run_baseline.sh first (writes $OUT/model_${QUANT}.path)" >&2
  exit 1
fi
[[ -x "$SKIPPY" ]] || { echo "skippy binary missing: $SKIPPY" >&2; exit 1; }
[[ -f "$model" ]] || { echo "model file missing: $model" >&2; exit 1; }

log "agent phase $TAG: prefix-cache=$PREFIX_CACHE ctx=$CTX sessions=$SESSIONS model=$model"
"$SKIPPY" --runtime-bundle "$BUNDLE" --debug serve \
  --model-path "$model" --model-id "$MODEL_ID" --ctx-size "$CTX" --n-gpu-layers 999 \
  --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 \
  --speculative-strategy disabled --startup-timeout-secs 1500 \
  --prefix-cache "$PREFIX_CACHE" \
  --telemetry-level "${TELEMETRY_LEVEL:-summary}" --telemetry-queue-capacity "${TELEMETRY_QUEUE:-1024}" \
  >"$OUT/server_${TAG}.stdout.log" 2>"$OUT/server_${TAG}.stderr.log" &
SERVER_PID=$!

ready=0
for i in $(seq 1 1800); do
  if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  log "server $TAG is not ready after ${i}s"
  tail -n 80 "$OUT/server_${TAG}.stderr.log" "$OUT/server_${TAG}.stdout.log" 2>/dev/null
  exit 1
fi
log "server $TAG ready after ${i}s (pid $SERVER_PID)"

python3 "$HERE/agent_steps.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant "$QUANT" \
  --sessions "$SESSIONS" --server-pid "$SERVER_PID" --tag "$TAG" --out "$OUT/${TAG}.json"
rc=$?
log "agent phase $TAG finished rc=$rc"
exit "$rc"
