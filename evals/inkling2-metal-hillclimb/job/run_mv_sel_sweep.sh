#!/usr/bin/env bash
# Offline sweep of the MoE expert GEMV (kernel_mul_mv_id_iq4_nl_f32) thread shape
# on the gate node: (nsg, nr0) grid via the GGML_METAL_MUL_MV_ID_* env knobs,
# one server per config, 4-sample c1 each. Same binary throughout.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$S/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling2-hillclimb}"
mkdir -p "$OUT"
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

# model: token-free anonymous download (the fleet HF_TOKEN is revoked)
MODEL=""
if [[ -x "$SKIPPY" ]]; then
  mkdir -p "$OUT/hf-home"
  MODEL="$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" hf download "$HF_REPO" Inkling-2-Mini-IQ4_NL.gguf --revision "$HF_REVISION" 2>"$OUT/hf_download_sweep.log" | awk '{sub(/^[[:space:]]*path:[[:space:]]*/, "")} /^\//{p=$0} END{print p}')"
fi
if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
  log "model download failed; log tail:"
  tail -n 10 "$OUT/hf_download_sweep.log" 2>/dev/null
  exit 1
fi
sha="$(shasum -a 256 "$MODEL" | awk '{print $1}')"
if [[ "$sha" != "$EXPECTED_SHA" ]]; then
  log "FATAL: sha256 mismatch"
  exit 1
fi
log "model ok: ${sha:0:16}..."

stop() {
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" i
  SERVER_PID=""
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  log "server $pid stopped"
}
trap 'stop' EXIT

# the (nsg, nr0) grid: default is (2, 2)
CONFIGS=(
  "2 2"
  "sel"
)

for cfg in "${CONFIGS[@]}"; do
  if [[ "$cfg" == "sel" ]]; then
    tag="sel"
    log "=== config register-table (sel)"
    export GGML_METAL_MUL_MV_ID_SEL="1"
    unset GGML_METAL_MUL_MV_ID_NSG GGML_METAL_MUL_MV_ID_NR0
  else
    nsg="${cfg%% *}"
    nr0="${cfg##* }"
    tag="s${nsg}_r${nr0}"
    log "=== config nsg=$nsg nr0=$nr0"
    export GGML_METAL_MUL_MV_ID_NSG="$nsg"
    export GGML_METAL_MUL_MV_ID_NR0="$nr0"
    unset GGML_METAL_MUL_MV_ID_SEL || true
  fi
  ready=0
  "$SKIPPY" --runtime-bundle "$BUNDLE" serve \
    --model-path "$MODEL" --model-id "$MODEL_ID" --ctx-size 12288 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 \
    --speculative-strategy disabled --startup-timeout-secs 1500 \
    --telemetry-level summary --telemetry-queue-capacity 1024 \
    >"$OUT/server_sweep_$tag.stdout.log" 2>"$OUT/server_sweep_$tag.stderr.log" &
  SERVER_PID=$!
  for i in $(seq 1 1800); do
    if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    log "server $tag NOT READY; skipping"
    stop
    continue
  fi
  log "server $tag ready (pid $SERVER_PID)"
  python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
    --phases sanity,c1 --reps 4 --tag bench_sweep_$tag --out "$OUT/bench_sweep_$tag.json"
  rc=$?
  if [[ "$rc" != 0 ]]; then
    log "bench $tag FAILED rc=$rc"
  fi
  if ! grep -q "MUL_MV_ID_TUNING base=" "$OUT/server_sweep_$tag.stderr.log" 2>/dev/null; then
    log "FATAL: tuning knob did not fire for $tag (no firing-proof line) - the build lacks patch 0069"
    stop
    exit 1
  fi
  proof="$(grep -m1 "MUL_MV_ID_TUNING base=" "$OUT/server_sweep_$tag.stderr.log")"
  if [[ "$tag" == "sel" && "$proof" != *"base=kernel_mul_mv_id_iq4_nl_f32_sel "* ]]; then
    log "FATAL: the sel knob did not select the register-table kernel - proof: $proof"
    stop
    exit 1
  fi
  printf '  fired: %s\n' "$proof"
  stop
  unset GGML_METAL_MUL_MV_ID_NSG GGML_METAL_MUL_MV_ID_NR0 GGML_METAL_MUL_MV_ID_SEL
done

log "=== sweep results"
for f in "$OUT"/bench_sweep_*.json; do
  [[ -f "$f" ]] || continue
  python3 - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get("results", d)
tag = d.get("tag", "?")
c1 = r.get("c1_decode") or (r.get("c1") or {}).get("decode_tps")
step = r.get("c1_step_ms") or (r.get("c1") or {}).get("step_ms")
print("SWEEP %s c1=%s step=%s" % (tag, c1, step))
PY
done
log "sweep done"
