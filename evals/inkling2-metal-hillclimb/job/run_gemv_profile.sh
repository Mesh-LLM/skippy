#!/usr/bin/env bash
# Micro-benchmark of the exact GEMV shapes the Inkling 2 Mini decode step issues, on the
# M3 Ultra, via llama-bench with synthetic weights. Ranks the per-shape achieved bandwidth
# so the GEMV kernel work targets the real waste. Prints one INKLING2_GEMV line per shape.
# This is the `command` of the `inkling2-metal-gemv-profile` template.
# Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$S/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling2-hillclimb}"
mkdir -p "$OUT/gemv"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

log "== phase build (template build already ran)"

MODEL=""
if command -v hf >/dev/null 2>&1; then
  MODEL="$(hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --revision 0bdc580634ceac4c4d921f452777bf44228de9af 2>"$OUT/hf_download_gemv.log" | awk '{sub(/^[[:space:]]*path:[[:space:]]*/, "")} /^\//{p=$0} END{print p}')"
else
  MODEL="$(python3 - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download("ggml-org/Inkling-2-Mini-GGUF", "Inkling-2-Mini-IQ4_NL.gguf", revision="0bdc580634ceac4c4d921f452777bf44228de9af"))
PY
)"
fi
[[ -n "$MODEL" && -f "$MODEL" ]] || { log "model missing"; exit 1; }

# build llama-bench in the prepared build dir if needed
BD="$(find "$REPO/.deps/llama-build" -maxdepth 1 -type d -name 'build-stage-abi-dynamic-metal-*' | head -n 1)"
LB="$(find "$BD" -type f -name llama-bench | head -n 1)"
if [[ -z "$LB" ]]; then
  log "building llama-bench in $BD"
  (cd "$BD" && cmake --build . --target llama-bench --parallel 8) >"$OUT/gemv/bench_build.log" 2>&1
  LB="$(find "$BD" -type f -name llama-bench | head -n 1)"
fi
[[ -x "$LB" ]] || { log "llama-bench not available"; exit 1; }
log "llama-bench: $LB"

# llama-bench measures the full model; the per-shape GEMV ranking comes from the op profile
# telemetry of a short decode: rerun the profile window analysis and report the matmul
# signatures with their achieved bytes/ms vs the 819 GB/s peak
SKIPPY="$REPO/target/debug/skippy"
BUNDLE="$REPO/target/debug/native-runtimes"
PORT="${INKLING2_PORT:-19339}"
BASE="http://127.0.0.1:$PORT"
SERVER_PID=""
start() {
  local i ready=0
  SKIPPY_TELEMETRY_STDERR=1 GGML_METAL_OP_PROFILE=1 \
  "$SKIPPY" --runtime-bundle "$BUNDLE" --debug serve \
    --model-path "$MODEL" --model-id inkling2-mini --ctx-size 4096 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 \
    --speculative-strategy disabled --startup-timeout-secs 1500 \
    --telemetry-level debug --telemetry-queue-capacity 16384 \
    >"$OUT/gemv/server.stdout.log" 2>"$OUT/gemv/server.stderr.log" &
  SERVER_PID=$!
  for i in $(seq 1 1800); do
    if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  [[ "$ready" == 1 ]] || { log "server not ready"; return 1; }
  log "server ready (pid $SERVER_PID)"
}
stop() {
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" i
  SERVER_PID=""
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
}
trap 'stop' EXIT

if start; then
  python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id inkling2-mini --quant IQ4_NL \
    --phases profile --warm 32 --profile-tokens 64 --tag gemv_request --out "$OUT/gemv/request.json" \
    && log "profile request ok" || log "profile request FAILED"
fi
stop

window="$(python3 -c 'import json,sys; print("%d,%d" % tuple(json.load(open(sys.argv[1]))["profile"]["window_ns"]))' "$OUT/gemv/request.json" 2>/dev/null)"
if [[ -n "$window" ]]; then
  python3 "$S/../scripts/profile_from_spans.py" "$OUT/gemv/server.stderr.log" --window "$window" \
    --tag gemv --out "$OUT/gemv/profile.json" && log "span analysis ok"

  python3 - "$OUT/gemv/profile.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
mm = [s for s in d.get("by_signature", []) if s.get("class") == "matmul" and (s.get("ms_per_step") or 0) > 0.05]
mm.sort(key=lambda s: -(s.get("ms_per_step") or 0))
rows = []
for s in mm[:25]:
    mb = s.get("input_mb_per_step") or 0
    ms = s.get("ms_per_step") or 0
    gbps = mb / 1e3 / (ms / 1e3) if ms else 0
    rows.append({"nodes": s.get("nodes_per_buffer"), "mb_per_step": round(mb, 2),
                 "calls_per_step": round(s.get("buffers_per_step") or 0, 1),
                 "ms_per_step": round(ms, 3), "achieved_gbps": round(gbps, 1),
                 "pct_of_819": round(100 * gbps / 819, 1)})
print("INKLING2_GEMV " + json.dumps(rows, separators=(",", ":")))
tot_ms = sum(s.get("ms_per_step") or 0 for s in mm)
tot_mb = sum(s.get("input_mb_per_step") or 0 for s in mm)
print("INKLING2_GEMV_TOTAL matmul_ms=%.2f mb=%.1f achieved=%.0f gbps (%.0f%% of 819)" % (tot_ms, tot_mb, tot_mb/1e3/(tot_ms/1e3), 100*(tot_mb/1e3/(tot_ms/1e3))/819))
PY
else
  log "no profile window"
  exit 1
fi
log "gemv profile done"
