#!/usr/bin/env bash
# Qwen4-35B-A3B decode baseline on an M5 Pro lab Mac. The job's build step has already run
# `just build backend="metal"` at the admitted commit.
#
# Phases (each writes JSON to the artifact dir and one QWEN4_RESULT line to the log):
#   host preflight, GPU membench, c1 bench (coherence sample, decode, prefill, TTFT),
#   GPU command-buffer profile, and an upstream llama.cpp llama-bench control on the same
#   weights. A failed phase is recorded and the job continues. Written for bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"
mkdir -p "$OUT"
SKIPPY="$REPO/target/debug/skippy"
BUNDLE="$REPO/target/debug/native-runtimes"
PORT="${QWEN4_PORT:-19347}"
BASE="http://127.0.0.1:$PORT"
MODEL_ID="qwen4-35b-a3b"
CTX="${QWEN4_CTX:-12288}"
REPS="${QWEN4_REPS:-6}"
# Decode tokens are decode tokens; thinking off keeps the coherence sample readable.
EXTRA_BODY='{"chat_template_kwargs":{"reasoning_effort":"off"}}'
[[ -z "${QWEN4_EXTRA_BODY:-}" ]] || EXTRA_BODY="$QWEN4_EXTRA_BODY"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
REV=baa46a43ed24a6d0a8f058087cab2cae7f4e84cd
URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV/UD-Q4_K_M"
SHARD1=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
SHARD2=Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
SHA1=e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76
SHA2=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
LLAMA_TAG=b12969
LLAMA_SHA=e0cc727cd259ab9d6019c42fac923bada1ea6b99399922ee80b0ade3f4ed61f9
SERVER_PID=""
FAILED=0
FAILURES=""

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
phase() {
  local name="$1"; shift
  local t0 rc
  t0="$(date +%s)"
  log "== phase $name"
  "$@"
  rc=$?
  if [[ "$rc" == 0 ]]; then log "== phase $name ok ($(( $(date +%s) - t0 )) s)"
  else log "== phase $name FAILED rc=$rc ($(( $(date +%s) - t0 )) s)"; FAILED=1; FAILURES="$FAILURES $name"; fi
  return 0
}

# stage FILE SHA: reuse a verified copy (ours, or an earlier eval's on this node), else curl it.
stage() {
  local f="$1" sha="$2" src
  mkdir -p "$MODELS"
  # Skippy only loads a real file (no symlinks): hard-link a verified copy on this volume.
  [[ -L "$MODELS/$f" ]] && rm -f "$MODELS/$f" "$MODELS/$f.ok"
  if [[ -f "$MODELS/$f.ok" ]]; then return 0; fi
  for src in /Users/Shared/pi-eval/models /Users/Shared/spec-trial/models; do
    if [[ -f "$src/$f.ok" && ! -e "$MODELS/$f" ]]; then ln "$src/$f" "$MODELS/$f" && log "hard-linked $f from $src" && break; fi
  done
  if [[ ! -e "$MODELS/$f" ]]; then
    curl -fsSL --retry 5 -C - "$URL/$f" -o "$MODELS/$f.partial" && mv "$MODELS/$f.partial" "$MODELS/$f" || return 1
  fi
  echo "$sha  $MODELS/$f" | shasum -a 256 -c - && touch "$MODELS/$f.ok"
}

start_server() {
  # start_server TAG -> sets SERVER_PID; fails if not ready
  local tag="$1" i ready=0
  "$SKIPPY" --runtime-bundle "$BUNDLE" --debug serve \
    --model-path "$MODELS/$SHARD1" --model-id "$MODEL_ID" --ctx-size "$CTX" --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 \
    --speculative-strategy disabled --startup-timeout-secs 1500 \
    --telemetry-level "${TELEMETRY_LEVEL:-summary}" --telemetry-queue-capacity "${TELEMETRY_QUEUE:-1024}" \
    >"$OUT/server_$tag.stdout.log" 2>"$OUT/server_$tag.stderr.log" &
  SERVER_PID=$!
  for i in $(seq 1 1800); do
    if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    log "server $tag is not ready after ${i}s"
    tail -n 40 "$OUT/server_$tag.stderr.log" "$OUT/server_$tag.stdout.log" 2>/dev/null | cut -c1-300
    SERVER_PID=""
    return 1
  fi
  log "server $tag ready after ${i}s (pid $SERVER_PID)"
}

stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" i
  SERVER_PID=""
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  log "server $pid stopped"
}
trap 'stop_server' EXIT

run_membench() {
  "$SKIPPY" --runtime-bundle "$BUNDLE" --output json gpu-benchmark --timeout-secs 300 >"$OUT/membench.json" 2>"$OUT/membench.stderr.log"
  local rc=$?
  echo "QWEN4_RESULT membench $(tr -d '\n' < "$OUT/membench.json" | cut -c1-3000)"
  [[ "$rc" == 0 ]] || { tail -n 20 "$OUT/membench.stderr.log"; return "$rc"; }
}

# Upstream control: llama.cpp release build, same weights, same node.
run_upstream() {
  local d=/Users/Shared/qwen4-hillclimb/llama-$LLAMA_TAG lb
  mkdir -p "$d"
  if [[ ! -f "$d/ok" ]]; then
    curl -fsSL --retry 5 "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-bin-macos-arm64.tar.gz" -o "$d/llama.tgz" || return 1
    echo "$LLAMA_SHA  $d/llama.tgz" | shasum -a 256 -c - || return 1
    tar -xzf "$d/llama.tgz" -C "$d" && touch "$d/ok"
  fi
  lb="$(find "$d" -name llama-bench -type f | head -n 1)"
  "$lb" -m "$MODELS/$SHARD1" -ngl 999 -fa 1 -p 0 -n 128 -r 5 -o json >"$OUT/upstream_tg128.json" 2>"$OUT/upstream_tg128.log" || return 1
  python3 -c 'import json,sys; r=json.load(open(sys.argv[1]))[0]; print("QWEN4_RESULT upstream_tg128 " + json.dumps({"build": r.get("build_commit"), "avg_ts": round(r["avg_ts"], 2), "stddev_ts": round(r["stddev_ts"], 2)}))' "$OUT/upstream_tg128.json"
}

phase preflight bash "$HERE/preflight.sh"
phase stage_shard1 stage "$SHARD1" "$SHA1"
phase stage_shard2 stage "$SHARD2" "$SHA2"
phase membench run_membench

if start_server c1; then
  phase bench_c1 python3 "$HERE/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant UD-Q4_K_M \
    --extra-body "$EXTRA_BODY" --phases sanity,c1,prefill,ttft --reps "$REPS" --server-pid "$SERVER_PID" \
    --tag bench_c1 --out "$OUT/bench_c1.json"
else FAILED=1; FAILURES="$FAILURES server_c1"; fi
stop_server

# GPU profile: debug telemetry to stderr, Metal splitting graphs at op-class boundaries.
TELEMETRY_LEVEL=debug TELEMETRY_QUEUE=16384
export SKIPPY_TELEMETRY_STDERR=1 GGML_METAL_OP_PROFILE=1
CTX=4096 start_server profile || { FAILED=1; FAILURES="$FAILURES server_profile"; }
if [[ -n "$SERVER_PID" ]]; then
  phase profile_request python3 "$HERE/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant UD-Q4_K_M \
    --extra-body "$EXTRA_BODY" --phases profile --warm 32 --profile-tokens 64 --tag profile_request --out "$OUT/profile_request.json"
fi
stop_server
unset SKIPPY_TELEMETRY_STDERR GGML_METAL_OP_PROFILE
TELEMETRY_LEVEL=summary TELEMETRY_QUEUE=1024
window="$(python3 -c 'import json,sys; print("%d,%d" % tuple(json.load(open(sys.argv[1]))["profile"]["window_ns"]))' "$OUT/profile_request.json" 2>/dev/null)"
if [[ -n "$window" ]]; then
  phase profile python3 "$HERE/profile_from_spans.py" "$OUT/server_profile.stderr.log" --window "$window" --tag profile --out "$OUT/profile.json"
else log "no profile window; skipping"; FAILED=1; FAILURES="$FAILURES profile"; fi

phase upstream run_upstream

log "done; failed phases:${FAILURES:- none}"
exit "$FAILED"
