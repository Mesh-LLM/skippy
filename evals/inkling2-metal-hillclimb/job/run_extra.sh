#!/usr/bin/env bash
# Supplementary Inkling 2 Mini IQ4_NL baseline phases, run after the committed
# run_baseline.sh (c1, c4, prefill 2k/8k, TTFT, class-level GPU profile, ceilings).
# Adds: pp512/tg512 and pp2048/tg512, prefill 512/4096, more c4 samples, the 20-prompt
# greedy quality set, a DSpark-on (native-mtp) c1 run with its acceptance counters, and
# llama-bench pp512/tg512 when the tool can be built. Servers are stopped (TERM, wait,
# escalate) between phases; one GPU job at a time. Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$S/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling2-hillclimb}"
mkdir -p "$OUT/quality"
SKIPPY="$REPO/target/debug/skippy"
BUNDLE="$REPO/target/debug/native-runtimes"
PORT="${INKLING2_PORT:-19338}"
BASE="http://127.0.0.1:$PORT"
MODEL_ID="inkling2-mini"
MODEL="$(cat "$OUT/model_IQ4_NL.path" 2>/dev/null)"
SRV=""
FAIL=0

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
phase() {
  local name="$1"; shift
  local t0 rc
  t0="$(date +%s)"
  log "== extra phase $name"
  "$@"
  rc=$?
  if [[ "$rc" == 0 ]]; then log "== extra phase $name ok ($(( $(date +%s) - t0 )) s)"
  else log "== extra phase $name FAILED rc=$rc ($(( $(date +%s) - t0 )) s)"; FAIL=1; fi
  return 0
}
start() {
  # start TAG CTX CONCURRENCY STRATEGY
  local tag="$1" ctx="$2" conc="$3" strat="$4" i ready=0
  "$SKIPPY" --runtime-bundle "$BUNDLE" --debug serve \
    --model-path "$MODEL" --model-id "$MODEL_ID" --ctx-size "$ctx" --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency "$conc" --speculative-strategy "$strat" \
    --startup-timeout-secs 1500 --telemetry-level summary \
    >"$OUT/server_$tag.stdout.log" 2>"$OUT/server_$tag.stderr.log" &
  SRV=$!
  for i in $(seq 1 1800); do
    if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SRV" 2>/dev/null || break
    sleep 1
  done
  if [[ "$ready" != 1 ]]; then
    log "server $tag not ready; last stderr:"; tail -n 30 "$OUT/server_$tag.stderr.log" 2>/dev/null | cut -c1-400
    SRV=""; return 1
  fi
  log "server $tag ready after ${i}s (pid $SRV, strategy $strat, ctx $ctx, conc $conc)"
}
stop() {
  [[ -n "$SRV" ]] || return 0
  local pid="$SRV" i
  SRV=""
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && { log "server $pid ignored SIGTERM; SIGKILL"; kill -KILL "$pid" 2>/dev/null; }
  wait "$pid" 2>/dev/null
  log "server $pid stopped"
}
trap 'stop' EXIT

[[ -x "$SKIPPY" && -s "$OUT/model_IQ4_NL.path" ]] || { log "extra: skippy binary or IQ4_NL model path missing"; exit 1; }
log "extra: model $MODEL ($(stat -f %z "$MODEL" 2>/dev/null) bytes)"
others="$(ps -axo pid,pcpu,etime,command | grep -E '[s]kippy .*serve' | head -n 5)"
[[ -n "$others" ]] && { log "WARNING: other skippy servers on this host:"; echo "$others" | cut -c1-200; }

if start x_target 12288 1 disabled; then
  phase pp_tg python3 "$S/extra_bench.py" --base-url "$BASE" --phases pp_tg --pp 512,2048 --tg 512 --reps "${INKLING2_REPS:-6}" \
    --tag pp_tg_IQ4_NL --out "$OUT/pp_tg_IQ4_NL.json"
  phase prefill_more python3 "$S/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL --phases prefill \
    --prefill-lengths 512,4096 --tag prefill_more_IQ4_NL --out "$OUT/prefill_more_IQ4_NL.json"
  phase quality python3 "$S/extra_bench.py" --base-url "$BASE" --phases quality --max-tokens 512 \
    --tag quality_IQ4_NL --out "$OUT/quality/inkling2-mini_IQ4_NL_greedy.json"
fi
stop
pmset -g therm 2>/dev/null | tr '\n' ' '; echo

if start x_c4b 12288 4 disabled; then
  phase c4_more python3 "$S/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL --phases c4 \
    --concurrency 4 --reps 6 --tag bench_c4_more_IQ4_NL --out "$OUT/bench_c4_more_IQ4_NL.json"
fi
stop

if start x_dspark 12288 1 native-mtp; then
  phase accept_dspark python3 "$S/extra_bench.py" --base-url "$BASE" --phases accept --reps 6 \
    --tag accept_IQ4_NL_dspark --out "$OUT/accept_IQ4_NL_dspark.json"
  phase c1_dspark python3 "$S/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL --phases sanity,c1 \
    --reps 6 --tag bench_c1_IQ4_NL_dspark --out "$OUT/bench_c1_IQ4_NL_dspark.json"
fi
stop
log "dspark server log: $(grep -c -i -E 'draft|dspark|mtp' "$OUT/server_x_dspark.stderr.log" 2>/dev/null) speculation-related lines; first few:"
grep -i -E 'draft|dspark|mtp' "$OUT/server_x_dspark.stderr.log" 2>/dev/null | head -n 10 | cut -c1-300

# llama-bench pp512/tg512: raw llama.cpp at the same pin, as a cross-check on Skippy's serving bench.
run_llama_bench() {
  local lb cache bd
  # build dir is .deps/llama-build/build-stage-abi-dynamic-metal-<hash> (scripts/build-llama.sh)
  lb="$(find "$REPO/.deps/llama-build" "$REPO/target" -maxdepth 8 -type f -name llama-bench 2>/dev/null | head -n 1)"
  if [[ -z "$lb" ]]; then
    cache="$(grep -l -E '^GGML_METAL:BOOL=ON' "$REPO"/.deps/llama-build/*/CMakeCache.txt "$REPO"/target/*/CMakeCache.txt "$REPO"/target/*/*/CMakeCache.txt 2>/dev/null | head -n 1)"
    if [[ -n "$cache" ]]; then
      bd="$(dirname "$cache")"
      log "building llama-bench in $bd"
      ( cd "$bd" && cmake --build . --target llama-bench --parallel 16 ) >"$OUT/llama_bench_build.log" 2>&1 &
      local p=$! w
      ( sleep 900; kill "$p" 2>/dev/null ) & w=$!
      wait "$p"; kill "$w" 2>/dev/null
      tail -n 5 "$OUT/llama_bench_build.log"
      lb="$(find "$bd" -type f -name llama-bench 2>/dev/null | head -n 1)"
    fi
  fi
  [[ -x "$lb" ]] || { log "llama-bench not available"; return 1; }
  log "llama-bench: $lb"
  "$lb" -m "$MODEL" -p 512 -n 512 -ngl 999 -r 3 -o json >"$OUT/llama_bench.json" 2>"$OUT/llama_bench.err"
  local rc=$?
  cat "$OUT/llama_bench.json"
  [[ "$rc" == 0 ]] || tail -n 20 "$OUT/llama_bench.err"
  return "$rc"
}
phase llama_bench run_llama_bench

pmset -g therm 2>/dev/null | tr '\n' ' '; echo
log "extra finished FAIL=$FAIL"
exit "$FAIL"
