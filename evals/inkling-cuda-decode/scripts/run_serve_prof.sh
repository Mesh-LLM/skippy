#!/usr/bin/env bash
# CPU profile of Skippy serve during DFlash2 decode: where the host spends a speculative window while the GPU waits.
# perf record -g on the server while serve_bench runs (nsys CPU sampling when perf is unavailable).
#   PROF_ENV  space-separated NAME=VALUE settings for the server (default SKIPPY_DFLASH_CHOOSER=0 LLAMA_GRAPH_SLOTS=8
#             LLAMA_GRAPH_SLOTS_MIN_NODES=0)
# Exits nonzero when the server does not come up or the bench fails.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
SR="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"; D="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
PORT=19420; BASE="http://127.0.0.1:$PORT"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh" || exit 1
# `just build` makes the native runtime bundle the server loads (target/debug/native-runtimes) as well as
# the debug CLI; PROF_RELEASE=1 (default) then adds the optimized Rust frontend the benchmarks use.
(cd "$SR" && just build backend=cuda cuda_arch=121) >"$OUT/just-build.log" 2>&1 || { grep -m 20 error "$OUT/just-build.log"; tail -n 20 "$OUT/just-build.log"; exit 1; }
SKIPPY_BIN="$SR/target/debug/skippy"
if [[ "${PROF_RELEASE:-1}" == 1 ]]; then
  log "release build of the CLI"
  (cd "$SR" && cargo build --release --locked -p skippy-cli --features dynamic-native-runtime) >"$OUT/cargo-release.log" 2>&1 || { grep -m 20 error "$OUT/cargo-release.log"; exit 1; }
  SKIPPY_BIN="$SR/target/release/skippy"
fi
export_settings "${PROF_ENV:-SKIPPY_DFLASH_CHOOSER=0 LLAMA_GRAPH_SLOTS=8 LLAMA_GRAPH_SLOTS_MIN_NODES=0}"
"$SKIPPY_BIN" --runtime-bundle "$SR/target/debug/native-runtimes" serve --model-path "$M" --model-id inkling-2-mini \
  --ctx-size 16384 --n-gpu-layers 999 --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 \
  --speculative-strategy dflash --draft-model-path "$D" >"$OUT/srv.out" 2>"$OUT/srv.err" &
SP=$!; trap 'kill -INT $SP 2>/dev/null' EXIT
wait_ready "$SP" "$BASE/v1/models" || { log "server pid $SP not ready"; tail -n 5 "$OUT/srv.out" "$OUT/srv.err" | cut -c1-300; ps -ef | grep -E 'skippy|llama' | grep -v grep | head; exit 1; }
# warm-up request before the profile
curl -sf -m 300 "$BASE/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32,"temperature":0}' >/dev/null \
  || { log "warm-up request failed"; exit 1; }
bench() { python3 "$HERE/serve_bench.py" "$BASE" inkling-2-mini prof "$OUT/texts" 1 | tee "$OUT/serve.txt" | grep -E 'SUMMARY|FAILED'; }
PERF=$(command -v perf || true)
PROBE=""
for opts in "-F 999 -g" "-g" "-e cpu-clock:u -g"; do
  # shellcheck disable=SC2086
  if [[ -n "$PERF" ]] && "$PERF" record $opts -p $SP -o "$OUT/perf-probe.data" -- sleep 1 >>"$OUT/perf-probe.log" 2>&1; then PROBE="$opts"; break; fi
done
if [[ -n "$PROBE" ]]; then
  log "perf on pid $SP with [$PROBE]"
  # shellcheck disable=SC2086
  "$PERF" record $PROBE -p $SP -o "$OUT/perf.data" >"$OUT/perf-record.log" 2>&1 &
  PP=$!
  bench; brc=$?
  kill -INT $PP; wait $PP
  "$PERF" report -i "$OUT/perf.data" --stdio --no-children --sort comm,dso,symbol --percent-limit 0.5 2>/dev/null | grep -v '^$' | head -n 120 | sed 's/^/INKLING_PROF /'
  "$PERF" report -i "$OUT/perf.data" --stdio --no-children --sort tid --percent-limit 1 2>/dev/null | grep -v '^#' | grep -v '^$' | head -n 20 | sed 's/^/INKLING_PROF_TID /'
else
  log "perf unavailable (perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)); using nsys CPU sampling"
  # the sampler runs for as long as the bench does, then is stopped
  nsys profile -s cpu --cpuctxsw=process-tree -t osrt -p none --attach-pid=$SP -o "$OUT/cpu" -f true -- sleep 86400 \
    >"$OUT/nsys-cpu.log" 2>&1 &
  PP=$!
  bench; brc=$?
  kill -INT $PP 2>/dev/null; wait $PP 2>/dev/null
  if [[ -s "$OUT/cpu.nsys-rep" ]]; then echo "INKLING_PROF nsys CPU samples in $OUT/cpu.nsys-rep"
  else echo "INKLING_PROF nsys attach not supported here; see $OUT/nsys-cpu.log"; fi
fi
[[ $brc == 0 ]] || { log "bench failed"; exit 1; }
log done
