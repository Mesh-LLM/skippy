#!/usr/bin/env bash
# Skippy serve on a DGX Spark, speculation off vs DFlash2 (maternion Q8_0 draft), with serve_bench.py
# (the public vLLM Inkling-on-Spark recipe's protocol). Builds Skippy with `just build backend=cuda`.
# SERVE_ROUNDS interleaved rounds (default 2); SERVE_EXTRA adds serve arguments to both arms;
# SERVE_DFLASH_EXTRA adds arguments to the DFlash2 arm only. SERVE_REPEATS (default 3) repeats per prompt;
# INKLING_PROMPTS=wide runs 15 prompts instead of the recipe's 3. serve.txt holds this run's rows only. The run
# stops and exits nonzero at the first arm whose server does not come up or whose bench fails.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SR="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
M="${SERVE_MODEL:-$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf}"; D="${SERVE_DRAFT:-$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf}" # SERVE_DRAFT / SERVE_MODEL: another drafter or target file, e.g. a requant
PORT=19418; BASE="http://127.0.0.1:$PORT"; MODEL_ID=inkling-2-mini
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
# shellcheck source=common.sh
source "$HERE/common.sh"
timeout 2400 env INKLING_MODEL_DIR="$MODELS" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
# kit-only instrumentation of the prepared tree before the build: SERVE_INSTR="script.py ..." (in instr/)
for ins in ${SERVE_INSTR:-}; do python3 "$HERE/../instr/$ins" "${LLAMA_WORKDIR:-$SR/.deps/llama.cpp}" || exit 1; done
log "build"
(cd "$SR" && just build backend=cuda cuda_arch=121) >"$OUT/just-build.log" 2>&1 || { grep -m 20 -E 'error' "$OUT/just-build.log"; tail -n 30 "$OUT/just-build.log"; exit 1; }
SKIPPY="$SR/target/debug/skippy"; BUNDLE="$SR/target/debug/native-runtimes"
# SERVE_RELEASE=1: an optimized Rust frontend (the native runtime is optimized either way)
if [[ "${SERVE_RELEASE:-0}" == 1 ]]; then
  log "release build of the CLI"
  (cd "$SR" && cargo build --release --locked -p skippy-cli --features dynamic-native-runtime) >"$OUT/cargo-release.log" 2>&1 || { grep -m 20 error "$OUT/cargo-release.log"; exit 1; }
  SKIPPY="$SR/target/release/skippy"
fi
log "skippy binary: $SKIPPY"
SP=""
start() { local tag="$1"; shift
  "$SKIPPY" --runtime-bundle "$BUNDLE" serve --model-path "$M" --model-id "$MODEL_ID" --ctx-size 16384 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 ${SERVE_EXTRA:-} "$@" >"$OUT/srv_$tag.out" 2>"$OUT/srv_$tag.err" &
  SP=$!
  wait_ready "$SP" "$BASE/v1/models" || { log "server $tag not ready"; tail -n 20 "$OUT/srv_$tag.out" "$OUT/srv_$tag.err" | cut -c1-250; stop; return 1; }
}
stop() { [[ -n "$SP" ]] || return 0; kill -INT $SP 2>/dev/null; local i; for i in $(seq 1 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -KILL $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; }
trap stop EXIT
# the bench's status (pipefail: the bench failed or printed no summary) is kept across the server's shutdown
arm() { local tag="$1" rc; shift
  start "$tag" "$@" || return 1
  python3 "$HERE/serve_bench.py" "$BASE" "$MODEL_ID" "$tag" "$OUT/texts" "${SERVE_REPEATS:-3}" | tee -a "$OUT/serve.txt" | grep -E 'SUMMARY|FAILED'
  rc=$?
  stop
  [[ $rc == 0 ]] || log "arm $tag failed"
  return $rc
}
# SERVE_DFLASH_ENVS: ';'-separated environment sets, one DFlash2 arm each (DEFAULT=1 for none); SERVE_SKIP_OFF=1 skips
# the speculation-off arm
IFS=';' read -r -a DENVS <<< "${SERVE_DFLASH_ENVS:-DEFAULT=1}"
: >"$OUT/serve.txt"
for r in $(seq 1 "${SERVE_ROUNDS:-2}"); do
  [[ "${SERVE_SKIP_OFF:-0}" == 1 ]] || arm "off_r$r" --speculative-strategy disabled || exit 1
  for k in "${!DENVS[@]}"; do
    tag="dflash_r$r"; [[ ${#DENVS[@]} -gt 1 ]] && tag="dflash${k}_r$r"
    echo "INKLING_SERVE_ARM tag=$tag env=[${DENVS[$k]}]"
    # the server inherits the arm's environment; the subshell keeps it from the later arms
    # shellcheck disable=SC2086
    ( export ${DENVS[$k]}; arm "$tag" --speculative-strategy dflash --draft-model-path "$D" ${SERVE_DFLASH_EXTRA:-} ) || exit 1
  done
done
grep -hiE 'dflash|draft|verify|block' "$OUT"/srv_dflash_r1.err "$OUT"/srv_dflash_r1.out 2>/dev/null | head -n 40 > "$OUT/dflash_log_excerpt.txt"
tar -czf "$OUT/texts.tgz" -C "$OUT" texts 2>/dev/null
log done
