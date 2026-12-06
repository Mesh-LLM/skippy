#!/usr/bin/env bash
# Where a DFlash2 round spends GPU time: llama-server built from Skippy's prepared llama.cpp
# (instrumented, env-gated), Qwen4 + the converted RadixArk draft. Arms: no speculation,
# dflash2 (n_max $DMAX), dflash2 with GI_GPU_IDLE, then a serialized per-op profile of a short
# dflash2 run. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"; D="$MODELS/Qwen4-35B-A3B-DFlash2-RadixArk-BF16.gguf"
PORT=19367; BASE="http://127.0.0.1:$PORT"; DMAX="${QWEN4_DFLASH_MAX:-7}"
EXTRA='{"chat_template_kwargs":{"reasoning_effort":"low"}}'
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_dflash2.sh" || exit 1
cd "$REPO" && just llama-prepare >"$OUT/prepare.log" 2>&1 || { tail -n 20 "$OUT/prepare.log"; exit 1; }
mkdir -p "$REPO/target"; W="$REPO/target/qwen4-specprof"; rm -rf "$W"; cp -R .deps/llama.cpp "$W"; rm -rf "$W/build"
python3 "$HERE/../instr/instr.py" "$W" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF >"$OUT/cmake.log" 2>&1 || { tail -n 20 "$OUT/cmake.log"; exit 1; }
cmake --build "$W/build" --target llama-server -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
LS="$W/build/bin/llama-server"; log "built llama-server from $(git -C .deps/llama.cpp rev-parse --short HEAD)"
SP=""
start() { # start TAG ENV... -- ARGS...
  local tag="$1"; shift; local envs=(); while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done; shift
  env "${envs[@]+"${envs[@]}"}" "$LS" -m "$M" -c 16384 -np 1 -ngl 999 -fa on --jinja --no-webui --host 127.0.0.1 --port "$PORT" "$@" >"$OUT/srv_$tag.log" 2>&1 &
  SP=$!; local i; for i in $(seq 1 900); do curl -sf -m 3 "$BASE/health" >/dev/null 2>&1 && return 0; kill -0 $SP 2>/dev/null || break; sleep 1; done
  log "server $tag failed"; tail -n 20 "$OUT/srv_$tag.log" | cut -c1-250; SP=""; return 1
}
stop() { [[ -n "$SP" ]] || return 0; kill -INT $SP 2>/dev/null; local i; for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -KILL $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; }
trap stop EXIT
SPEC=(-md "$D" -ngld 999 --spec-type draft-dflash2 --spec-draft-n-max "$DMAX")
start off -- && { python3 "$HERE/code_bench.py" "$BASE" q off "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
start dflash -- "${SPEC[@]}" && { python3 "$HERE/code_bench.py" "$BASE" q dflash "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
grep -E "draft acceptance|statistics|t_draft|draft_time|n_draft" "$OUT/srv_dflash.log" | tail -n 4 | cut -c1-250 | sed 's/^/QWEN4_SRVLOG /'
start idle GI_GPU_IDLE=1 -- "${SPEC[@]}" && { python3 "$HERE/code_bench.py" "$BASE" q idle "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
grep -o 'GI_GPU_IDLE.*' "$OUT/srv_idle.log" | tail -n 1 | sed 's/^/QWEN4_IDLE /'
start prof GI_OP_PROFILE=1 -- "${SPEC[@]}" && { CODE_BENCH_PROMPTS=2 CODE_BENCH_TOKENS=128 python3 "$HERE/code_bench.py" "$BASE" q prof "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
grep -E "^GI_PROF" "$OUT/srv_prof.log" > "$OUT/opprof_spec.txt"; sed 's/^/QWEN4_OPPROF /' "$OUT/opprof_spec.txt" | head -n 60
log done
