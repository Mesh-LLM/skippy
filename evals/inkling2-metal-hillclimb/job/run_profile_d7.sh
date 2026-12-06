#!/usr/bin/env bash
# In-job driver: where does depth-7 decode time go, now that acceptance is 100%?
#
# The goal is 105 tok/s and Skippy already measures 106.30 on the archive
# fixture, but Atomic reaches 113.35 on the same node, so the remaining work is
# finding the ~7 tok/s. The depth trace says verify+overhead is 81% of decode
# and impl->draft() is 19%; the last per-class profile predates the acceptance
# fix and pointed at routed experts at 42.7% with one GEMV per (row, expert).
#
# This driver re-runs that profile on the current tree: the server runs with
# Metal op-class profiling on, one warm archive-fixture bench at depth 7, and
# the op-class and signature table lands in the job log.
#
# Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

if [[ ! -f scripts/prepare-llama.sh && -n "${JIANYANG_REPO_DIR:-}" ]]; then
  cd "$JIANYANG_REPO_DIR" || exit 90
fi
[[ -f scripts/prepare-llama.sh ]] || { echo "not in the skippy checkout: $PWD"; exit 90; }
WORK="${JIANYANG_WORK_DIR:-$PWD/work}"
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-prof}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
PORT="${INKLING2_PORT:-19540}"

MODEL_REPO="AtomicChat/Inkling-2-Mini-GGUF"
MODEL_REV="309509848b3151419aa26d069eb03db57fd29a00"
MODEL_FILE="Inkling-2-Mini-AD-IQ2_M.gguf"
DRAFT_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"
MODEL_SHA="7321d77bd62fb1b4ee620ec12e677a4b4b99668d083c1e6e350fd1c3376e29bf"
DRAFT_SHA="f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# ---- build -------------------------------------------------------------------
if [[ ! -x "$OUT/bin/llama-server" ]]; then
  log "preparing the pinned llama.cpp tree"
  if ! bash scripts/prepare-llama.sh pinned > "$OUT/prepare.log" 2>&1; then
    log "FATAL: prepare-llama failed"; tail -n 30 "$OUT/prepare.log"; exit 1
  fi
  log "applying the DSpark drafter patch series"
  if ! git -C .deps/llama.cpp apply --check "$WORK/dspark-series.patch"; then
    log "FATAL: patch does not apply to the prepared tree"; exit 1
  fi
  git -C .deps/llama.cpp apply "$WORK/dspark-series.patch" || exit 1
  rm -rf "$OUT/llama-build"
  cmake -S .deps/llama.cpp -B "$OUT/llama-build" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_UI_GZIP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_METAL=ON \
    -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
    > "$OUT/cmake.log" 2>&1 || { log "FATAL: cmake configure failed"; tail -n 30 "$OUT/cmake.log"; exit 1; }
  cmake --build "$OUT/llama-build" --target llama-server -j 8 \
    > "$OUT/build.log" 2>&1 || { log "FATAL: skippy build failed"; tail -n 30 "$OUT/build.log"; exit 1; }
  mkdir -p "$OUT/bin"
  cp "$OUT/llama-build/bin/llama-server" "$OUT/bin/" || exit 1
  cp "$OUT/llama-build/bin/"*.dylib "$OUT/bin/" 2>/dev/null || true
fi
SERVER="$OUT/bin/llama-server"
log "server: $SERVER"

# ---- models ------------------------------------------------------------------
fetch() { # repo file revision dest
  if command -v hf >/dev/null 2>&1; then
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" \
      hf download "$1" "$2" --revision "$3" --local-dir "$4" >/dev/null 2>&1
  else
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" python3 - "$1" "$2" "$3" "$4" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3], local_dir=sys.argv[4]))
PY
  fi
}
MODEL="$OUT/models/$MODEL_FILE"
DRAFT="$OUT/models/$DRAFT_FILE"
if [[ ! -f "$MODEL" ]]; then
  fetch "$MODEL_REPO" "$MODEL_FILE" "$MODEL_REV" "$OUT/models" || { log "FATAL: model download failed"; exit 1; }
fi
if [[ ! -f "$DRAFT" ]]; then
  fetch "$MODEL_REPO" "$DRAFT_FILE" "$MODEL_REV" "$OUT/models" || { log "FATAL: draft download failed"; exit 1; }
fi
for pair in "$MODEL:$MODEL_SHA" "$DRAFT:$DRAFT_SHA"; do
  f="${pair%%:*}"; want="${pair##*:}"
  got="$(shasum -a 256 "$f" | awk '{print $1}')"
  [[ "$got" == "$want" ]] || { log "FATAL: sha256 mismatch for $(basename "$f")"; exit 1; }
done
log "models verified"

# ---- profile run ----------------------------------------------------------------
KV="-ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0"
FAIL=0
log "node load before the profile: $(uptime)"
log "bench archive-d7-profile (depth 7, Metal op profiling on)"
env GGML_METAL_OP_PROFILE=1 SKIPPY_TELEMETRY_STDERR=1 \
  BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
  BENCH_PROMPT="$WORK/archive.txt" \
  BENCH_PROMPT_SHA256=a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0 \
  BENCH_PORT="$PORT" BENCH_TAG="archive-d7-profile" \
  BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS=1 BENCH_DEPTH=7 \
  BENCH_LOG="$OUT/server-profile.log" \
  BENCH_EXTRA="-np 1 -fa on $KV" \
    python3 "$WORK/bench_dspark.py" > "$OUT/result-profile.json" 2>&1 || {
      log "profile bench FAILED"; tail -n 5 "$OUT/result-profile.json"; FAIL=1; }

log "dumping the result into the job log"
grep -h '^INKLING2_RESULT ' "$OUT/result-profile.json" | tail -1 || echo '(no result line)'

# ---- profile output -------------------------------------------------------------
# dump every profiling and telemetry line the server emitted, by marker: the
# per-op-class table, per-signature lines and the trace-level statistics. The
# lesson from the parity work applies here too - extract by marker, never by a
# guessed line offset, and dump failures as well as successes.
log "dumping profile output by marker"
for f in "$OUT/server-profile.log"; do
  [[ -f "$f" ]] || continue
  grep -n 'profile\|op class\|signature\|dur(b,g,a)\|#calls(b,g,a)\|statistics\|routed\|GEMV\|mul_mat' "$f" | head -200
done

log "full server log line count: $(wc -l < "$OUT/server-profile.log" 2>/dev/null || echo 0)"
log "done (fail=$FAIL)"
exit $FAIL