#!/usr/bin/env bash
# In-job driver: the post-fix Skippy measurement, and the three-way fixture
# reproduction when the Atomic reference tree is present.
#
# Builds the patched Skippy tree (and stock llama.cpp at the Skippy upstream
# pin, and the Atomic engine at the fixture pin when its tree is available),
# verifies both GGUFs, then runs interleaved reps on one node:
#   host   = Skippy, host-copy injection (the new default, reference parity)
#   dev    = Skippy with INKLING2_DEV_FEATURES=1 (device-buffer injection A/B)
#   t0     = Skippy depth 0 (target-only anchor for the rep)
#   stock  = stock llama.cpp at the Skippy upstream pin, target-only
#   atomic = Atomic engine at the published 14436 MiB budget flags
#
# The Atomic fixture commit cf192cbf is orphaned upstream: the only branch that
# carried it was deleted, so no ref resolves it and a fresh clone cannot check
# it out. Its tree is 10.8 MB packed, far above the spawn environment cap, so
# it is looked for in $WORK/atomic-pin.tgz or on the campaign branch and the
# Atomic reps are skipped when neither is present.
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
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-parity}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
REPS="${INKLING2_REPS:-3}"
PORT="${INKLING2_PORT:-19500}"

MODEL_REPO="AtomicChat/Inkling-2-Mini-GGUF"
MODEL_REV="309509848b3151419aa26d069eb03db57fd29a00"
MODEL_FILE="Inkling-2-Mini-AD-IQ2_M.gguf"
DRAFT_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"
MODEL_SHA="7321d77bd62fb1b4ee620ec12e677a4b4b99668d083c1e6e350fd1c3376e29bf"
DRAFT_SHA="f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992"

ATOMIC_SHA="cf192cbf165d715eea845eb572a2510b07bba85d"
ATOMIC_SRC="${ATOMIC_SRC:-$WORK/atomic-src}"
STOCK_PIN="$(tr -d '[:space:]' < llama_cpp/upstream.txt)"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# ---- skippy build ----------------------------------------------------------
if [[ ! -x "$OUT/bin/llama-server" ]]; then
  log "preparing the pinned llama.cpp tree"
  if ! bash scripts/prepare-llama.sh pinned > "$OUT/prepare.log" 2>&1; then
    log "FATAL: prepare-llama failed"; tail -n 30 "$OUT/prepare.log"; exit 1
  fi
  log "applying the DSpark drafter patch series"
  if ! git -C .deps/llama.cpp apply --check "$WORK/dspark-series.patch"; then
    log "FATAL: patch does not apply to the prepared tree"; tail -n 5 "$OUT/prepare.log"; exit 1
  fi
  git -C .deps/llama.cpp apply "$WORK/dspark-series.patch" || exit 1
  rm -rf "$OUT/llama-build"
  cmake -S .deps/llama.cpp -B "$OUT/llama-build" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_UI_GZIP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_METAL=ON \
    -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
    > "$OUT/cmake.log" 2>&1 || { log "FATAL: cmake configure failed"; tail -n 30 "$OUT/cmake.log"; exit 1; }
  grep -q 'inkling2-dspark' "$OUT/llama-build/src/CMakeFiles/llama.dir/build.make" || {
    log "FATAL: the drafter source is not in the build"; exit 1; }
  cmake --build "$OUT/llama-build" --target llama-server -j 8 \
    > "$OUT/build.log" 2>&1 || { log "FATAL: skippy build failed"; tail -n 30 "$OUT/build.log"; exit 1; }
  mkdir -p "$OUT/bin"
  cp "$OUT/llama-build/bin/llama-server" "$OUT/bin/" || exit 1
  cp "$OUT/llama-build/bin/"*.dylib "$OUT/bin/" 2>/dev/null || true
fi
SKIPPY="$OUT/bin/llama-server"
log "skippy server: $SKIPPY"

# ---- atomic build (optional) -------------------------------------------------
ATOMIC="$OUT/atomic-engine/build-metal/bin/llama-server"
HAVE_ATOMIC=0
if [[ -x "$ATOMIC" ]]; then
  HAVE_ATOMIC=1
else
  ATOMIC_PIN_TGZ="${ATOMIC_PIN_TGZ:-}"
  if [[ -z "$ATOMIC_PIN_TGZ" && -f "$WORK/atomic-pin.tgz" ]]; then
    ATOMIC_PIN_TGZ="$WORK/atomic-pin.tgz"
  elif [[ -z "$ATOMIC_PIN_TGZ" ]]; then
    ATOMIC_PIN_TGZ="$PWD/evals/inkling2-metal-hillclimb/job/atomic-pin.tgz"
  fi
  if [[ -f "$ATOMIC_PIN_TGZ" ]]; then
    log "extracting the Atomic pin from $ATOMIC_PIN_TGZ"
    mkdir -p "$ATOMIC_SRC"
    tar -xzf "$ATOMIC_PIN_TGZ" -C "$ATOMIC_SRC" || { log "FATAL: atomic tree extract failed"; exit 1; }
  fi
  if [[ -f "$ATOMIC_SRC/src/models/inkling2-dspark.cpp" ]]; then
    log "bundled atomic tree: $(find "$ATOMIC_SRC" -name '*.cpp' | wc -l | tr -d ' ') cpp files, pin $ATOMIC_SHA"
    # the local diagnostics in the bundled tree are additive LOG_WRN lines; drop
    # them so the reference engine runs exactly as published
    if [[ -f "$WORK/atomic-diag.patch" ]]; then
      git -C "$ATOMIC_SRC" apply -R "$WORK/atomic-diag.patch" \
        > "$OUT/atomic-diag-revert.log" 2>&1 || {
        log "FATAL: could not revert the atomic diagnostics"; tail -n 20 "$OUT/atomic-diag-revert.log"; exit 1; }
    fi
    if grep -q 'DSPARK_DRAFT' "$ATOMIC_SRC/common/speculative.cpp"; then
      log "FATAL: the diagnostic patch is still applied"; exit 1
    fi
    log "building the Atomic engine (this takes a while)"
    cmake -S "$ATOMIC_SRC" -B "$OUT/atomic-engine/build-metal" \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_COMMIT="$ATOMIC_SHA" \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF \
      -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=OFF -DGGML_CCACHE=OFF \
      > "$OUT/atomic-cmake.log" 2>&1 || { log "FATAL: atomic cmake failed"; tail -n 30 "$OUT/atomic-cmake.log"; exit 1; }
    cmake --build "$OUT/atomic-engine/build-metal" --target llama-server -j 8 \
      > "$OUT/atomic-build.log" 2>&1 || { log "FATAL: atomic build failed"; tail -n 30 "$OUT/atomic-build.log"; exit 1; }
    HAVE_ATOMIC=1
  else
    log "no Atomic reference tree at $ATOMIC_SRC; the atomic reps will be skipped"
  fi
fi
[[ $HAVE_ATOMIC == 1 ]] && log "atomic server: $ATOMIC"

# ---- stock build (the published baseline row) -------------------------------
STOCK="$OUT/stock-build/bin/llama-server"
if [[ ! -x "$STOCK" ]]; then
  log "preparing stock llama.cpp at $STOCK_PIN"
  if ! LLAMA_WORKDIR="$OUT/stock-src" bash scripts/prepare-llama.sh pinned \
      > "$OUT/stock-prepare.log" 2>&1; then
    log "FATAL: stock prepare failed"; tail -n 30 "$OUT/stock-prepare.log"; exit 1
  fi
  git -C "$OUT/stock-src" rev-parse HEAD > "$OUT/stock-rev.txt" || exit 1
  log "stock tree at $(cat "$OUT/stock-rev.txt")"
  cmake -S "$OUT/stock-src" -B "$OUT/stock-build" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_UI_GZIP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_METAL=ON \
    -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
    > "$OUT/stock-cmake.log" 2>&1 || { log "FATAL: stock cmake failed"; tail -n 30 "$OUT/stock-cmake.log"; exit 1; }
  cmake --build "$OUT/stock-build" --target llama-server -j 8 \
    > "$OUT/stock-build.log" 2>&1 || { log "FATAL: stock build failed"; tail -n 30 "$OUT/stock-build.log"; exit 1; }
  mkdir -p "$OUT/stock-bin"
  cp "$OUT/stock-build/bin/llama-server" "$OUT/stock-bin/" || exit 1
  cp "$OUT/stock-build/bin/"*.dylib "$OUT/stock-bin/" 2>/dev/null || true
fi
log "stock server: $STOCK"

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
  log "downloading $MODEL_FILE"
  fetch "$MODEL_REPO" "$MODEL_FILE" "$MODEL_REV" "$OUT/models" || { log "FATAL: model download failed"; exit 1; }
fi
if [[ ! -f "$DRAFT" ]]; then
  log "downloading $DRAFT_FILE"
  fetch "$MODEL_REPO" "$DRAFT_FILE" "$MODEL_REV" "$OUT/models" || { log "FATAL: draft download failed"; exit 1; }
fi
for pair in "$MODEL:$MODEL_SHA" "$DRAFT:$DRAFT_SHA"; do
  f="${pair%%:*}"; want="${pair##*:}"
  got="$(shasum -a 256 "$f" | awk '{print $1}')"
  if [[ "$got" != "$want" ]]; then
    log "FATAL: sha256 mismatch for $(basename "$f"): $got"; exit 1
  fi
done
log "models verified"

# ---- interleaved reps ---------------------------------------------------------
# one bench invocation per engine config and rep; each starts a fresh server
run_bench() { # tag server depth extra env...
  local tag="$1" server="$2" depth="$3" extra="$4"; shift 4
  log "bench $tag (depth $depth)"
  env "$@" \
  BENCH_SERVER="$server" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
  BENCH_PROMPT="$WORK/archive.txt" BENCH_PORT="$PORT" BENCH_TAG="$tag" \
  BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS=1 BENCH_DEPTH="$depth" \
  BENCH_LOG="$OUT/server-$tag.log" BENCH_EXTRA="$extra" \
  BENCH_METRICS=1 \
    python3 "$WORK/bench_dspark.py" > "$OUT/result-$tag.json" 2>&1 || {
      log "$tag FAILED"; tail -n 5 "$OUT/result-$tag.json"; return 1; }
  grep -o '"median_tps": [0-9.]*' "$OUT/result-$tag.json" | head -1
  return 0
}

KV="-ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0"
FAIL=0
log "node load before reps: $(uptime)"
for ((r=1; r<=REPS; r++)); do
  log "=== rep $r/$REPS ==="
  run_bench "host-r$r" "$SKIPPY" 7 "-np 1 -fa on $KV" \
    DSPARK_CTX=1 DSPARK_DRAFT=1 || FAIL=1
  if [[ $HAVE_ATOMIC == 1 ]]; then
    run_bench "atomic-r$r" "$ATOMIC" 7 \
      "-np 1 --engine-budget-mib 14436 -fa on $KV -t 8 -tb 8 --temp 0 --cache-ram 0 --ctx-checkpoints 0 --no-warmup --metrics" || FAIL=1
  fi
  run_bench "dev-r$r" "$SKIPPY" 7 "-np 1 -fa on $KV" \
    INKLING2_DEV_FEATURES=1 DSPARK_CTX=1 DSPARK_DRAFT=1 || FAIL=1
  run_bench "t0-r$r" "$SKIPPY" 0 "-np 1 -fa on $KV" || FAIL=1
  run_bench "stock-r$r" "$STOCK" 0 "-np 1 -fa on $KV" || FAIL=1
done

# one depth-3 point for the fixed-tree depth curve
run_bench "host-d3" "$SKIPPY" 3 "-np 1 -fa on $KV" \
  DSPARK_CTX=1 DSPARK_DRAFT=1 || FAIL=1

# ---- collect ------------------------------------------------------------------
log "collecting results"
python3 - "$OUT" "$HAVE_ATOMIC" <<'PY' || FAIL=1
import json, os, sys
out, have_atomic = sys.argv[1], sys.argv[2]
rows = []
for name in sorted(os.listdir(out)):
    if not name.startswith("result-") or not name.endswith(".json"):
        continue
    tag = name[len("result-"):-len(".json")]
    text = open(os.path.join(out, name), errors="replace").read()
    line = [l for l in text.splitlines() if l.startswith("INKLING2_RESULT ")]
    if not line:
        rows.append({"tag": tag, "error": text.strip().splitlines()[-1][:200] if text.strip() else "no result"})
        continue
    d = json.loads(line[0][len("INKLING2_RESULT "):])
    d.pop("tokens", None)
    d.pop("evidence", None)
    rows.append(d)
print(json.dumps(rows, indent=1))
with open(os.path.join(out, "parity-summary.json"), "w") as f:
    json.dump({"have_atomic": have_atomic == "1", "rows": rows}, f, indent=1)
PY

# acceptance and path evidence from the server logs
for f in "$OUT"/server-*.log; do
  tag="$(basename "$f" .log)"
  ctx="$(grep -c DSPARK_CTX "$f" 2>/dev/null || true)"
  drf="$(grep -c DSPARK_DRAFT "$f" 2>/dev/null || true)"
  path="$(grep -m1 -o "features via [a-z ]*" "$f" 2>/dev/null || true)"
  echo "$tag ctx=$ctx draft_lines=$drf $path"
done | tee "$OUT/path-evidence.txt"

[[ $FAIL == 0 ]] || log "completed with failures"
log "done"