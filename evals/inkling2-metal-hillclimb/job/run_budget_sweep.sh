#!/usr/bin/env bash
# In-job driver: the Atomic engine budget sweep on the IQ2_M archive fixture.
#
# The published budget curve (8/10/12/14/16/18/20 GiB, each plus 100 MiB for KV)
# is a property of the Atomic engine alone. --engine-budget-mib caps the
# engine-managed UMA region and streams the rest of the packed experts from the
# GGUF. Neither stock llama.cpp nor the Skippy tree contains that machinery: a
# grep of the prepared tree finds no budget, expert-cache or streaming code, and
# --engine-budget-mib exists only in the Atomic pin. They therefore cannot be
# capped and are run once each as fully-resident anchors instead.
#
# A Skippy depth-7 anchor follows every budget point so node drift across the
# sweep is visible rather than folded into the curve.
#
# 14 GiB * 1024 + 100 = 14436 MiB, which reproduces the published cap exactly.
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
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-sweep}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
PORT="${INKLING2_PORT:-19500}"
BUDGETS_GIB="${INKLING2_BUDGETS:-8 10 12 14 16 18 20}"

MODEL_REPO="AtomicChat/Inkling-2-Mini-GGUF"
MODEL_REV="309509848b3151419aa26d069eb03db57fd29a00"
MODEL_FILE="Inkling-2-Mini-AD-IQ2_M.gguf"
DRAFT_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"
MODEL_SHA="7321d77bd62fb1b4ee620ec12e677a4b4b99668d083c1e6e350fd1c3376e29bf"
DRAFT_SHA="f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992"

ATOMIC_SHA="cf192cbf165d715eea845eb572a2510b07bba85d"
# sha256 of the committed 'git archive cf192cb' tarball; guards every copy
ATOMIC_PIN_SHA="1c93d285d4b4bdd6a287488dd41bd83c6921d694cb3112855c3b557205fc644c"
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

# ---- atomic build ----------------------------------------------------------
ATOMIC="$OUT/atomic-engine/build-metal/bin/llama-server"
if [[ ! -x "$ATOMIC" ]]; then
  # The 10.8 MB reference tree is committed on the campaign branch, so the repo
  # copy is the canonical one: it is pinned to the exact rev the job cloned and
  # cannot drift. $WORK only carries a tarball for a local run that bundles it.
  ATOMIC_PIN_TGZ="${ATOMIC_PIN_TGZ:-}"
  ATOMIC_PIN_REPO="$PWD/evals/inkling2-metal-hillclimb/job/atomic-pin.tgz"
  if [[ -z "$ATOMIC_PIN_TGZ" && -f "$ATOMIC_PIN_REPO" ]]; then
    ATOMIC_PIN_TGZ="$ATOMIC_PIN_REPO"
  elif [[ -z "$ATOMIC_PIN_TGZ" && -f "$WORK/atomic-pin.tgz" ]]; then
    ATOMIC_PIN_TGZ="$WORK/atomic-pin.tgz"
  fi
  if [[ -z "$ATOMIC_PIN_TGZ" ]]; then
    log "FATAL: no Atomic reference tree; looked in"
    log "  $ATOMIC_PIN_REPO"
    log "  $WORK/atomic-pin.tgz"
    exit 1
  fi
  # verify before extracting: a truncated or stale tarball would otherwise
  # silently build a tree that is not the published reference
  got="$(shasum -a 256 "$ATOMIC_PIN_TGZ" | awk '{print $1}')"
  if [[ "$got" != "$ATOMIC_PIN_SHA" ]]; then
    log "FATAL: sha256 mismatch for the Atomic pin tree:"
    log "  want $ATOMIC_PIN_SHA"
    log "  got  $got ($ATOMIC_PIN_TGZ)"
    exit 1
  fi
  log "extracting the Atomic pin from $ATOMIC_PIN_TGZ"
  rm -rf "$ATOMIC_SRC"
  mkdir -p "$ATOMIC_SRC"
  tar -xzf "$ATOMIC_PIN_TGZ" -C "$ATOMIC_SRC" || { log "FATAL: atomic tree extract failed"; exit 1; }
  if [[ ! -f "$ATOMIC_SRC/src/models/inkling2-dspark.cpp" ]]; then
    log "FATAL: the extracted tree is not the Atomic pin"; exit 1
  fi
  if grep -q 'DSPARK_DRAFT' "$ATOMIC_SRC/common/speculative.cpp"; then
    log "FATAL: the diagnostic patch is applied to the reference tree"; exit 1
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
fi
log "atomic server: $ATOMIC"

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

# ---- sweep -------------------------------------------------------------------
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
ATOMIC_FLAGS="-np 1 -fa on $KV -t 8 -tb 8 --temp 0 --cache-ram 0 --ctx-checkpoints 0 --no-warmup --metrics"
FAIL=0
log "node load before the sweep: $(uptime)"

# stock anchors bracket the sweep: they have no budget knob, so the only thing
# they measure is whether the node drifted while the Atomic curve was taken
run_bench "stock-start" "$STOCK" 0 "-np 1 -fa on $KV" || FAIL=1
run_bench "skippy-start" "$SKIPPY" 7 "-np 1 -fa on $KV" DSPARK_CTX=1 DSPARK_DRAFT=1 || FAIL=1

for gib in $BUDGETS_GIB; do
  mib=$(( gib * 1024 + 100 ))
  log "=== budget ${gib} GiB (--engine-budget-mib $mib) ==="
  for r in 1 2 3; do
    run_bench "atomic-${gib}g-r$r" "$ATOMIC" 7 "$ATOMIC_FLAGS --engine-budget-mib $mib" || FAIL=1
  done
  # the anchor after every point separates a real residency effect from drift
  run_bench "skippy-anchor-${gib}g" "$SKIPPY" 7 "-np 1 -fa on $KV" DSPARK_CTX=1 DSPARK_DRAFT=1 || FAIL=1
done

run_bench "stock-end" "$STOCK" 0 "-np 1 -fa on $KV" || FAIL=1
run_bench "skippy-end" "$SKIPPY" 7 "-np 1 -fa on $KV" DSPARK_CTX=1 DSPARK_DRAFT=1 || FAIL=1

# ---- collect ------------------------------------------------------------------
log "collecting results"
python3 - "$OUT" "$BUDGETS_GIB" <<'PY' || FAIL=1
import json, os, statistics, sys
out, budgets = sys.argv[1], sys.argv[2].split()
rows = []
for name in sorted(os.listdir(out)):
    if not name.startswith("result-") or not name.endswith(".json"):
        continue
    tag = name[len("result-"):-len(".json")]
    text = open(os.path.join(out, name), errors="replace").read()
    line = [l for l in text.splitlines() if l.startswith("INKLING2_RESULT ")]
    if not line:
        rows.append({"tag": tag, "error": (text.strip().splitlines() or ["no result"])[-1][:200]})
        continue
    d = json.loads(line[0][len("INKLING2_RESULT "):])
    d.pop("tokens", None)
    d.pop("evidence", None)
    rows.append(d)

def group(prefix):
    return [r for r in rows if r["tag"].startswith(prefix)]

curve = []
for gib in budgets:
    pts = group(f"atomic-{gib}g-r")
    tps = [p["median_tps"] for p in pts if p.get("median_tps")]
    anchor = group(f"skippy-anchor-{gib}g")
    entry = {
        "budget_gib": int(gib),
        "budget_mib": int(gib) * 1024 + 100,
        "atomic_tps": tps,
        "atomic_median_tps": statistics.median(tps) if tps else None,
        "atomic_ttft_s": [p.get("median_ttft") for p in pts if p.get("median_ttft")],
        "atomic_ids": sorted({i for p in pts for i in (p.get("ids_sha") or [])}),
        "atomic_draft": (pts[0].get("draft_n"), pts[0].get("draft_n_accepted")) if pts else None,
        "skippy_anchor_tps": [a["median_tps"] for a in anchor if a.get("median_tps")],
    }
    hw = [p.get("budget_high_water_bytes") for p in pts if p.get("budget_high_water_bytes")]
    # The expert counters are only emitted when the engine's dspark budget
    # profile engages, so "absent" and "zero" are different facts. Record which
    # one we got; a residency claim built on a missing counter is worthless.
    lr = [p.get("expert_logical_read_bytes") for p in pts if p.get("expert_logical_read_bytes") is not None]
    ms = [p.get("expert_cache_misses") for p in pts if p.get("expert_cache_misses") is not None]
    entry["experts_counters_exposed"] = bool(lr or ms)
    entry["budget_high_water_bytes"] = max(hw) if hw else None
    entry["budget_high_water_gib"] = round(max(hw) / 2**30, 3) if hw else None
    entry["expert_logical_read_bytes"] = sum(lr) if lr else None
    entry["expert_cache_misses"] = sum(ms) if ms else None
    if hw and not (lr or ms):
        entry["warning"] = ("budget counters present but expert-streaming counters absent: "
                            "the dspark budget profile did not engage, so residency is unmeasured")
    curve.append(entry)

anchors = {
    "stock_start": group("stock-start"),
    "skippy_start": group("skippy-start"),
    "stock_end": group("stock-end"),
    "skippy_end": group("skippy-end"),
}
summary = {
    "note": "budget cap is Atomic-only; stock and Skippy have no engine-managed budget and are fully-resident anchors",
    "atomic_sha": "cf192cbf165d715eea845eb572a2510b07bba85d",
    "curve": curve,
    "anchors": anchors,
    "errors": [r for r in rows if r.get("error")],
}
print(json.dumps(summary, indent=1))
with open(os.path.join(out, "budget-sweep.json"), "w") as f:
    json.dump(summary, f, indent=1)
PY

# residency evidence: logical reads are what the engine asked for, not physical SSD traffic
for f in "$OUT"/server-atomic-*.log; do
  tag="$(basename "$f" .log)"
  budget="$(grep -m1 -o 'engine budget[^,]*' "$f" 2>/dev/null || true)"
  echo "$tag $budget"
done > "$OUT/budget-evidence.txt" 2>/dev/null || true

[[ $FAIL == 0 ]] || log "completed with failures"
log "done"