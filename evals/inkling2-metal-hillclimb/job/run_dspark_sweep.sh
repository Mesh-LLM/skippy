#!/usr/bin/env bash
# In-job driver for the IQ2_M + DSpark campaign.
#
# The llama.cpp side of this campaign is not committed yet, so the job carries it
# as a patch: prepare the pinned tree, apply the patch, build llama-server in
# Release, then sweep the draft depth on the Atomic archive fixture.
#
# Stages: build, download, depth 0, depth 3, depth 7. A failing stage records its
# status and the script keeps going, so one bad depth cannot hide the others.
# Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

# the command already cd's into the checkout, so only move when we are outside it
if [[ ! -f scripts/prepare-llama.sh && -n "${JIANYANG_REPO_DIR:-}" ]]; then
  cd "$JIANYANG_REPO_DIR" || exit 90
fi
[[ -f scripts/prepare-llama.sh ]] || { echo "not in the skippy checkout: $PWD"; exit 90; }
WORK="${JIANYANG_WORK_DIR:-$PWD/work}"
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-dspark}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
REPS="${INKLING2_REPS:-5}"
DEPTHS="${INKLING2_DEPTHS:-0 3 7}"
PORT="${INKLING2_PORT:-19400}"

MODEL_REPO="AtomicChat/Inkling-2-Mini-GGUF"
MODEL_REV="309509848b3151419aa26d069eb03db57fd29a00"
MODEL_FILE="Inkling-2-Mini-AD-IQ2_M.gguf"
DRAFT_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"
MODEL_SHA="7321d77bd62fb1b4ee620ec12e677a4b4b99668d083c1e6e350fd1c3376e29bf"
DRAFT_SHA="f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# ---- build ----------------------------------------------------------------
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

  # a retained artifacts dir can hold a build tree whose source glob predates the
  # patch, which links without the drafter and fails on its symbols
  rm -rf "$OUT/llama-build"
  cmake -S .deps/llama.cpp -B "$OUT/llama-build" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_UI_GZIP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_METAL=ON \
    -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
    > "$OUT/cmake.log" 2>&1 || { log "FATAL: cmake configure failed"; tail -n 30 "$OUT/cmake.log"; exit 1; }
  grep -q 'inkling2-dspark' "$OUT/llama-build/src/CMakeFiles/llama.dir/build.make" || {
    log "FATAL: the drafter source is not in the build"; exit 1; }
  cmake --build "$OUT/llama-build" --target llama-server -j 8 \
    > "$OUT/build.log" 2>&1 || { log "FATAL: build failed"; tail -n 30 "$OUT/build.log"; exit 1; }
  mkdir -p "$OUT/bin"
  cp "$OUT/llama-build/bin/llama-server" "$OUT/bin/" || exit 1
  # the loader resolves the dylibs next to the binary
  cp "$OUT/llama-build/bin/"*.dylib "$OUT/bin/" 2>/dev/null || true
fi
SERVER="$OUT/bin/llama-server"
log "server: $SERVER"

# ---- models ---------------------------------------------------------------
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

# ---- sweep ----------------------------------------------------------------
FAIL=0
for d in $DEPTHS; do
  log "depth $d: $REPS reps, ctx $CTX"
  BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
  BENCH_PROMPT="$WORK/archive.txt" BENCH_PORT="$PORT" BENCH_TAG="iq2m-d$d" \
  BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="$REPS" BENCH_DEPTH="$d" \
  BENCH_LOG="$OUT/server-d$d.log" \
  BENCH_EXTRA="-fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0" \
    python3 "$WORK/bench_dspark.py" || { log "depth $d FAILED"; FAIL=1; }
done

# ---- optional device-anchor sweep: same block, draft reads its own h_nextn rows ----
# Runs after the host-anchor depth sweep so the two anchors share one node, build
# and model load. INKLING2_DEVICE_ANCHOR=1 selects the on-device anchor feature.
if [[ "${INKLING2_DEV_SWEEP:-0}" == "1" ]]; then
  export INKLING2_DEVICE_ANCHOR=1
  for d in $DEPTHS; do
    log "device-anchor depth $d: $REPS reps, ctx $CTX"
    BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
    BENCH_PROMPT="$WORK/archive.txt" BENCH_PORT="$PORT" BENCH_TAG="iq2m-dev-d$d" \
    BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="$REPS" BENCH_DEPTH="$d" \
    BENCH_LOG="$OUT/server-dev-d$d.log" \
    BENCH_EXTRA="-fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0" \
      python3 "$WORK/bench_dspark.py" || { log "device-anchor depth $d FAILED"; FAIL=1; }
  done
  unset INKLING2_DEVICE_ANCHOR
fi

# ---- optional same-binary A/B: the mul_mat_id matrix threshold on the block ----
if [[ "${INKLING2_AB:-0}" == "1" ]]; then
  for phase in ctl1 cand1 ctl2 cand2; do
    case "$phase" in
      ctl*)  export GGML_METAL_MM_ID_MIN_TOKENS=32 ;;
      cand*) export GGML_METAL_MM_ID_MIN_TOKENS="${INKLING2_AB_MIN:-2}" ;;
    esac
    log "ab $phase depth 7 (min_tokens=$GGML_METAL_MM_ID_MIN_TOKENS)"
    BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
    BENCH_PROMPT="$WORK/archive.txt" BENCH_PORT="$PORT" BENCH_TAG="mm-$phase" \
    BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="${INKLING2_AB_REPS:-1}" BENCH_DEPTH=7 \
    BENCH_LOG="$OUT/server-mm-$phase.log" \
    BENCH_EXTRA="-fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0" \
      python3 "$WORK/bench_dspark.py" || { log "ab $phase FAILED"; FAIL=1; }
  done
  unset GGML_METAL_MM_ID_MIN_TOKENS
fi

# ---- optional block-GEMV A/B: the routed op is 42.7% of device time at depth 7 ----
if [[ "${INKLING2_BLOCK_AB:-0}" == "1" ]]; then
  for phase in ctl1 cand1 ctl2 cand2; do
    case "$phase" in
      ctl*)  unset GGML_METAL_INKLING_BLOCK ;;
      cand*) export GGML_METAL_INKLING_BLOCK=1 ;;
    esac
    log "block $phase depth 7 (GGML_METAL_INKLING_BLOCK=${GGML_METAL_INKLING_BLOCK:-unset})"
    BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
    BENCH_PROMPT="$WORK/archive.txt" BENCH_PORT="$PORT" BENCH_TAG="blk-$phase" \
    BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="${INKLING2_AB_REPS:-4}" BENCH_DEPTH=7 \
    BENCH_LOG="$OUT/server-blk-$phase.log" \
    BENCH_EXTRA="-fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0" \
      python3 "$WORK/bench_dspark.py" || { log "block $phase FAILED"; FAIL=1; }
  done
  unset GGML_METAL_INKLING_BLOCK
fi

# ---- optional SoA A/B at the block shape: the repack only pays when the
# expert read is bandwidth-bound, which a 1-row decode never is ----
if [[ "${INKLING2_SOA_AB:-0}" == "1" ]]; then
  for phase in ctl1 cand1 ctl2 cand2; do
    case "$phase" in
      ctl*)  unset INKLING2_MOE_SOA ;;
      cand*) export INKLING2_MOE_SOA=1 ;;
    esac
    log "soa $phase depth 7 (INKLING2_MOE_SOA=${INKLING2_MOE_SOA:-unset})"
    BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
    BENCH_PROMPT="$WORK/archive.txt" BENCH_PORT="$PORT" BENCH_TAG="soa-$phase" \
    BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="${INKLING2_AB_REPS:-3}" BENCH_DEPTH=7 \
    BENCH_LOG="$OUT/server-soa-$phase.log" \
    BENCH_EXTRA="-fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 -lm none" \
      python3 "$WORK/bench_dspark.py" || { log "soa $phase FAILED"; FAIL=1; }
  done
  unset INKLING2_MOE_SOA
fi

# ---- second prompt: less predictable prose, same shape of request ----
PROMPT2="$PWD/docs/design/SKIPPY_REPOSITORY_EXTRACTION_PLAN.md"
if [[ -f "$PROMPT2" ]]; then
  for d in 0 7; do
    log "doc prompt depth $d"
    BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
    BENCH_PROMPT="$PROMPT2" BENCH_PORT="$PORT" BENCH_TAG="iq2m-doc-d$d" \
    BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="${INKLING2_DOC_REPS:-3}" BENCH_DEPTH="$d" \
    BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none BENCH_LOG="$OUT/server-doc-d$d.log" \
    BENCH_EXTRA="-fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0" \
      python3 "$WORK/bench_dspark.py" || { log "doc depth $d FAILED"; FAIL=1; }
  done
fi

log "done (fail=$FAIL)"
exit $FAIL
