#!/usr/bin/env bash
# In-job driver: which state path introduces the prose-prompt divergence?
#
# Every nonzero draft depth diverges from target-only greedy decoding at index
# 36 with the same wrong token, which puts the fault in code shared by all
# depths. store_context_features() in common/speculative.cpp is the depth-
# independent switch on that path:
#
#   const float * projected = device_anchor ? nullptr : llama_get_embeddings_nextn(ctx_dft);
#
# device_anchor is false by default, because the gate requires the
# INKLING2_DEVICE_ANCHOR env to be set and non-"0". So the default path reads
# llama_get_embeddings_nextn - the host buffer that the unresolved params-identity
# bug may hand to build_inp_embd_state 9216 wide where 2304 is required - and
# writes whatever it reads into the target's context state.
#
# This driver A/Bs that single switch on the prose prompt:
#
#   default   INKLING2_DEVICE_ANCHOR unset  -> host embeddings_nextn (suspect)
#   anchor    INKLING2_DEVICE_ANCHOR=1      -> llama_set_ctx_state_self (workaround)
#
# LLAMA_DFLASH_DEV=0 runs as a third arm to isolate the feature-injection knob,
# which is a different switch on a different buffer. If the anchor arm matches
# depth 0 while the default arm still splits at 36, the fault is the host
# embeddings_nextn read. If all arms still split, the corruption is elsewhere.
#
# The server log lines "the draft reads its state rows from the device buffer"
# and "DFlash target features via device buffer|host copies" prove which path
# fired, so the evidence field is kept in the summary rather than discarded.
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
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-devab}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
PORT="${INKLING2_PORT:-19530}"
REPS="${INKLING2_REPS:-2}"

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

# ---- runs --------------------------------------------------------------------
KV="-ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0"
BASE="-np 1 -fa on $KV"

run_bench() { # tag depth extra env...
  local tag="$1" depth="$2" extra="$3"; shift 3
  log "bench $tag (depth $depth)"
  env "$@" \
  BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
  BENCH_PORT="$PORT" BENCH_TAG="$tag" \
  BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS="$REPS" BENCH_DEPTH="$depth" \
  BENCH_LOG="$OUT/server-$tag.log" BENCH_EXTRA="$extra" \
    python3 "$WORK/bench_dspark.py" > "$OUT/result-$tag.json" 2>&1 || {
      log "$tag FAILED"; tail -n 5 "$OUT/result-$tag.json"; return 1; }
  return 0
}

FAIL=0
log "node load before the sweep: $(uptime)"
PROMPT2="$PWD/docs/design/SKIPPY_REPOSITORY_EXTRACTION_PLAN.md"
[[ -f "$PROMPT2" ]] || { log "FATAL: no prose prompt at $PROMPT2"; exit 1; }

# the reference: target only, no draft model at all
for r in $(eval "echo {1..$REPS}"); do
  run_bench "prose-d0-r$r" 0 "$BASE" \
    BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none || FAIL=1
done

# arm 1: the shipping default. INKLING2_DEVICE_ANCHOR unset, so
# store_context_features reads llama_get_embeddings_nextn. This arm is expected
# to diverge at index 36 - it is the control, not the candidate.
for r in $(eval "echo {1..$REPS}"); do
  run_bench "prose-d7-default-r$r" 7 "$BASE" \
    BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none || FAIL=1
done

# arm 2: the candidate. device_anchor on, so the draft's state comes from
# llama_set_ctx_state_self instead of the host embeddings_nextn buffer.
for r in $(eval "echo {1..$REPS}"); do
  run_bench "prose-d7-anchor-r$r" 7 "$BASE" \
    BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none \
    INKLING2_DEVICE_ANCHOR=1 || FAIL=1
done

# arm 3: isolate the feature-injection knob. LLAMA_DFLASH_DEV=0 forces host
# feature copies while the anchor stays off. If this changes nothing the
# divergence does not live in feature injection.
for r in $(eval "echo {1..$REPS}"); do
  run_bench "prose-d7-hostfeat-r$r" 7 "$BASE" \
    BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none \
    LLAMA_DFLASH_DEV=0 || FAIL=1
done

# arm 4: the anchor at depth 3 as well, to see whether the depth-dependent
# recovery after the split also disappears
for r in $(eval "echo {1..$REPS}"); do
  run_bench "prose-d3-anchor-r$r" 3 "$BASE" \
    BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none \
    INKLING2_DEVICE_ANCHOR=1 || FAIL=1
done

# archive control: must stay identical to itself under every arm
run_bench "archive-d0" 0 "$BASE" \
  BENCH_PROMPT="$WORK/archive.txt" \
  BENCH_PROMPT_SHA256=a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0 || FAIL=1
run_bench "archive-d7-default" 7 "$BASE" \
  BENCH_PROMPT="$WORK/archive.txt" \
  BENCH_PROMPT_SHA256=a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0 || FAIL=1
run_bench "archive-d7-anchor" 7 "$BASE" \
  BENCH_PROMPT="$WORK/archive.txt" \
  BENCH_PROMPT_SHA256=a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0 \
  INKLING2_DEVICE_ANCHOR=1 || FAIL=1

# ---- raw dump -------------------------------------------------------------------
log "dumping raw results into the job log"
for f in "$OUT"/result-*.json; do
  [[ -f "$f" ]] || continue
  if grep -q '^INKLING2_RESULT ' "$f"; then
    printf 'RAWRESULT %s ' "$(basename "$f" .json)"
    grep -h '^INKLING2_RESULT ' "$f" | tail -1
  else
    # a failed run's result file holds the bench traceback preceded by the
    # 40-line server log dump that dump_log() prints on failure. Print the
    # server log section explicitly: tail -45 in the previous attempt captured
    # only the traceback and threw away the dump, which is the part that holds
    # the crash reason.
    printf 'FAILRESULT %s\n' "$(basename "$f" .json)"
    sed -n '/server log tail/,/end server log/p' "$f" | head -50
    printf 'FAILTRACE %s\n' "$(basename "$f" .json)"
    tail -n 5 "$f"
  fi
done
log "dumping path-evidence lines from the server logs"
for f in "$OUT"/server-*.log; do
  [[ -f "$f" ]] || continue
  printf 'PATHEVIDENCE %s ' "$(basename "$f" .log)"
  grep -h 'reads its state rows\|target features via\|state rows from the device' "$f" | tr '\n' ';' || echo '(none)'
  echo
done

# ---- collect ------------------------------------------------------------------
log "collecting results"
python3 - "$OUT" "$REPS" <<'PY' || FAIL=1
import json, os, sys

out, reps = sys.argv[1], int(sys.argv[2])


def bench(tag):
    path = os.path.join(out, f"result-{tag}.json")
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return None
    line = [l for l in text.splitlines() if l.startswith("INKLING2_RESULT ")]
    if not line:
        return {"tag": tag, "error": (text.strip().splitlines() or ["no result"])[-1][:200]}
    d = json.loads(line[0][len("INKLING2_RESULT "):])
    d.pop("evidence", None)  # evidence is re-derived from the server log below
    return d


def tokens_of(tag):
    b = bench(tag)
    return (b or {}).get("tokens") or []


def first_split(ref, other):
    if not ref or not other:
        return None
    n = min(len(ref), len(other))
    i = next((k for k in range(n) if ref[k] != other[k]), None)
    return {"first_divergence": i,
            "differing": sum(1 for k in range(n) if ref[k] != other[k]),
            "compared": n,
            "ref_token_at_split": ref[i] if i is not None else None,
            "engine_token_at_split": other[i] if i is not None else None}


def evidence(tag):
    """Prove which state path actually fired; a fallback is silent otherwise."""
    path = os.path.join(out, f"server-{tag}.log")
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return {"state": "no log"}
    got = [l for l in lines if "reads its state rows" in l or "target features via" in l]
    state = "unknown"
    for l in got:
        if "reads its state rows from the device buffer" in l:
            state = "device_anchor"
        elif "target features via host copies" in l:
            state = state if state == "device_anchor" else "host_features"
        elif "target features via device buffer" in l:
            state = state if state == "device_anchor" else "device_features"
    return {"state": state, "lines": got[-3:]}


ref = tokens_of("prose-d0-r1")
if not ref:
    print(json.dumps({"error": "no prose depth-0 baseline"})); sys.exit(1)

arms = [
    ("prose-d7-default", 7, "default: INKLING2_DEVICE_ANCHOR unset, host embeddings_nextn"),
    ("prose-d7-anchor", 7, "anchor: llama_set_ctx_state_self (the workaround)"),
    ("prose-d7-hostfeat", 7, "hostfeat: LLAMA_DFLASH_DEV=0, feature injection via host copies"),
    ("prose-d3-anchor", 3, "anchor at depth 3"),
]
rows = []
for tag, depth, note in arms:
    toks = [tokens_of(f"{tag}-r{r}") for r in range(1, reps + 1)]
    toks = [t for t in toks if t]
    first = toks[0] if toks else None
    b = bench(f"{tag}-r1")
    rows.append({
        "arm": tag, "depth": depth, "note": note,
        "stable_across_reps": (len(toks) > 1 and all(t == toks[0] for t in toks)) if toks else None,
        "path_evidence": evidence(f"{tag}-r1"),
        "vs_target_only": first_split(ref, first),
        "median_tps": (b or {}).get("median_tps"),
        "draft_n": (b or {}).get("draft_n"),
        "draft_n_accepted": (b or {}).get("draft_n_accepted"),
    })

archive_rows = []
a0 = tokens_of("archive-d0")
for tag in ("archive-d7-default", "archive-d7-anchor"):
    archive_rows.append({"arm": tag,
                         "path_evidence": evidence(tag),
                         "vs_archive_target_only": first_split(a0, tokens_of(tag))})

summary = {
    "question": "which state path introduces the prose-prompt divergence?",
    "decision_rule": ("the anchor arm matching depth 0 while the default arm still splits at 36 "
                      "localates the fault to the host embeddings_nextn read; if all arms still "
                      "split, the corruption is elsewhere"),
    "arms": rows,
    "archive_control": archive_rows,
}
print(json.dumps(summary, indent=1))
with open(os.path.join(out, "devab.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
PY

log "done (fail=$FAIL)"
exit $FAIL