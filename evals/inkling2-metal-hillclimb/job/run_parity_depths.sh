#!/usr/bin/env bash
# In-job driver: is the DSpark verify path lossless at every depth?
#
# Speculative decoding is supposed to be output-identical to target-only greedy
# decoding: the target verifies the draft and its own argmax wins whenever the
# draft is wrong. On the archive fixture that holds exactly - depths 0/3/7 all
# emit 280359ac9279c7e0. But the archive fixture accepts ~100% of draft tokens at
# every depth, so it never exercises a rejection and the parity check passes
# vacuously.
#
# On the extraction-plan prose the picture is different. Depth 3 and depth 7 both
# diverge from target-only at index 36 and then produce byte-identical
# continuations, while each depth is stable across every rep. Two very different
# draft depths landing on the same wrong token points at the shared verify path
# rather than anything depth-specific.
#
# This driver fills in depths 1, 2, 4, 5 and 6 to settle where the fault lives.
# If every nonzero depth diverges from depth 0, the fallback token chosen after a
# rejected draft is not the target's argmax, and the bug is in code shared by all
# depths. If only some depths diverge, the fault tracks draft length instead.
#
# The archive prompt runs alongside as a control: it must stay clean at every
# depth, otherwise this node is not reproducing the earlier fixture result.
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
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-parity}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
PORT="${INKLING2_PORT:-19520}"
DEPTHS="${INKLING2_DEPTHS:-0 1 2 3 4 5 6 7}"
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

for d in $DEPTHS; do
  for r in $(eval "echo {1..$REPS}"); do
    run_bench "prose-d$d-r$r" "$d" "$BASE" \
      BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none || FAIL=1
  done
done
# control: the archive fixture must stay clean at every depth
for d in $DEPTHS; do
  run_bench "archive-d$d" "$d" "$BASE" \
    BENCH_PROMPT="$WORK/archive.txt" \
    BENCH_PROMPT_SHA256=a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0 || FAIL=1
done

# ---- raw dump ------------------------------------------------------------------
# Print the evidence into the job log before collecting. The last attempt at this
# campaign ran every bench and then lost the run to a TypeError in the summary,
# and with retain=never the artifacts went too. The dump makes that impossible:
# the token lists are what this experiment is actually about.
log "dumping raw results into the job log"
for f in "$OUT"/result-*.json; do
  [[ -f "$f" ]] || continue
  printf 'RAWRESULT %s ' "$(basename "$f" .json)"
  grep -h '^INKLING2_RESULT ' "$f" | tail -1 || echo '(no result line)'
done

# ---- collect ------------------------------------------------------------------
log "collecting results"
python3 - "$OUT" "$DEPTHS" "$REPS" <<'PY' || FAIL=1
import json, os, re, sys

out, depths, reps = sys.argv[1], sys.argv[2].split(), int(sys.argv[3])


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
    d.pop("evidence", None)
    return d


def idset(vals):
    got = set()
    for v in vals:
        if isinstance(v, str):
            got.add(v)
        elif v:
            got.update(v)
    return sorted(got)


def tokens_for(prompt, d):
    """The token list of every rep at this depth; they must agree."""
    got = []
    for r in range(1, reps + 1):
        b = bench(f"{prompt}-d{d}-r{r}")
        if b and b.get("tokens"):
            got.append(b["tokens"])
    return got


def divergence(ref, other):
    """First index where two greedy runs part, and how far apart they end up."""
    if not ref or not other:
        return None
    n = min(len(ref), len(other))
    first = next((i for i in range(n) if ref[i] != other[i]), None)
    return {
        "first_divergence": first,
        "differing": sum(1 for i in range(n) if ref[i] != other[i]),
        "compared": n,
        "ref_token_at_split": ref[first] if first is not None else None,
        "other_token_at_split": other[first] if first is not None else None,
        "identical_after_split": (first is None) or (ref[first:] == other[first:]),
    }


prompt = "prose"
ref_tok = tokens_for(prompt, 0)
ref = ref_tok[0] if ref_tok else None
if not ref:
    print(json.dumps({"error": "no depth-0 prose baseline; cannot compare"}))
    sys.exit(1)

curve = []
for d in depths:
    toks = tokens_for(prompt, int(d))
    first = toks[0] if toks else None
    row = {
        "depth": int(d),
        "stable_across_reps": (len(toks) > 1 and all(t == toks[0] for t in toks)) if toks else None,
        "vs_target_only": divergence(ref, first),
    }
    b = bench(f"{prompt}-d{int(d)}-r1")
    if b:
        row["median_tps"] = b.get("median_tps")
        row["draft_n"] = b.get("draft_n")
        row["draft_n_accepted"] = b.get("draft_n_accepted")
    curve.append(row)

# do any two nonzero depths agree with each other? that is what separates a
# shared verify fault from a draft-length-dependent one
pairwise = []
nonzero = [int(d) for d in depths if int(d) != 0]
for i in range(len(nonzero)):
    for j in range(i + 1, len(nonzero)):
        a = tokens_for(prompt, nonzero[i])
        b2 = tokens_for(prompt, nonzero[j])
        if a and b2:
            d = divergence(a[0], b2[0])
            pairwise.append({"depths": [nonzero[i], nonzero[j]],
                             "identical": (d or {}).get("identical_after_split")})

archive = []
for d in depths:
    toks = []
    b = bench(f"archive-d{int(d)}")
    if b and b.get("tokens"):
        toks = [b["tokens"]]
    a0 = bench("archive-d0")
    archive.append({
        "depth": int(d),
        "vs_archive_target_only": divergence((a0 or {}).get("tokens"), toks[0] if toks else None),
    })

summary = {
    "question": "is the DSpark verify path lossless at every depth?",
    "baseline": "prose depth 0, target only, no draft model",
    "hypothesis": ("if every nonzero depth diverges from depth 0, the token chosen after a "
                   "rejected draft is not the target's argmax and the fault is in code shared "
                   "by all depths; if only some diverge, it tracks draft length"),
    "prose": curve,
    "nonzero_depth_agreement": pairwise,
    "archive_control": archive,
}
print(json.dumps(summary, indent=1))
with open(os.path.join(out, "parity-depths.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
PY

log "done (fail=$FAIL)"
exit $FAIL