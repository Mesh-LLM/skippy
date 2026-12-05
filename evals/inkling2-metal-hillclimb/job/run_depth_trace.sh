#!/usr/bin/env bash
# In-job driver: the DSpark depth curve with the draft/verify time split.
#
# The published table reports one number per depth. That hides where the time
# actually goes, so this driver additionally captures the engine's own split:
# common_speculative_print_stats() prints
#
#   #calls(b,g,a) = <begin> <draft> <accept>, ... #mean acc len = M,
#   dur(b,g,a) = <begin_ms>, <draft_ms>, <accept_ms> ms
#
# which is emitted through SPC_TRC. LOG_TRC gates on LOG_LEVEL_TRACE, and this
# tree defines LOG_LEVEL_TRACE as 4, so -lv 4 is the lowest verbosity that
# shows it; -lv 5 would add per-op debug noise for no extra signal.
#
# Two passes per depth, deliberately:
#   clean pass  - no -lv, gives tok/s and the greedy ids
#   trace pass  - -lv 4, gives the split and the acceptance counters
# Trace logging sits in the decode path, so folding the split into the timed
# run would make the two numbers answer different questions. They are reported
# separately and never averaged together.
#
# Committed tokens per target call is the engine's own #mean acc len, i.e.
# 1 + n_acc_tokens / n_call_accept: one token the target always commits plus
# the draft tokens it accepted.
#
# The archive fixture is highly predictable and accepts ~100% at every depth,
# which makes the depth curve flat and uninformative about acceptance. The
# second prompt is the extraction-plan prose: same shape of request, far less
# predictable, so acceptance actually moves with depth.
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
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-depth}"
mkdir -p "$OUT"
CTX="${INKLING2_CTX:-4096}"
NPRED="${INKLING2_NPRED:-64}"
PORT="${INKLING2_PORT:-19510}"
DEPTHS="${INKLING2_DEPTHS:-0 3 7}"
CLEAN_REPS="${INKLING2_CLEAN_REPS:-3}"
TRACE_REPS="${INKLING2_TRACE_REPS:-1}"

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

# ---- prompts -----------------------------------------------------------------
KV="-ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0"
BASE="-np 1 -fa on $KV"

run_bench() { # tag server depth extra log env...
  local tag="$1" depth="$2" extra="$3" slog="$4"; shift 4
  log "bench $tag (depth $depth)"
  env "$@" \
  BENCH_SERVER="$SERVER" BENCH_MODEL="$MODEL" BENCH_DRAFT="$DRAFT" \
  BENCH_PORT="$PORT" BENCH_TAG="$tag" \
  BENCH_CTX="$CTX" BENCH_NPRED="$NPRED" BENCH_REPS=1 BENCH_DEPTH="$depth" \
  BENCH_LOG="$slog" BENCH_EXTRA="$extra" \
    python3 "$WORK/bench_dspark.py" > "$OUT/result-$tag.json" 2>&1 || {
      log "$tag FAILED"; tail -n 5 "$OUT/result-$tag.json"; return 1; }
  return 0
}

FAIL=0
log "node load before the curve: $(uptime)"

# archive fixture: sha-checked 4000-token prompt, the parity reference
for d in $DEPTHS; do
  for r in $(eval "echo {1..$CLEAN_REPS}"); do
    run_bench "archive-d$d-r$r" "$d" "$BASE" "$OUT/server-archive-d$d-r$r.log" \
      BENCH_PROMPT="$WORK/archive.txt" BENCH_PROMPT_SHA256=a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0 \
      || FAIL=1
  done
  run_bench "archive-d$d-trace" "$d" "$BASE -lv 4" "$OUT/server-archive-d$d-trace.log" \
    BENCH_PROMPT="$WORK/archive.txt" BENCH_PROMPT_SHA256=a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0 \
    || FAIL=1
done

# less predictable prompt: same request shape, acceptance actually moves
PROMPT2="$PWD/docs/design/SKIPPY_REPOSITORY_EXTRACTION_PLAN.md"
if [[ -f "$PROMPT2" ]]; then
  for d in $DEPTHS; do
    for r in $(eval "echo {1..$CLEAN_REPS}"); do
      run_bench "prose-d$d-r$r" "$d" "$BASE" "$OUT/server-prose-d$d-r$r.log" \
        BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none \
        || FAIL=1
    done
    run_bench "prose-d$d-trace" "$d" "$BASE -lv 4" "$OUT/server-prose-d$d-trace.log" \
      BENCH_PROMPT="$PROMPT2" BENCH_LIMIT=2000 BENCH_PROMPT_SHA256=none \
      || FAIL=1
  done
else
  log "WARNING: no prose prompt at $PROMPT2; the predictable-prompt curve is all we have"
  FAIL=1
fi

# ---- raw dump -------------------------------------------------------------------
# Print the raw evidence into the job log BEFORE collecting. A collector bug must
# never be able to destroy a measurement run that already succeeded: the previous
# attempt ran all 24 benches and then lost everything to a TypeError in the
# summary, because the harness keeps ids_sha as a list and the collector put it
# in a set. With the dump first, the numbers survive any later parsing mistake.
log "dumping raw bench results into the job log"
for f in "$OUT"/result-*.json; do
  [[ -f "$f" ]] || continue
  printf 'RAWRESULT %s ' "$(basename "$f" .json)"
  grep -h '^INKLING2_RESULT ' "$f" | tail -1 || echo '(no result line)'
done
log "dumping trace stats lines into the job log"
for f in "$OUT"/server-*-trace.log; do
  [[ -f "$f" ]] || continue
  printf 'TRACESTATS %s ' "$(basename "$f" .log)"
  grep -h '#calls(b,g,a)' "$f" | tail -1 || echo '(no stats line)'
done

# ---- collect ------------------------------------------------------------------
log "collecting results"
python3 - "$OUT" "$DEPTHS" <<'PY' || FAIL=1
import json, os, re, statistics, sys

out, depths = sys.argv[1], sys.argv[2].split()

STATS = re.compile(
    r"#calls\(b,g,a\)\s*=\s*(\d+)\s+(\d+)\s+(\d+)"
    r".*?#gen drafts\s*=\s*(\d+)"
    r".*?#acc drafts\s*=\s*(\d+)"
    r".*?#gen tokens\s*=\s*(\d+)"
    r".*?#acc tokens\s*=\s*(\d+)"
    r"(?:.*?#mean acc len\s*=\s*([\d.]+))?"
    r"(?:.*?dur\(b,g,a\)\s*=\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\s*ms)?"
)


def last_stats(path):
    """The engine prints the stats once per completion; keep the final one."""
    found = None
    try:
        with open(path, errors="replace") as fh:
            for line in fh:
                if "#calls(b,g,a)" in line:
                    found = line
    except OSError:
        return None
    if found is None:
        return None
    m = STATS.search(found)
    if not m:
        return {"unparsed": found.strip()[:400]}
    b, g, a, gd, ad, gt, at, mean, tb, td, ta = m.groups()
    # dur(b,g,a) does NOT mean begin/draft/verify. Reading the three call sites:
    #   t_begin_us  wraps impl->begin()          - once per completion
    #   t_draft_us  wraps impl->draft()          - the drafter's real work
    #   t_accept_us wraps counter bookkeeping    - n_acc_tokens_per_pos[i]++
    # The target's verify forward pass is outside all three, so the third field
    # is not verification time and must never be reported as such. Verification
    # is recovered as the residual below, from this rep's own tok/s.
    row = {
        "calls_begin": int(b), "calls_draft": int(g), "calls_accept": int(a),
        "gen_drafts": int(gd), "acc_drafts": int(ad),
        "gen_tokens": int(gt), "acc_tokens": int(at),
        "mean_acc_len": float(mean) if mean else None,
        "begin_ms": float(tb) if tb else None,
        "draft_ms": float(td) if td else None,
        "accept_bookkeep_ms": float(ta) if ta else None,
    }
    # committed tokens per target call: the target commits one token of its own
    # plus every draft token it accepted
    if row["calls_accept"]:
        n = row["calls_accept"]
        row["committed_per_target_call"] = round(1.0 + row["acc_tokens"] / n, 4)
        row["accepted_per_target_call"] = round(row["acc_tokens"] / n, 4)
        row["proposed_per_target_call"] = round(row["gen_tokens"] / n, 4)
    # The split is filled in by the caller from this rep's own tok/s: whatever
    # decode wall time is not inside impl->draft() is the target verify pass
    # plus sampling, streaming and bookkeeping.
    row["draft_ms_is_the_only_absolute"] = True
    # batch-level acceptance: whole draft batches that survived verification
    if row["gen_drafts"]:
        row["batch_acceptance"] = round(row["acc_drafts"] / row["gen_drafts"], 4)
    # token-level acceptance: what the drafter proposed vs what stuck
    if row["gen_tokens"]:
        row["token_acceptance"] = round(row["acc_tokens"] / row["gen_tokens"], 4)
    return row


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
    d.pop("tokens", None)
    d.pop("evidence", None)
    return d


def idset(vals):
    """ids_sha is a list of distinct per-rep hashes; tolerate a bare string too."""
    got = set()
    for v in vals:
        if isinstance(v, str):
            got.add(v)
        elif v:
            got.update(v)
    return sorted(got)


def group(prefix):
    got = []
    for name in sorted(os.listdir(out)):
        if name.startswith("result-") and name.endswith(".json"):
            tag = name[len("result-"):-len(".json")]
            if tag.startswith(prefix):
                got.append(tag)
    return got


curve = []
for prompt in ("archive", "prose"):
    for d in depths:
        clean = [bench(t) for t in group(f"{prompt}-d{d}-r")]
        clean = [c for c in clean if c and c.get("median_tps")]
        tps = [c["median_tps"] for c in clean]
        ttft = [c.get("median_ttft") for c in clean if c.get("median_ttft")]
        trace = last_stats(os.path.join(out, f"server-{prompt}-d{d}-trace.log"))
        # The split has to come from the trace rep itself, never from the clean
        # reps: averaging a trace-run draft time onto a clean-run tok/s would
        # mix two different server processes.
        tr = bench(f"{prompt}-d{d}-trace")
        if trace and tr and tr.get("median_tps"):
            wall = 64.0 / tr["median_tps"] * 1000.0
            trace["decode_wall_ms"] = round(wall, 1)
            trace["draft_ms"] = round(trace["draft_ms"], 1) if trace.get("draft_ms") else 0.0
            residual = wall - trace["draft_ms"]
            trace["verify_plus_overhead_ms"] = round(residual, 1)
            trace["draft_share"] = round(trace["draft_ms"] / wall, 4)
            trace["verify_plus_overhead_share"] = round(residual / wall, 4)
            trace["split_note"] = ("verify_plus_overhead is the residual: decode wall "
                                   "time minus impl->draft(); it includes the target "
                                   "verify pass plus sampling and streaming")
        entry = {
            "prompt": prompt,
            "depth": int(d),
            "clean_reps": len(clean),
            "tps": tps,
            "median_tps": statistics.median(tps) if tps else None,
            "ttft_s": statistics.median(ttft) if ttft else None,
            "ids": idset([c.get("ids_sha") for c in clean if c.get("ids_sha")]),
            "draft_n": clean[0].get("draft_n") if clean else None,
            "draft_n_accepted": clean[0].get("draft_n_accepted") if clean else None,
            "trace": trace,
        }
        if trace and trace.get("unparsed"):
            entry["warning"] = "the stats line did not parse; see trace.unparsed"
        elif not trace:
            entry["warning"] = "no stats line in the trace log: -lv 4 did not take effect"
        curve.append(entry)

summary = {
    "note": ("clean reps carry tok/s and ids; the -lv 4 trace rep carries the "
             "draft/verify split and acceptance counters. They are never averaged "
             "together because trace logging sits in the decode path."),
    "committed_definition": "1 + acc_tokens / calls_accept (target's own token + accepted drafts)",
    "verbosity": "-lv 4 is the minimum that shows SPC_TRC (LOG_LEVEL_TRACE == 4)",
    "curve": curve,
    "errors": [r for r in (bench(t) for t in group("")) if r and r.get("error")],
}
print(json.dumps(summary, indent=1))
with open(os.path.join(out, "depth-trace.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
PY

log "done (fail=$FAIL)"
exit $FAIL