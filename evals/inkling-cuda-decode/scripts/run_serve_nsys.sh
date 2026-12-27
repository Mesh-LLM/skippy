#!/usr/bin/env bash
# nsys trace of Skippy serve during DFlash2 decode, to find the per-window time outside the target and draft forward
# passes: kernels per window by name, and GPU idle time between kernels (host-side work).
#   NSYS_ENV  space-separated NAME=VALUE settings for the server (default SKIPPY_DFLASH_CHOOSER=0
#             LLAMA_GRAPH_SLOTS=8 LLAMA_GRAPH_SLOTS_MIN_NODES=0 GGML_CUDA_MMQ_FEW_TAIL_OFF=1)
# The decode span is the measured requests' wall-clock interval (serve_bench.py's measured_*_unix_ns) mapped onto
# the trace through its session start time, so the warm-up request is outside it. Exits nonzero when the server
# does not come up, the bench fails, or the trace cannot be read.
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
PORT=19419; BASE="http://127.0.0.1:$PORT"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh" || exit 1
(cd "$SR" && just build backend=cuda cuda_arch=121) >"$OUT/just-build.log" 2>&1 || { grep -m 20 error "$OUT/just-build.log"; exit 1; }
command -v nsys >/dev/null || { log "nsys missing"; exit 1; }
# NSYS_RELEASE=1 (default): the optimized Rust frontend, as in the benchmarks
if [[ "${NSYS_RELEASE:-1}" == 1 ]]; then
  (cd "$SR" && cargo build --release --locked -p skippy-cli --features dynamic-native-runtime) >"$OUT/cargo-release.log" 2>&1 || { grep -m 20 error "$OUT/cargo-release.log"; exit 1; }
  SKIPPY_BIN="$SR/target/release/skippy"
else
  SKIPPY_BIN="$SR/target/debug/skippy"
fi
export_settings "${NSYS_ENV:-SKIPPY_DFLASH_CHOOSER=0 LLAMA_GRAPH_SLOTS=8 LLAMA_GRAPH_SLOTS_MIN_NODES=0 GGML_CUDA_MMQ_FEW_TAIL_OFF=1}"
nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=node -o "$OUT/serve" -f true \
  "$SKIPPY_BIN" --runtime-bundle "$SR/target/debug/native-runtimes" serve --model-path "$M" --model-id inkling-2-mini \
  --ctx-size 16384 --n-gpu-layers 999 --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 \
  --speculative-strategy dflash --draft-model-path "$D" >"$OUT/srv.out" 2>"$OUT/srv.err" &
NP=$!
if ! wait_ready "$NP" "$BASE/v1/models"; then
  log "server under nsys not ready"; tail -n 20 "$OUT/srv.out" "$OUT/srv.err" | cut -c1-250
  kill -INT $NP 2>/dev/null; wait $NP 2>/dev/null; exit 1
fi
python3 "$HERE/serve_bench.py" "$BASE" inkling-2-mini nsys "$OUT/texts" 1 | tee "$OUT/serve.txt" | grep -E 'SUMMARY|FAILED'
brc=$?
kill -INT $NP; wait $NP
[[ $brc == 0 ]] || { log "bench failed"; exit 1; }
nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$OUT/kern" "$OUT/serve.nsys-rep" >"$OUT/nsys-stats.log" 2>&1 \
  && nsys export -t sqlite -o "$OUT/serve.sqlite" -f true "$OUT/serve.nsys-rep" >>"$OUT/nsys-stats.log" 2>&1 \
  || { log "nsys stats/export failed"; tail -n 20 "$OUT/nsys-stats.log"; exit 1; }
python3 - "$OUT" <<'PY' || exit 1
import csv, glob, json, sqlite3, sys
out = sys.argv[1]
rows = [json.loads(l.split(" ", 1)[1]) for l in open(f"{out}/serve.txt") if l.startswith("INKLING_SERVE_ROW ")]
summary = [json.loads(l.split(" ", 1)[1]) for l in open(f"{out}/serve.txt") if l.startswith("INKLING_SERVE_SUMMARY ")][-1]
windows = sum(r["spec"].get("speculative_windows") or 0 for r in rows); toks = sum(r["n"] for r in rows)
print(f"INKLING_NSYS requests={len(rows)} tokens={toks} windows={windows}")
con = sqlite3.connect(f"{out}/serve.sqlite")
# trace timestamps are nanoseconds from the session start, whose wall-clock time the export records
try:
    (epoch,) = con.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
except sqlite3.Error as e:
    sys.exit(f"INKLING_NSYS no session start time in the export ({e}): cannot place the measured requests")
lo, hi = summary["measured_start_unix_ns"] - epoch, summary["measured_end_unix_ns"] - epoch
k = con.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL where start >= ? and end <= ? order by start",
                (lo, hi)).fetchall()
if not k:
    sys.exit(f"INKLING_NSYS no kernels inside the measured requests ({lo}..{hi} ns into the trace)")
t0, t1 = k[0][0], k[-1][1]
busy = 0; last = t0; gaps = []
for s, e, _ in k:
    if s > last:
        gaps.append(s - last)
    busy += max(0, e - max(s, last)); last = max(last, e)
span = (t1 - t0)/1e6
print(f"INKLING_NSYS span_ms={span:.0f} gpu_busy_ms={busy/1e6:.0f} idle_ms={(t1-t0-busy)/1e6:.0f} ({100*(1-busy/(t1-t0)):.1f}% idle)")
big = sorted(gaps, reverse=True)
print(f"INKLING_NSYS gaps>1ms={sum(1 for g in gaps if g > 1e6)} sum_gaps>1ms_ms={sum(g for g in gaps if g > 1e6)/1e6:.0f} top10_ms={[round(g/1e6,2) for g in big[:10]]}")
f = glob.glob(f"{out}/kern*cuda_gpu_kern_sum*.csv")[0]
for r in list(csv.DictReader(open(f)))[:25]:
    print(f"INKLING_NSYS_KERN {float(r['Time (%)']):5.1f}% {float(r['Total Time (ns)'])/1e6:9.1f}ms n={r['Instances']:>7} avg_us={float(r['Avg (ns)'])/1e3:8.2f} {r['Name'][:120]}")
PY
log done
