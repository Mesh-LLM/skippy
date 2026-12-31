#!/usr/bin/env bash
# Skippy's own span trace (cargo feature `trace`, SKIPPY_TELEMETRY_OTLP_FILE) of serve during DFlash2 decode: time and
# count per span name per speculative window, to account for the host work between the GPU phases.
#   TRACE_ENV  space-separated NAME=VALUE settings for the server (default SKIPPY_DFLASH_CHOOSER=0)
# Only spans that start and end inside the measured requests (serve_bench.py's measured_*_unix_ns) are counted, so
# the warm-up requests are left out. Exits nonzero when the server does not come up, the bench fails, or no spans
# were recorded.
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
PORT=19421; BASE="http://127.0.0.1:$PORT"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh" || exit 1
(cd "$SR" && just build backend=cuda cuda_arch=121) >"$OUT/just-build.log" 2>&1 || { grep -m 20 error "$OUT/just-build.log"; exit 1; }
(cd "$SR" && cargo build --locked -p skippy-cli --features dynamic-native-runtime,trace) >"$OUT/cargo-trace.log" 2>&1 || { grep -m 20 error "$OUT/cargo-trace.log"; exit 1; }
export_settings "${TRACE_ENV:-SKIPPY_DFLASH_CHOOSER=0}"
# the sink appends, so a file left by an earlier run would add its spans to this one's
rm -f "$OUT/spans.otlp.jsonl"
export SKIPPY_TELEMETRY_OTLP_FILE="$OUT/spans.otlp.jsonl"
"$SR/target/debug/skippy" --runtime-bundle "$SR/target/debug/native-runtimes" serve --model-path "$M" --model-id inkling-2-mini \
  --ctx-size 16384 --n-gpu-layers 999 --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 \
  --speculative-strategy dflash --draft-model-path "$D" --telemetry-level debug >"$OUT/srv.out" 2>"$OUT/srv.err" &
SP=$!
if ! wait_ready "$SP" "$BASE/v1/models"; then
  log "server not ready"; tail -n 20 "$OUT/srv.out" "$OUT/srv.err" | cut -c1-250; kill -INT $SP 2>/dev/null; wait $SP 2>/dev/null; exit 1
fi
curl -sf -m 300 "$BASE/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32,"temperature":0}' >/dev/null \
  || { log "warm-up request failed"; kill -INT $SP; wait $SP; exit 1; }
python3 "$HERE/serve_bench.py" "$BASE" inkling-2-mini trace "$OUT/texts" 1 | tee "$OUT/serve.txt" | grep -E 'SUMMARY|FAILED'
brc=$?
kill -INT $SP; wait $SP
[[ $brc == 0 ]] || { log "bench failed"; exit 1; }
ls -la "$OUT"/spans.otlp.jsonl 2>/dev/null
python3 - "$OUT" <<'PY' || exit 1
import collections, json, sys
out = sys.argv[1]
rows = [json.loads(l.split(" ", 1)[1]) for l in open(f"{out}/serve.txt") if l.startswith("INKLING_SERVE_ROW ")]
summary = [json.loads(l.split(" ", 1)[1]) for l in open(f"{out}/serve.txt") if l.startswith("INKLING_SERVE_SUMMARY ")][-1]
lo, hi = summary["measured_start_unix_ns"], summary["measured_end_unix_ns"]
windows = sum(r["spec"].get("speculative_windows") or 0 for r in rows)
spans = []
try:
    for line in open(f"{out}/spans.otlp.jsonl"):
        d = json.loads(line)
        for rs in d.get("resourceSpans", []):
            for ss in rs.get("scopeSpans", []):
                for sp in ss.get("spans", []):
                    spans.append((sp["name"], int(sp["startTimeUnixNano"]), int(sp["endTimeUnixNano"])))
except FileNotFoundError:
    sys.exit("INKLING_TRACE no span file")
recorded = len(spans)
spans = [s for s in spans if s[1] >= lo and s[2] <= hi]
print(f"INKLING_TRACE spans={len(spans)} of {recorded} inside the measured requests, windows={windows}")
if not spans:
    sys.exit("INKLING_TRACE no spans inside the measured requests")
tot = collections.Counter(); cnt = collections.Counter()
for n, a, b in spans:
    tot[n] += b - a; cnt[n] += 1
for n, t in tot.most_common(45):
    print(f"INKLING_TRACE {t/1e6/max(windows,1):8.2f} ms/window  n/window={cnt[n]/max(windows,1):6.2f}  total={t/1e6:9.1f} ms  {n}")
PY
log done
