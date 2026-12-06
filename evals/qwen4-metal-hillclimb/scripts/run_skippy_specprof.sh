#!/usr/bin/env bash
# Profile Skippy's own DFlash2 serving path for Qwen4: build Skippy with the env-gated per-op
# profiler and GPU idle tracker compiled into its native runtime, then serve with DFlash2 and
# report throughput, GPU busy share and a per-op GPU time table. Experiment only.
# Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"; D="$MODELS/Qwen4-35B-A3B-DFlash2-RadixArk-BF16.gguf"
DRAFT="${QWEN4_DRAFT_FILE:-$D}"; DMAX="${QWEN4_DFLASH_MAX:-7}"
PORT=19397; BASE="http://127.0.0.1:$PORT"; MODEL_ID=qwen4-35b-a3b
EXTRA='{"chat_template_kwargs":{"reasoning_effort":"low"}}'
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" >/dev/null || exit 1
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_dflash2.sh" || exit 1
cd "$REPO" && just llama-prepare >"$OUT/prepare.log" 2>&1 || exit 1
L=.deps/llama.cpp
python3 "$HERE/../instr/instr.py" "$L" "$HERE/../instr/gi_hdr.m" "$HERE/../instr/gi_prof.m" >/dev/null || exit 1
python3 "$HERE/../instr/timing.py" "$REPO" || exit 1
git -C "$L" -c user.name=x -c user.email=x@x commit -qam "experiment: env-gated Metal profiler and phase timers" || exit 1
git -C "$L" rev-parse HEAD > "$L/.skippy-patched-sha"
just build backend="metal" >"$OUT/build.log" 2>&1 || { tail -n 30 "$OUT/build.log"; exit 1; }
SKIPPY="$REPO/target/debug/skippy"; BUNDLE="$REPO/target/debug/native-runtimes"
log "built instrumented Skippy at $(git rev-parse --short HEAD), llama.cpp $(git -C "$L" rev-parse --short HEAD)"
SP=""
serve() { # serve TAG SPEC(off|dflash) ENV...
  local tag="$1" spec="$2"; shift 2
  local sargs=(--speculative-strategy disabled)
  [[ "$spec" == dflash ]] && sargs=(--speculative-strategy dflash --draft-model-path "$DRAFT" --dflash-max-tokens "$DMAX")
  env "$@" "$SKIPPY" --runtime-bundle "$BUNDLE" serve --model-path "$M" --model-id "$MODEL_ID" --ctx-size 16384 --n-gpu-layers 999 \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 --startup-timeout-secs 1500 \
    --telemetry-level summary --telemetry-queue-capacity 4096 \
    "${sargs[@]}" >"$OUT/srv_$tag.out" 2>"$OUT/srv_$tag.err" &
  SP=$!; local i; for i in $(seq 1 1800); do curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1 && return 0; kill -0 $SP 2>/dev/null || break; sleep 1; done
  log "server $tag failed"; tail -n 20 "$OUT/srv_$tag.out" "$OUT/srv_$tag.err" | cut -c1-250; SP=""; return 1
}
stop() { [[ -n "$SP" ]] || return 0; kill -INT $SP 2>/dev/null; local i; for i in $(seq 1 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -KILL $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; }
trap stop EXIT
if [[ "${QWEN4_IDLE_ONLY:-0}" == 1 ]]; then
  for arm in off dflash; do
    serve "idle_$arm" "$arm" GI_GPU_IDLE=1 SKIPPY_PHASE_TIMING=1 && { python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" "idle_$arm" "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
    grep -h "GI_GPU_IDLE" "$OUT/srv_idle_$arm.err" "$OUT/srv_idle_$arm.out" | grep total | sed "s/^/QWEN4_IDLE $arm /"
    grep -h "GI_PHASE" "$OUT/srv_idle_$arm.err" "$OUT/srv_idle_$arm.out" | tail -n 4 | sed "s/^/QWEN4_PHASE $arm /"
    python3 - "$OUT/srv_idle_$arm.err" "$OUT/srv_idle_$arm.out" <<'PY'
import json, sys, collections
tot = collections.Counter(); n = 0
for path in sys.argv[1:]:
    for line in open(path, errors="replace"):
        if "llama_stage.spec.primary_verify_elapsed_ms" not in line or not line.startswith("{"): continue
        try: ev = json.loads(line)
        except ValueError: continue
        a = ev.get("attributes", {})
        n += 1
        for k, v in a.items():
            if k.startswith("llama_stage.spec.") and isinstance(v, (int, float)) and not isinstance(v, bool): tot[k] += v
        for k in ("llama_stage.decode_ms", "llama_stage.generation_ms", "llama_stage.completion_tokens"):
            if isinstance(a.get(k), (int, float)): tot[k] += a[k]
if n: print("QWEN4_SPECPHASES requests=%d %s" % (n, json.dumps({k.replace("llama_stage.", ""): round(v, 1) for k, v in sorted(tot.items())})))
else: print("QWEN4_SPECPHASES none found")
PY
  done
  log done; exit 0
fi
serve plain dflash X=1 && { python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" plain "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
serve idle dflash GI_GPU_IDLE=1 && { python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" idle "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
grep -h "GI_GPU_IDLE" "$OUT/srv_idle.err" "$OUT/srv_idle.out" | tail -n 6 | sed 's/^/QWEN4_IDLE /'
serve prof dflash GI_OP_PROFILE=1 && { CODE_BENCH_PROMPTS=2 CODE_BENCH_TOKENS=128 python3 "$HERE/code_bench.py" "$BASE" "$MODEL_ID" prof "$OUT/texts" "$EXTRA" | grep SUMMARY; stop; }
grep -h "^GI_PROF" "$OUT/srv_prof.err" "$OUT/srv_prof.out" > "$OUT/opprof_skippy_spec.txt"
sed 's/^/QWEN4_OPPROF /' "$OUT/opprof_skippy_spec.txt" | head -n 50
log done
