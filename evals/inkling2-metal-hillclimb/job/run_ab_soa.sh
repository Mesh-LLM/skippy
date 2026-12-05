#!/usr/bin/env bash
# A/B job for the Inkling 2 Metal hill climb, candidate P18 (SoA expert repack).
# One binary, one node, alternating order: the candidate opts into the repack via
# INKLING2_MOE_SOA, so both phases run the same compiled kernels for everything
# else. The repack writes into the weights buffer, which needs a writable buffer
# (--mmap=false), so both
# phases load that way. The repack is value-identical, so the greedy sanity text
# must match exactly; a mismatch rejects the candidate before any timing is recorded.
#
# Firing proofs, both required:
#   candidate: INKLING2_MOE_SOA tensors=<n> mb=<m>   (n > 0)
#              MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_soa
#   control:   no INKLING2_MOE_SOA line
# Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1

S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$S/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/inkling2-hillclimb}"
mkdir -p "$OUT"
SKIPPY="$REPO/target/debug/skippy"
BUNDLE="$REPO/target/debug/native-runtimes"
PORT="${INKLING2_PORT:-19339}"
BASE="http://127.0.0.1:$PORT"
MODEL_ID="inkling2-mini"
HF_REPO="ggml-org/Inkling-2-Mini-GGUF"
HF_REVISION="0bdc580634ceac4c4d921f452777bf44228de9af"
EXPECTED_SHA="cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"
CTX="${INKLING2_CTX:-12288}"
REPS="${INKLING2_REPS:-6}"
SERVER_PID=""
FAIL=0

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# model: token-free anonymous download (the fleet HF_TOKEN is revoked)
MODEL=""
mkdir -p "$OUT/hf-home"
if command -v hf >/dev/null 2>&1; then
  MODEL="$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" hf download "$HF_REPO" Inkling-2-Mini-IQ4_NL.gguf --revision "$HF_REVISION" 2>"$OUT/hf_download_soa.log" | awk '{sub(/^[[:space:]]*path:[[:space:]]*/, "")} /^\//{p=$0} END{print p}')"
else
  MODEL="$(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$OUT/hf-home" python3 - "$HF_REPO" Inkling-2-Mini-IQ4_NL.gguf "$HF_REVISION" 2>>"$OUT/hf_download_soa.log" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3]))
PY
)"
fi
if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
  log "model download failed; log tail:"
  tail -n 10 "$OUT/hf_download_soa.log" 2>/dev/null
  exit 1
fi
sha="$(shasum -a 256 "$MODEL" | awk '{print $1}')"
if [[ "$sha" != "$EXPECTED_SHA" ]]; then
  log "FATAL: sha256 mismatch, expected $EXPECTED_SHA"
  exit 1
fi
log "model ok: ${sha:0:16}..."

start() {
  # start TAG DISABLE_ENV -> sets SERVER_PID
  local tag="$1" disable_env="$2" i ready=0
  [[ -z "$disable_env" ]] || export "$disable_env"
  "$SKIPPY" --runtime-bundle "$BUNDLE" serve \
    --model-path "$MODEL" --model-id "$MODEL_ID" --ctx-size "$CTX" --n-gpu-layers 999 --mmap=false \
    --bind-addr "127.0.0.1:$PORT" --generation-concurrency 1 \
    --speculative-strategy disabled --startup-timeout-secs 1500 \
    --telemetry-level summary --telemetry-queue-capacity 1024 \
    >"$OUT/server_soa_$tag.stdout.log" 2>"$OUT/server_soa_$tag.stderr.log" &
  SERVER_PID=$!
  for i in $(seq 1 1800); do
    if curl -sf -m 5 "$BASE/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  [[ -z "$disable_env" ]] || unset "${disable_env%%=*}"
  if [[ "$ready" != 1 ]]; then
    log "server $tag not ready; last stderr:"
    tail -n 30 "$OUT/server_soa_$tag.stderr.log" 2>/dev/null | cut -c1-300
    SERVER_PID=""
    return 1
  fi
  log "server $tag ready after ${i}s (pid $SERVER_PID)"
}

stop() {
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" i
  SERVER_PID=""
  kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  log "server $pid stopped"
}
trap 'stop' EXIT

# preflight: one greedy request, keep the raw body and the logits probe so a
# proof-pass phase that fails sampling explains itself
preflight() {
  local tag="$1" body="$OUT/preflight_soa_$tag.json"
  local code
  code="$(curl -s -m 300 -o "$body" -w '%{http_code}' "$BASE/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":false}")"
  log "preflight $tag http=$code body=$(head -c 400 "$body" 2>/dev/null)"
  if [[ "$code" != 200 ]]; then
    log "PREFLIGHT FAIL $tag; stderr tail:"
    tail -n 40 "$OUT/server_soa_$tag.stderr.log" 2>/dev/null | cut -c1-400 | sed 's/^/  | /'
    return 1
  fi
  return 0
}

# one phase: start, preflight, bench sanity+c1, stop, verify the proofs for that tag
run_phase() {
  local tag="$1" disable_env="$2"
  if ! start "$tag" "$disable_env"; then FAIL=1; return 1; fi
  preflight "$tag" || FAIL=1
  python3 "$S/../scripts/bench.py" --base-url "$BASE" --model-id "$MODEL_ID" --quant IQ4_NL \
    --phases sanity,c1 --reps "$REPS" --tag "bench_soa_$tag" --out "$OUT/bench_soa_$tag.json"
  [[ $? != 0 ]] && { log "bench $tag FAILED"; FAIL=1; }
  stop
  # keep the tail of every server log in the artifact dir for post-mortem
  cp "$OUT/server_soa_$tag.stderr.log" "$OUT/server_soa_$tag.stderr.tail.log" 2>/dev/null
  if [[ "$tag" == cand* ]]; then
    log "candidate $tag stderr grep (sampling/nan/assert/oom):"
    grep -iE 'nan|inf|assert|sampling produced|out of memory|error' "$OUT/server_soa_$tag.stderr.log" 2>/dev/null \
      | tail -n 20 | cut -c1-400 | sed 's/^/  | /'
  fi

  local err="$OUT/server_soa_$tag.stderr.log"
  if [[ "$tag" == cand* ]]; then
    local soa_line
    soa_line="$(grep -m1 'INKLING2_MOE_SOA tensors=' "$err" 2>/dev/null)"
    if [[ -z "$soa_line" ]]; then
      log "FATAL: the repack did not run in $tag (no INKLING2_MOE_SOA line) - the build lacks model_support 0028"
      FAIL=1
    else
      printf '  proof: %s\n' "$soa_line"
      local n="${soa_line#*tensors=}"; n="${n%% *}"
      [[ "${n:-0}" -gt 0 ]] || { log "FATAL: repack reported 0 tensors in $tag"; FAIL=1; }
    fi
    if ! grep -q 'MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_soa ' "$err" 2>/dev/null; then
      log "FATAL: the SoA kernel was not selected in $tag - the MoE GEMV ran the interleaved kernel"
      FAIL=1
    fi
    grep -m1 'MUL_MV_ID_TUNING base=' "$err" | sed 's/^/  fired: /'
  else
    if grep -q 'INKLING2_MOE_SOA tensors=' "$err" 2>/dev/null; then
      log "FATAL: the control phase repacked the experts - the toggle did not fire"
      FAIL=1
    fi
  fi
}

# alternating order: ctl, cand, ctl, cand - drift shows up as ctl1 != ctl2
run_phase ctl1 ""
run_phase cand1 "INKLING2_MOE_SOA=1"
run_phase ctl2 ""
run_phase cand2 "INKLING2_MOE_SOA=1"

# ---- digest gate: the repack is value-identical, so greedy text must match ---
python3 - "$OUT" <<'PY'
import hashlib, json, os, sys
out = sys.argv[1]
rows = {}
for tag in ("ctl1", "cand1", "ctl2", "cand2"):
    p = os.path.join(out, "bench_soa_%s.json" % tag)
    if not os.path.exists(p):
        print("MISSING %s" % tag); continue
    d = json.load(open(p)); r = d.get("results", d)
    text = (r.get("sanity") or {}).get("text") or ""
    digest = hashlib.sha256(text.encode()).hexdigest()[:8]
    c1 = r.get("c1_decode"); step = r.get("c1_step_ms")
    rows[tag] = (digest, c1, step)
    print("%-6s digest=%s c1=%s step=%s" % (tag, digest, c1, step))
ctl = {rows[t][0] for t in ("ctl1", "ctl2") if t in rows}
cand = {rows[t][0] for t in ("cand1", "cand2") if t in rows}
if not ctl or not cand:
    print("DIGEST GATE: incomplete")
elif ctl == cand:
    print("DIGEST GATE: PASS (control and candidate greedy text identical)")
else:
    print("DIGEST GATE: FAIL (control %s vs candidate %s) - reject the candidate" % (sorted(ctl), sorted(cand)))
    sys.exit(3)
if len(ctl) > 1:
    print("WARNING: control phases disagree (%s) - the node drifted within the job" % sorted(ctl))
c1c = [rows[t][1] for t in ("ctl1", "ctl2") if t in rows and rows[t][1]]
c1k = [rows[t][1] for t in ("cand1", "cand2") if t in rows and rows[t][1]]
if c1c and c1k:
    mc = sum(c1c)/len(c1c); mk = sum(c1k)/len(c1k)
    print("SUMMARY control c1=%.2f candidate c1=%.2f delta=%+.2f%%" % (mc, mk, 100.0*(mk-mc)/mc))
PY
rc=$?
[[ "$rc" != 0 ]] && FAIL=1

log "ab_soa finished FAIL=$FAIL"
exit "$FAIL"
