#!/usr/bin/env bash
# Offline tests of the kit's failure handling and cache publication: stub tools and a stub server, no GPU, model
# download or network. Runs the real kit scripts from a copy of the kit, so the stubs never touch a model directory.
#   bash evals/inkling-cuda-decode/tests/kit_failures.sh
set -uo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fx="$(mktemp -d)"; trap 'rm -rf "$fx"' EXIT
fails=0
check() { # NAME COMMAND...
  local name="$1"; shift
  if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fails=$((fails + 1)); fi
}
not() { ! "$@"; }

# the kit, as the scripts expect to find it: <repo>/evals/inkling-cuda-decode/{scripts,instr}
R="$fx/repo"; S="$R/evals/inkling-cuda-decode/scripts"
mkdir -p "$R/evals/inkling-cuda-decode" "$R/target/debug/native-runtimes" "$R/target/release"
cp -R "$KIT/scripts" "$KIT/instr" "$R/evals/inkling-cuda-decode/"
for b in debug release; do
  printf '#!/usr/bin/env bash\nexec python3 %q "$@"\n' "$KIT/tests/fake_server.py" >"$R/target/$b/skippy"
  chmod +x "$R/target/$b/skippy"
done

# stub tools: GNU stat's -c, dd's O_DIRECT read, and a sha256sum whose digest of input that starts with 64 hex
# digits is those digits, so a fixture file holding a pinned sha256 as its content "matches" that pin
BIN="$fx/bin"; mkdir -p "$BIN"
stub() { printf '#!/usr/bin/env bash\n%s\n' "$2" >"$BIN/$1"; chmod +x "$BIN/$1"; }
stub stat 'fmt=$2; f=$3; exec python3 -c "import os,sys; s=os.stat(sys.argv[2]); print(sys.argv[1].replace(\"%s\",str(s.st_size)).replace(\"%i\",str(s.st_ino)).replace(\"%Y\",str(int(s.st_mtime))))" "$fmt" "$f"'
stub dd 'for a in "$@"; do case "$a" in if=*) exec cat "${a#if=}";; esac; done; exit 1'
stub sha256sum 'digest() { python3 -c "import hashlib,re,sys; d=sys.stdin.buffer.read(); m=re.match(rb\"[0-9a-f]{64}\",d); print(m.group().decode() if m else hashlib.sha256(d).hexdigest())"; }
if [[ "${1:-}" == -c ]]; then
  rc=0; while read -r sha f; do [[ -f "$f" && "$(digest <"$f")" == "$sha" ]] && echo "$f: OK" || { echo "$f: FAILED"; rc=1; }; done; exit $rc
fi
if [[ $# -eq 0 ]]; then printf "%s  -\n" "$(digest)"; else printf "%s  %s\n" "$(digest <"$1")" "$1"; fi'
stub timeout 'shift; exec "$@"'
stub just 'exit 0'
stub cargo 'exit 0'
stub nvidia-smi 'echo "stub GPU"'
export PATH="$BIN:$PATH" HOME="$fx/home" INKLING_MODEL_DIR="$fx/models" INKLING_STORE="$fx/store"
mkdir -p "$HOME" "$INKLING_MODEL_DIR" "$INKLING_STORE"
# shellcheck source=../scripts/common.sh
source "$S/common.sh"

echo "== bench_ts"
check "a result row gives its avg_ts" test "$(printf 'model,avg_ts,stddev_ts\n"m",81.5,0.2\n' | bench_ts)" == 81.5
check "a header without a row fails" not bash -c "source '$S/common.sh'; printf 'model,avg_ts,stddev_ts\n' | bench_ts"

echo "== serve_bench.py"
PORT=19490
bench_against() { # MODE: runs serve_bench against the stub server in MODE
  FAKE_DISABLED_MODE="$1" python3 "$KIT/tests/fake_server.py" --bind-addr "127.0.0.1:$PORT" & local sp=$! rc
  wait_ready "$sp" "http://127.0.0.1:$PORT/v1/models" 50
  python3 "$S/serve_bench.py" "http://127.0.0.1:$PORT" inkling-2-mini t "$fx/texts" 1 >"$fx/bench-$1.txt" 2>&1; rc=$?
  kill -INT "$sp"; wait "$sp" 2>/dev/null
  return $rc
}
check "a clean stream is measured" bench_against ok
check "a clean stream reports the measured interval" grep -q measured_start_unix_ns "$fx/bench-ok.txt"
check "a short completion fails the run" not bench_against short
check "the short count is reported" grep -q 'INKLING_SERVE_FAILED.*expected 160 completion tokens, got 2' "$fx/bench-short.txt"
check "a single delta fails the run" not bench_against single_delta
check "the missing interval is reported" grep -q 'INKLING_SERVE_FAILED.*no measurable decode interval' "$fx/bench-single_delta.txt"
check "invalid streams print no summary" not grep -q INKLING_SERVE_SUMMARY "$fx/bench-short.txt" "$fx/bench-single_delta.txt"
check "an error event fails the run" not bench_against error_frame
check "an error event is reported" grep -q 'INKLING_SERVE_FAILED.*backend failed' "$fx/bench-error_frame.txt"
check "a stream without [DONE] fails the run" not bench_against no_done
check "a failed request prints no summary" not grep -q INKLING_SERVE_SUMMARY "$fx/bench-no_done.txt"

echo "== run_serve.sh"
mv "$S/stage_model.sh" "$S/stage_model.real.sh"; printf '#!/usr/bin/env bash\nexit 0\n' >"$S/stage_model.sh"
serve() { env JIANYANG_ARTIFACT_DIR="$fx/serve-out" SERVE_ROUNDS=1 SERVE_REPEATS=1 "$@" bash "$S/run_serve.sh" >"$fx/serve.log" 2>&1; }
check "both arms clean: success" serve
check "both arms clean: one summary per arm" test "$(grep -c INKLING_SERVE_SUMMARY "$fx/serve-out/serve.txt")" == 2
serve >/dev/null
check "a second run replaces the first run's rows" test "$(grep -c INKLING_SERVE_SUMMARY "$fx/serve-out/serve.txt")" == 2
check "a DFlash arm whose bench fails fails the run" not serve FAKE_DFLASH_MODE=error_frame
check "a server that exits at startup fails the run" not serve FAKE_DISABLED_MODE=no_start
check "a server that exits at startup is reported" grep -q 'server off_r1 not ready' "$fx/serve.log"

echo "== run_dense_q4.sh"
L="$fx/llama"; mkdir -p "$L/src"
printf '        // otherwise, use the standard logic\n        if (!manual && !params->pure) { new_type = llama_tensor_get_type_impl(qs, new_type, tensor, params->ftype, tm.category); }\n' >"$L/src/llama-quant.cpp"
# cmake --build DIR makes DIR/bin/llama-quantize: FAKE_QUANT=fail writes part of its output and fails
stub cmake 'if [[ "$1" == --build ]]; then mkdir -p "$2/bin"; cat >"$2/bin/llama-quantize" <<"Q"
#!/usr/bin/env bash
echo "$*" >>"$FAKE_LOG/quantize.calls"
n=$#; dst="${!n}"; dst_i=$((n - 1)); dst="${!dst_i}"
if [[ "${FAKE_QUANT:-ok}" == fail ]]; then echo partial >"$dst"; exit 1; fi
echo "requant $*" >"$dst"
Q
chmod +x "$2/bin/llama-quantize"; fi; exit 0'
# run_serve.sh stand-in: records the arm, FAKE_SERVE_RC sets its status
mv "$S/run_serve.sh" "$S/run_serve.real.sh"
cat >"$S/run_serve.sh" <<'EOF'
#!/usr/bin/env bash
echo "$SERVE_MODEL $SERVE_DRAFT" >>"$FAKE_LOG/serve.calls"
echo "INKLING_SERVE_SUMMARY {}" >"$JIANYANG_ARTIFACT_DIR/serve.txt"
exit "${FAKE_SERVE_RC:-0}"
EOF
MD="$INKLING_MODEL_DIR"
echo base >"$MD/Inkling-2-Mini-UD-Q4_K_M.gguf"; marker_write "$MD/Inkling-2-Mini-UD-Q4_K_M.gguf" x
echo draft >"$MD/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"; marker_write "$MD/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf" x
export FAKE_LOG="$fx/log"; mkdir -p "$FAKE_LOG" "$fx/work"
dense() { (cd "$fx/work" && env JIANYANG_ARTIFACT_DIR="$fx/dense-out" LLAMA_WORKDIR="$L" "$@" bash "$S/run_dense_q4.sh") >"$fx/dense.log" 2>&1; }
calls() { cat "$FAKE_LOG/$1.calls" 2>/dev/null | wc -l | tr -d ' '; }
dense_target "$MD"; M1_DEFAULT="$M1"
check "a failed requant fails the run" not dense FAKE_QUANT=fail
check "a failed requant leaves nothing at the cached name" test ! -e "$M1_DEFAULT"
check "a failed requant leaves no partial file" test -z "$(find "$MD" -name '*.partial')"
check "a failed requant serves nothing" test "$(calls serve)" == 0
check "a clean requant succeeds" dense
check "a clean requant is published with its record" conv_valid "$M1_DEFAULT" "$DENSE_RECORD"
check "the default arms are the two staged drafter arms" test "$(grep -c 'Draft-Q8_0.gguf$' "$FAKE_LOG/serve.calls")" == 2
q=$(calls quantize); dense
check "a matching requant is reused" test "$(calls quantize)" == "$q"
DENSE_OUTPUT_HEAD=0 dense_target "$MD"
check "another output-head setting names another file" test "$M1" != "$M1_DEFAULT"
dense DENSE_OUTPUT_HEAD=0
check "another output-head setting requantizes" test "$(calls quantize)" == $((q + 1))
echo partial >"$MD/Inkling-2-Mini-UD-Q4_K_M-named.gguf"
dense DENSE_SUFFIX=-named
check "a named file without a record is requantized" test "$(calls quantize)" == $((q + 2))
check "a failed arm fails the run" not dense FAKE_SERVE_RC=1
check "a failed arm keeps its partial rows apart" test -n "$(find "$fx/dense-out" -name 'serve-*.failed.txt')"
mv "$S/run_serve.real.sh" "$S/run_serve.sh"

echo "== stage_model.sh"
mv "$S/stage_model.real.sh" "$S/stage_model.sh"
T=Inkling-2-Mini-UD-Q4_K_M.gguf; TSHA=78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae
D=Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf; DSHA=fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168
TSTORE="$INKLING_STORE/gi-models/unsloth/Inkling-2-Mini-GGUF/8078d149286eec7193795413b9e0643da6d11fa1"
hf() { mkdir -p "$HOME/.cache/huggingface/hub/models--$1/snapshots/r"; printf '%s' "$3" >"$HOME/.cache/huggingface/hub/models--$1/snapshots/r/$2"; }
# downloads: the stub serves $fx/hf/<file>, or fails
mkdir -p "$fx/hf"
stub curl 'out=""; url=""; while [[ $# -gt 0 ]]; do case "$1" in -o) out="$2"; shift;; http*) url="$1";; esac; shift; done
f="$FAKE_HF/${url##*/}"; [[ -f "$f" ]] || exit 22; cp "$f" "$out"'
export FAKE_HF="$fx/hf"
reset_stage() { rm -rf "$INKLING_MODEL_DIR" "$INKLING_STORE" "$HOME/.cache"; mkdir -p "$INKLING_MODEL_DIR" "$INKLING_STORE"; }
stage() { env "$@" bash "$S/stage_model.sh" >"$fx/stage.log" 2>&1; }

reset_stage; hf maternion--Inkling-2-Mini-DFlash2-GGUF "$D" "$DSHA"; echo wrong >"$fx/hf/$T"
check "a target that fails its check fails staging though the draft stages" not stage INKLING_STAGE_DRAFT=1
rm -f "$fx/hf/$T"

reset_stage; hf unsloth--Inkling-2-Mini-GGUF "$T" "$TSHA"
check "a target from the Hugging Face cache stages" stage
check "a target from the Hugging Face cache is published" test "$(head -c 64 "$TSTORE/$T")" == "$TSHA"

reset_stage; hf unsloth--Inkling-2-Mini-GGUF "$T" "$TSHA"; mkdir -p "$TSTORE"; echo corrupt >"$TSTORE/$T"
check "a corrupt store entry does not stop staging" stage
check "a corrupt store entry is replaced by the verified copy" test "$(head -c 64 "$TSTORE/$T")" == "$TSHA"

reset_stage; hf unsloth--Inkling-2-Mini-GGUF "$T" "$TSHA"; stage INKLING_STORE_PUBLISH=0
mkdir -p "$TSTORE"; echo corrupt >"$TSTORE/$T"
check "best-effort staging leaves an existing store entry unread" stage
check "best-effort staging keeps the existing entry" test "$(cat "$TSTORE/$T")" == corrupt
check "the strict publisher replaces a corrupt store entry" stage INKLING_STORE_STRICT=1
check "the strict publisher leaves a verified entry" test "$(head -c 64 "$TSTORE/$T")" == "$TSHA"
if [[ "$(id -u)" != 0 ]]; then
  rm -rf "$INKLING_STORE/gi-models"; mkdir -p "$INKLING_STORE/gi-models"; chmod 500 "$INKLING_STORE/gi-models"
  check "the strict publisher fails when the store is not writable" not stage INKLING_STORE_STRICT=1
  check "best-effort staging succeeds when the store is not writable" stage
  chmod 700 "$INKLING_STORE/gi-models"
fi

reset_stage; hf unsloth--Inkling-2-Mini-GGUF "$T" "$TSHA"; stage INKLING_STORE_PUBLISH=0
check "staging writes a record of the checked file" marker_valid "$INKLING_MODEL_DIR/$T" "$TSHA"
echo other >"$INKLING_MODEL_DIR/$T.new"; mv -f "$INKLING_MODEL_DIR/$T.new" "$INKLING_MODEL_DIR/$T"
check "a file renamed over the checked one invalidates its record" not marker_valid "$INKLING_MODEL_DIR/$T" "$TSHA"
check "a stale record is staged again" stage INKLING_STORE_PUBLISH=0
check "staging again restores the pinned file" test "$(head -c 64 "$INKLING_MODEL_DIR/$T")" == "$TSHA"

echo "== shell syntax"
for f in "$KIT"/scripts/*.sh "$KIT"/tests/*.sh; do check "bash -n $(basename "$f")" bash -n "$f"; done

[[ $fails == 0 ]] && echo "all kit tests passed" || echo "$fails kit test(s) failed"
exit $((fails > 0))
