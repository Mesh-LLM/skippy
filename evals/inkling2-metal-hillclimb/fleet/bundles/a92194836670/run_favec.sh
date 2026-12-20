#!/usr/bin/env bash
# In-job driver, fleet round 29 step 1: the upstream flash-attention vec tuner on this node (pure measurement: no model, no
# server, no tokens/s; nothing is kept or reverted by this job).
# Built from the pinned llama.cpp tree + the kept stack as it stands (the 16 backend patches and the 4 drafter patches, in the
# harness's apply order). The driver checks that the stack leaves the flash-attention vec path and the tuner untouched.
#   ggml-metal-tuning fa-vec --dtype q4_0 --dk 128        (table rows -> stdout, diagnostics -> stderr; FLEET.md "## Round 29")
# Lines of the job log:
#   FAVEC_NODE model=<hw.model> cpu=<brand> mem=<bytes> gpucores=<n> load=<...>
#   FAVEC_STACK patches=<n> fa_vec_hunks=<n> tuning_diff_files=<n>
#   FAVEC_BUILD rc=<rc> seconds=<s> rpath=<the libggml-metal the tuner loads>
#   FAVEC_FAMILY n=<GPU family>        FAVEC_TOKEN name=<device token>       FAVEC_RC rc=<rc> seconds=<s>
#   FAVEC_ROW <one row of the tuner's table output>
#   FAVEC_SWEEP_LOG_BEGIN ... FAVEC_SWEEP_LOG_END     (the complete sweep log, the tuner's stderr)
#   FAVEC_ROWS_BEGIN ... FAVEC_ROWS_END               (the complete table output, the tuner's stdout)
# Override for a local end-to-end run only: INKLING2_FAVEC_ARGS (the tuner's arguments), INKLING2_FAVEC_SETTLE (seconds
# before the sweep). Neither is set in a spec (the validator refuses it). Written for the system bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"

if [[ ! -f scripts/prepare-llama.sh && -n "${JIANYANG_REPO_DIR:-}" ]]; then
  cd "$JIANYANG_REPO_DIR" || exit 90
fi
[[ -f scripts/prepare-llama.sh ]] || { echo "not in the skippy checkout: $PWD"; exit 90; }
WORK="${JIANYANG_WORK_DIR:-$PWD/work}"
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-favec}"
ARGS="${INKLING2_FAVEC_ARGS:-fa-vec --dtype q4_0 --dk 128}"
SETTLE="${INKLING2_FAVEC_SETTLE:-60}"
mkdir -p "$OUT"
# no knob of the stack may leak in from the job environment: the tuner sets the configuration itself, per candidate
unset GGML_METAL_IQ2XXS_MV GGML_METAL_IQ2XXS_MV_PAD GGML_METAL_MUL_MV_ID_NSG GGML_METAL_MUL_MV_ID_NR0 GGML_METAL_MUL_MV_ID_SEL
unset GGML_METAL_FUSION_DISABLE GGML_METAL_N_CB GGML_METAL_N_MAIN_FRAC GGML_METAL_N_MAIN_MIN GGML_METAL_ROWS_DEBUG GGML_METAL_FA_VEC_CFG

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
loads() { uptime | sed 's/.*load averages*: //'; }
thermal() { pmset -g therm 2>/dev/null | tr '\n' ';'; }

echo "FAVEC_NODE model=$(sysctl -n hw.model 2>/dev/null) cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null | tr -d ',') mem=$(sysctl -n hw.memsize 2>/dev/null) gpucores=$(system_profiler SPDisplaysDataType 2>/dev/null | grep -i -m1 'Total Number of Cores' | sed 's/^ *//; s/.*: //') load=[$(loads)]"
log "thermal record at start: $(thermal)"

# ---- the Metal backend of the kept stack -------------------------------------------------------------------
log "preparing the pinned llama.cpp tree"
if ! bash scripts/prepare-llama.sh pinned > "$OUT/prepare.log" 2>&1; then
  log "FATAL: prepare-llama failed"; tail -n 30 "$OUT/prepare.log"; exit 1
fi
apply_patch() { # file description
  if ! git -C .deps/llama.cpp apply --check "$WORK/$1"; then
    log "FATAL: $1 ($2) does not apply"; exit 1
  fi
  git -C .deps/llama.cpp apply "$WORK/$1" || exit 1
}
STACK=(dspark-series.patch dspark-widthlog.patch dspark-opprofile.patch dspark-fusionstats.patch
       dspark-chunking.patch dspark-unfused.patch dspark-classrun.patch dspark-fusion3d.patch
       dspark-widebin.patch dspark-slotorder.patch dspark-ctltanh.patch dspark-relbias.patch
       dspark-mixtail.patch dspark-convstore.patch dspark-iq2kernel-cgoh.patch dspark-iq2xxs-m1-default.patch
       dspark-devtokens.patch dspark-devtokens-default.patch dspark-nologits.patch dspark-nologits-default.patch)
log "applying the kept stack: ${#STACK[@]} patches (16 backend + 4 drafter)"
for p in "${STACK[@]}"; do apply_patch "$p" "kept stack"; done
M=.deps/llama.cpp/ggml/src/ggml-metal
# the stack must leave what this round measures as the pinned tree has it
FA_HUNKS="$(git -C .deps/llama.cpp diff -U0 | grep -c 'fa_vec\|use_vec\|OP_FLASH_ATTN_EXT_VEC\|ggml_metal_op_flash_attn_ext')"
TUNE_DIFF="$(git -C .deps/llama.cpp status --short -- "$M/ggml-metal-tuning.cpp" "$M/ggml-metal-tuning.h" .deps/llama.cpp/tools/tuning "$M/kernels" | grep -c 'fa_vec\|tuning')"
PIN="$(git -C .deps/llama.cpp rev-parse --short=10 HEAD)"
echo "FAVEC_STACK patches=${#STACK[@]} fa_vec_hunks=$FA_HUNKS tuning_diff_files=$TUNE_DIFF tree=$PIN"
if [[ "$FA_HUNKS" != 0 || "$TUNE_DIFF" != 0 ]]; then
  log "FATAL: the kept stack changes the flash-attention vec path or the tuner (fa_vec hunks $FA_HUNKS, tuner files $TUNE_DIFF)"; exit 1
fi
grep -q 'constexpr int FA_VEC_NE11_BUCKETS\[\] = { 1024, 4096, 16384 };' "$M/ggml-metal-tuning.h" \
  || { log "FATAL: FA_VEC_NE11_BUCKETS is not as registered"; exit 1; }
grep -q 'fa_vec_set_override' "$M/ggml-metal-tuning.cpp" || { log "FATAL: fa_vec_set_override is not in the tree"; exit 1; }

B="$OUT/llama-build"
T0=$(date +%s)
cmake -S .deps/llama.cpp -B "$B" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON -DGGML_METAL=ON \
  -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  > "$OUT/cmake.log" 2>&1 || { log "FATAL: cmake configure failed"; tail -n 30 "$OUT/cmake.log"; echo "FAVEC_BUILD rc=1 phase=configure"; exit 1; }
cmake --build "$B" --target ggml-metal-tuning -j 8 > "$OUT/build.log" 2>&1 \
  || { log "FATAL: build of ggml-metal-tuning failed"; tail -n 30 "$OUT/build.log"; echo "FAVEC_BUILD rc=1 phase=build"; exit 1; }
BRC=$?
BIN="$(cd "$B/bin" && pwd -P)"
[[ -x "$BIN/ggml-metal-tuning" ]] || { log "FATAL: no tuner binary in $BIN"; echo "FAVEC_BUILD rc=1 phase=missing"; exit 1; }
# validity: the tuner must load the libggml-metal of this build (the one with the kept stack)
RPATH_LINE="$(DYLD_PRINT_LIBRARIES=1 "$BIN/ggml-metal-tuning" 2>&1 | grep -m1 'libggml-metal' || true)"
echo "FAVEC_BUILD rc=$BRC seconds=$(( $(date +%s) - T0 )) rpath=$RPATH_LINE"
case "$RPATH_LINE" in
  *"$BIN"*) ;;
  *) log "FATAL: the tuner does not load the libggml-metal of this build ($BIN)"; exit 1 ;;
esac

# ---- settle, then the sweep -------------------------------------------------------------------------------------
log "args: $ARGS; settling ${SETTLE}s after the build (load $(loads))"
sleep "$SETTLE"
log "sweep started (load $(loads); thermal record: $(thermal))"
T0=$(date +%s)
"$BIN/ggml-metal-tuning" $ARGS > "$OUT/fa-vec-rows.txt" 2> "$OUT/fa-vec-sweep.log"
RC=$?
SEC=$(( $(date +%s) - T0 ))
FAM="$(grep -m1 -o 'GPU family: MTLGPUFamilyApple[0-9]*' "$OUT/fa-vec-sweep.log" | grep -o '[0-9]*$')"
TOK="$(grep -m1 '^device token: ' "$OUT/fa-vec-sweep.log" | sed 's/^device token: //')"
echo "FAVEC_FAMILY n=${FAM:-none}"
echo "FAVEC_TOKEN name=${TOK:-none}"
echo "FAVEC_RC rc=$RC seconds=$SEC cells=$(grep -c '^# dtype=.* ne01=' "$OUT/fa-vec-sweep.log") dropped=$(grep -c '^# DROP untrusted cell' "$OUT/fa-vec-sweep.log")"
while IFS= read -r r; do [[ -n "$r" ]] && echo "FAVEC_ROW $r"; done < "$OUT/fa-vec-rows.txt"
echo "FAVEC_SWEEP_LOG_BEGIN"
cat "$OUT/fa-vec-sweep.log"
echo "FAVEC_SWEEP_LOG_END"
echo "FAVEC_ROWS_BEGIN"
cat "$OUT/fa-vec-rows.txt"
echo "FAVEC_ROWS_END"
log "end: load $(loads); thermal record: $(thermal)"
log "done: tuner rc=$RC in ${SEC}s"
exit $RC
