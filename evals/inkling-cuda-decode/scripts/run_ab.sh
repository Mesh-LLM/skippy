#!/usr/bin/env bash
# Check and time one CUDA candidate against its off switch in the same binary.
#   AB_OFF="NAME=1"        environment that turns the candidate off (required)
#   AB_TESTS="OP1,OP2"     test-backend-ops ops that must pass on CUDA (default MUL_MAT)
#   AB_ROUNDS=4            alternating on/off pairs per config
# Reports:
#   INKLING_CUDA_OPTEST    test-backend-ops pass/fail per op
#   INKLING_CUDA_GROUPS    fused-group histogram of 4 decode tokens (GI_TRACE), on and off
#   INKLING_CUDA_GREEDY    greedy 128-token output identical on/off
#   INKLING_CUDA_AB        tokens/s per config, arm and round (ts=FAILED when llama-bench printed no result)
# Exits nonzero when an op test or a timed run fails.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
L="$LLAMA_WORKDIR"; WORK="${INKLING_WORK:-$PWD/inkling-work}"; mkdir -p "$WORK"
OFF="${AB_OFF:?AB_OFF=NAME=1 is required}"; ROUNDS="${AB_ROUNDS:-4}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee "$OUT/device.txt"
timeout 2400 env INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
S="$WORK/llama-trace"; rm -rf "$S"; cp -a "$L" "$S"; rm -rf "$S"/build*
python3 "$HERE/../instr/skip_cuda.py" "$S" || exit 1
log "build"
cmake -S "$S" -B "$S/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/cmake.log" 2>&1 || { tail -n 20 "$OUT/cmake.log"; exit 1; }
cmake --build "$S/build" --target llama-bench llama-completion test-backend-ops -j 16 >"$OUT/build.log" 2>&1 || { grep -m 30 -E 'error' "$OUT/build.log"; exit 1; }
B="$S/build/bin"
rc=0
log "op tests"
for op in $(echo "${AB_TESTS:-MUL_MAT}" | tr ',' ' '); do
  timeout 1200 "$B/test-backend-ops" test -o "$op" -b CUDA0 >"$OUT/optest-$op.log" 2>&1; trc=$?
  [[ $trc == 0 ]] || rc=1
  echo "INKLING_CUDA_OPTEST op=$op rc=$trc $(grep -E 'tests passed' "$OUT/optest-$op.log" | tail -n 1) fails=$(grep -c 'FAIL' "$OUT/optest-$op.log")"
  grep 'FAIL' "$OUT/optest-$op.log" | head -n 10
done
log "group trace"
for arm in on off; do
  if [[ $arm == on ]]; then e=DEFAULT=1; else e="$OFF"; fi
  env GI_TRACE=1 GGML_CUDA_DISABLE_GRAPHS=1 $e "$B/llama-bench" -m "$M" -ngl 999 -fa 1 -p 0 -n 4 -r 1 2>"$OUT/trace-$arm.txt" >/dev/null
  echo "INKLING_CUDA_GROUPS arm=$arm dispatches=$(grep -c GI_DISPATCH "$OUT/trace-$arm.txt") $(grep -oE 'GI_DISPATCH n=[0-9]+ first=MUL_MAT:[^ ]* last=MUL_MAT:' "$OUT/trace-$arm.txt" | grep -oE 'n=[0-9]+' | sort | uniq -c | tr '\n' ' ')"
  gzip -f "$OUT/trace-$arm.txt"
done
log "greedy"
P='Write a Python function that parses an ISO 8601 date and explain edge cases.'
for arm in on off; do
  if [[ $arm == on ]]; then e=DEFAULT=1; else e="$OFF"; fi
  env $e "$B/llama-completion" -m "$M" -ngl 999 -fa on --temp 0 -n 128 -no-cnv --no-display-prompt -p "$P" >"$OUT/greedy-$arm.txt" 2>"$OUT/greedy-$arm.err"
done
if [[ -s "$OUT/greedy-on.txt" ]] && cmp -s "$OUT/greedy-on.txt" "$OUT/greedy-off.txt"; then echo "INKLING_CUDA_GREEDY identical bytes=$(wc -c < "$OUT/greedy-on.txt")"
else echo "INKLING_CUDA_GREEDY DIFFERENT on=$(wc -c < "$OUT/greedy-on.txt") off=$(wc -c < "$OUT/greedy-off.txt") first_diff=$(cmp "$OUT/greedy-on.txt" "$OUT/greedy-off.txt" | head -n 1)"; fi
lb() { local cfg="$1"; shift; env "$@" "$B/llama-bench" -m "$M" -ngl 999 -fa 1 $cfg -r 3 -o csv 2>>"$OUT/bench.err" | bench_ts; }
"$B/llama-bench" -m "$M" -ngl 999 -fa 1 -p 0 -n 16 -r 1 >/dev/null 2>&1
log "alternating A/B"
for cfg in "-p 0 -n 128" "-p 2 -n 0 -d 1024" "-p 4 -n 0 -d 1024" "-p 8 -n 0 -d 1024" "-p 0 -n 128 -d 16384" "-p 2048 -n 0"; do
  for r in $(seq 1 "$ROUNDS"); do
    if (( r % 2 )); then order="on off"; else order="off on"; fi
    for arm in $order; do
      if [[ $arm == on ]]; then e=DEFAULT=1; else e="$OFF"; fi
      ts=$(lb "$cfg" $e) || { ts=FAILED; rc=1; }
      echo "INKLING_CUDA_AB cfg=[$cfg] round=$r arm=$arm ts=$ts"
    done
  done
done
log done
exit "$rc"
