#!/usr/bin/env bash
# Sweep environment arms of one build on few-row verify batches.
#   SWEEP_ARMS  ';'-separated arms, each a space-separated list of NAME=value (DEFAULT=1 for none)
#   SWEEP_CFGS  ';'-separated llama-bench configs (default: verify of 2, 4 and 8 rows at 1K)
#   SWEEP_TESTS test-backend-ops ops checked under every arm (default MUL_MAT_ID)
# Prints INKLING_CUDA_SWEEP lines (tokens/s) in rotating arm order, INKLING_CUDA_SWEEP_TEST and _GREEDY per arm.
# Exits nonzero when an op test or a timed run fails (ts=FAILED).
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
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
cmake -S "$L" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$WORK/build" --target llama-bench llama-completion test-backend-ops -j 16 >"$OUT/build.log" 2>&1 || { grep -m 20 error "$OUT/build.log"; exit 1; }
B="$WORK/build/bin"
IFS=';' read -r -a ARMS <<< "${SWEEP_ARMS:?SWEEP_ARMS is required}"
IFS=';' read -r -a CFGS <<< "${SWEEP_CFGS:--p 2 -n 0 -d 1024;-p 4 -n 0 -d 1024;-p 8 -n 0 -d 1024}"
P='Write a Python function that parses an ISO 8601 date and explain edge cases.'
rc=0
for a in "${!ARMS[@]}"; do
  arm="${ARMS[$a]}"
  for op in $(echo "${SWEEP_TESTS:-MUL_MAT_ID}" | tr ',' ' '); do
    env $arm timeout 1200 "$B/test-backend-ops" test -o "$op" -b CUDA0 >"$OUT/optest-$a-$op.log" 2>&1; trc=$?
    [[ $trc == 0 ]] || rc=1
    echo "INKLING_CUDA_SWEEP_TEST arm=[$arm] op=$op rc=$trc $(grep -E 'tests passed' "$OUT/optest-$a-$op.log" | tail -n 1)"
  done
  env $arm "$B/llama-completion" -m "$M" -ngl 999 -fa on --temp 0 -n 128 -no-cnv --no-display-prompt -p "$P" >"$OUT/greedy-$a.txt" 2>/dev/null
  echo "INKLING_CUDA_SWEEP_GREEDY arm=[$arm] md5=$(md5sum < "$OUT/greedy-$a.txt" | cut -c1-12) bytes=$(wc -c < "$OUT/greedy-$a.txt")"
done
lb() { local cfg="$1"; shift; env "$@" "$B/llama-bench" -m "$M" -ngl 999 -fa 1 $cfg -r 3 -o csv 2>>"$OUT/bench.err" | bench_ts; }
"$B/llama-bench" -m "$M" -ngl 999 -fa 1 -p 8 -n 0 -r 1 >/dev/null 2>&1
n=${#ARMS[@]}
for cfg in "${CFGS[@]}"; do
  for r in 1 2 3; do
    for k in $(seq 0 $((n - 1))); do
      a=$(( (k + r) % n ))
      ts=$(lb "$cfg" ${ARMS[$a]}) || { ts=FAILED; rc=1; }
      echo "INKLING_CUDA_SWEEP cfg=[$cfg] round=$r arm=[${ARMS[$a]}] ts=$ts"
    done
  done
done
log done
exit "$rc"
