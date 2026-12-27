#!/usr/bin/env bash
# Where a multi-token verify step goes on a DGX Spark (CUDA).
#   INKLING_CUDA_VROWS   ms per verify batch for 1..8 rows at 1K context (llama-bench -p R -d 1024)
#   INKLING_CUDA_VKERN   nsys kernel table of 8-row batches (-p 8, 30 repetitions) at an empty context: a 1K depth
#                        would put llama-bench's 1K-token prefill before every repetition into the same table, so
#                        attention here reads less KV than in the 1K timing arms
#   INKLING_CUDA_VSKIP   8-row verify @1K with op classes skipped (upper bound of removing them)
# Exits nonzero when a timed run (ts=FAILED) or the profile fails.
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
S="$WORK/llama-skip"; rm -rf "$S"; cp -a "$L" "$S"; rm -rf "$S"/build*
python3 "$HERE/../instr/skip_cuda.py" "$S" || exit 1
cmake -S "$S" -B "$S/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$S/build" --target llama-bench -j 16 >"$OUT/build.log" 2>&1 || { grep -m 20 error "$OUT/build.log"; exit 1; }
B="$S/build/bin/llama-bench"
lb() { local cfg="$1"; shift; env "$@" "$B" -m "$M" -ngl 999 -fa 1 $cfg -r 5 -o csv 2>>"$OUT/bench.err" | bench_ts; }
rc=0
"$B" -m "$M" -ngl 999 -fa 1 -p 8 -n 0 -r 1 >/dev/null 2>&1
for r in 1 2 3 4 5 6 7 8; do
  ts=$(lb "-p $r -n 0 -d 1024") || { ts=FAILED; rc=1; }; echo "INKLING_CUDA_VROWS rows=$r ts=$ts ms=$(python3 -c "print(round(1000*$r/$ts,2))" 2>/dev/null)"
done
UNARY="UNARY,GLU,SCALE,SOFT_MAX"; STATE="GET_ROWS,CPY,CONCAT,SET_ROWS,CONT,REPEAT"
ELEM="MUL,ADD,SUB,RMS_NORM,L2_NORM,SQR,SUM_ROWS,CLAMP"; CONV="SSM_CONV,SSM_CONV_UPDATE"; ATTN="FLASH_ATTN_EXT,ROPE"
SMALL="$UNARY,$STATE,$ELEM,$CONV"
for arm in "" "$SMALL" "$ATTN" "MUL_MAT_ID" "MUL_MAT" "ARGSORT,TOP_K,MUL_MAT_ID" "$SMALL,$ATTN,MUL_MAT" "$SMALL,$ATTN,MUL_MAT_ID"; do
  ts=$(lb "-p 8 -n 0 -d 1024" "GI_SKIP_OP=$arm") || { ts=FAILED; rc=1; }; echo "INKLING_CUDA_VSKIP skip=[${arm:-none}] ts=$ts ms=$(python3 -c "print(round(8000/$ts,2))" 2>/dev/null)"
done
if command -v nsys >/dev/null 2>&1; then
  nsys profile -t cuda --cuda-graph-trace=node -o "$OUT/verify8" -f true "$B" -m "$M" -ngl 999 -fa 1 -p 8 -n 0 -r 30 >"$OUT/nsys.log" 2>&1 \
  && nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$OUT/vkern" "$OUT/verify8.nsys-rep" >>"$OUT/nsys.log" 2>&1 \
  && python3 - "$OUT"/vkern*cuda_gpu_kern_sum*.csv <<'PY' || { echo "INKLING_CUDA_VKERN FAILED"; tail -n 20 "$OUT/nsys.log"; rc=1; }
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(r["Total Time (ns)"]) for r in rows)
print(f"INKLING_CUDA_VKERN total_ms={tot/1e6:.1f} (31 batches of 8 incl. warm-up, empty context)")
for r in rows[:30]:
    print(f"INKLING_CUDA_VKERN {float(r['Time (%)']):5.1f}% {float(r['Total Time (ns)'])/1e6/31:7.3f}ms/batch n/batch={int(r['Instances'])/31:6.1f} avg_us={float(r['Avg (ns)'])/1e3:7.2f} {r['Name'][:140]}")
PY
fi
log done
exit "$rc"
