#!/usr/bin/env bash
# Where Inkling 2 Mini decode time goes on a DGX Spark (CUDA), to pick the next fused kernel.
# Expects a prepared tree at $LLAMA_WORKDIR. Builds a plain and a skip-hook copy of llama-bench,
# then reports:
#   INKLING_CUDA_TG     llama-bench tg128 / 2-row verify @1K / pp2048 for default, fusion off, graphs off
#   nsys kernel table   per-kernel time and launches for 64 decode tokens (cuda_gpu_kern_sum)
#   INKLING_CUDA_SKIP   tokens/s with op classes skipped: upper bound for removing or fusing them. The hook skips
#                       a node before fusion, so with fusion on an op absorbed into a fused group led by another op
#                       still runs; INKLING_CUDA_SKIP_NOFUSE (fusion off) is the clean bound.
# A timed run that prints no result reports ts=FAILED and makes the job exit nonzero.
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
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.memory --format=csv,noheader | tee "$OUT/device.txt"
timeout 2400 env INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
build() { # SRC BUILD_DIR LOGNAME
  cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/cmake-$3.log" 2>&1 || return 1
  cmake --build "$2" --target llama-bench llama-completion -j 16 >"$OUT/build-$3.log" 2>&1 || { grep -m 20 error "$OUT/build-$3.log"; return 1; }
}
log "build plain"
build "$L" "$WORK/build" plain || exit 1
S="$WORK/llama-skip"; rm -rf "$S"; cp -a "$L" "$S"; rm -rf "$S"/build*
python3 "$HERE/../instr/skip_cuda.py" "$S" || exit 1
log "build skip"
build "$S" "$S/build" skip || exit 1
B="$WORK/build/bin/llama-bench"; BS="$S/build/bin/llama-bench"
lb() { # BIN CFG [ENV...]
  local bin="$1" cfg="$2"; shift 2
  env "$@" "$bin" -m "$M" -ngl 999 -fa 1 $cfg -r 3 -o csv 2>>"$OUT/bench.err" | bench_ts
}
rc=0
# lb that records a failure: prints the tokens/s or FAILED
ts_of() { local v; v=$(lb "$@") || { echo FAILED; return 1; }; echo "$v"; }
"$B" -m "$M" -ngl 999 -fa 1 -p 0 -n 16 -r 1 >/dev/null 2>&1  # warm the page cache
for round in 1 2; do
  for cfg in "-p 0 -n 128" "-p 2 -n 0 -d 1024" "-p 0 -n 128 -d 16384" "-p 2048 -n 0"; do
    for arm in DEFAULT=1 GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_DISABLE_GRAPHS=1; do
      ts=$(ts_of "$B" "$cfg" "$arm") || rc=1
      echo "INKLING_CUDA_TG round=$round cfg=[$cfg] arm=$arm ts=$ts"
    done
  done
done
# greedy reference output, so a fused kernel can be checked against it
"$WORK/build/bin/llama-completion" -m "$M" -ngl 999 -fa on --temp 0 -n 128 -no-cnv --no-display-prompt \
  -p "Write a Python function that parses an ISO 8601 date and explain edge cases." >"$OUT/greedy.txt" 2>"$OUT/greedy.err" \
  || { echo "INKLING_CUDA_GREEDY FAILED"; tail -n 20 "$OUT/greedy.err"; rc=1; }
md5sum "$OUT/greedy.txt"
if command -v nsys >/dev/null 2>&1; then
  log "nsys decode profile"
  nsys profile -t cuda --cuda-graph-trace=node -o "$OUT/decode" -f true \
    "$B" -m "$M" -ngl 999 -fa 1 -p 0 -n 64 -r 1 >"$OUT/nsys.log" 2>&1 \
  && nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$OUT/kern" "$OUT/decode.nsys-rep" >>"$OUT/nsys.log" 2>&1 \
  && python3 - "$OUT"/kern*cuda_gpu_kern_sum*.csv <<'PY' || { echo "INKLING_CUDA_KERN FAILED"; tail -n 20 "$OUT/nsys.log"; rc=1; }
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(r["Total Time (ns)"]) for r in rows); n = sum(int(r["Instances"]) for r in rows)
print(f"INKLING_CUDA_KERN total_ms={tot/1e6:.1f} launches={n}")
for r in rows[:40]:
    print(f"INKLING_CUDA_KERN {float(r['Time (%)']):5.1f}% {float(r['Total Time (ns)'])/1e6:8.2f}ms n={r['Instances']:>7} avg_us={float(r['Avg (ns)'])/1e3:7.2f} {r['Name'][:150]}")
PY
else
  echo "INKLING_CUDA_KERN nsys missing"
fi
# dispatch sequence of 4 decode tokens (graphs off so each step is evaluated), and a per-pattern count
GI_TRACE=1 GGML_CUDA_DISABLE_GRAPHS=1 "$BS" -m "$M" -ngl 999 -fa 1 -p 0 -n 4 -r 1 2>"$OUT/trace.txt" >/dev/null
python3 - "$OUT/trace.txt" <<'PY'
import collections, re, sys
c = collections.Counter(); total = 0
for l in open(sys.argv[1]):
    m = re.match(r"GI_DISPATCH n=(\d+) first=([^:]+):\S* last=([^:]+):", l)
    if m:
        total += 1; c[(int(m[1]), m[2], m[3])] += 1
print(f"INKLING_CUDA_TRACE dispatches={total} (warm-up + 4 tokens + graph reserve passes)")
for (n, a, b), k in c.most_common(60):
    print(f"INKLING_CUDA_TRACE {k:6d} n={n:2d} {a} .. {b}")
PY
gzip -f "$OUT/trace.txt"
UNARY="UNARY,GLU,SCALE,SOFT_MAX"
STATE="GET_ROWS,CPY,CONCAT,SET_ROWS,CONT,REPEAT"
ELEM="MUL,ADD,SUB,RMS_NORM,L2_NORM,SQR,SUM_ROWS,CLAMP"
CONV="SSM_CONV,SSM_CONV_UPDATE"
ATTN="FLASH_ATTN_EXT,ROPE"
SMALL="$UNARY,$STATE,$ELEM,$CONV"
for cfg in "-p 0 -n 128" "-p 2 -n 0 -d 1024"; do
  for arm in "" "$UNARY" "$STATE" "$ELEM" "$CONV" "$ATTN" "$SMALL" "MUL_MAT_ID" "MUL_MAT" "$SMALL,$ATTN" "$SMALL,$ATTN,MUL_MAT" "$SMALL,$ATTN,MUL_MAT_ID"; do
    ts=$(ts_of "$BS" "$cfg" "GI_SKIP_OP=$arm") || rc=1
    echo "INKLING_CUDA_SKIP cfg=[$cfg] skip=[${arm:-none}] ts=$ts"
    ts=$(ts_of "$BS" "$cfg" "GI_SKIP_OP=$arm" GGML_CUDA_DISABLE_FUSION=1) || rc=1
    echo "INKLING_CUDA_SKIP_NOFUSE cfg=[$cfg] skip=[${arm:-none}] ts=$ts"
  done
done
log done
exit "$rc"
