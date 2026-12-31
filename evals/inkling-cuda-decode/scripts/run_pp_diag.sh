#!/usr/bin/env bash
# Where a candidate costs prefill: pp2048 at several ubatch sizes, candidate on/off in alternating pairs,
# and an nsys kernel table of pp2048 per arm.  AB_OFF="NAME=1" turns the candidate off.
# Exits nonzero when a timed run (ts=FAILED) or a profile fails.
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
OFF="${AB_OFF:?AB_OFF=NAME=1 is required}"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
cmake -S "$L" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$WORK/build" --target llama-bench -j 16 >"$OUT/build.log" 2>&1 || { grep -m 20 error "$OUT/build.log"; exit 1; }
B="$WORK/build/bin/llama-bench"
lb() { local cfg="$1"; shift; env "$@" "$B" -m "$M" -ngl 999 -fa 1 $cfg -r 3 -o csv 2>>"$OUT/bench.err" | bench_ts; }
rc=0
"$B" -m "$M" -ngl 999 -fa 1 -p 512 -n 0 -r 1 >/dev/null 2>&1
for ub in 64 128 256 512 1024; do
  for r in 1 2 3; do
    if (( r % 2 )); then order="on off"; else order="off on"; fi
    for arm in $order; do
      if [[ $arm == on ]]; then e=DEFAULT=1; else e="$OFF"; fi
      ts=$(lb "-p 2048 -n 0 -ub $ub -b 2048" $e) || { ts=FAILED; rc=1; }
      echo "INKLING_CUDA_AB cfg=[-p 2048 -ub $ub] round=$r arm=$arm ts=$ts"
    done
  done
done
if command -v nsys >/dev/null 2>&1; then
  for arm in on off; do
    if [[ $arm == on ]]; then e=DEFAULT=1; else e="$OFF"; fi
    env $e nsys profile -t cuda -o "$OUT/pp-$arm" -f true "$B" -m "$M" -ngl 999 -fa 1 -p 2048 -n 0 -r 1 >"$OUT/nsys-$arm.log" 2>&1 \
    && nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$OUT/pp-$arm" "$OUT/pp-$arm.nsys-rep" >>"$OUT/nsys-$arm.log" 2>&1 \
    || { echo "INKLING_CUDA_PPKERN FAILED arm=$arm"; tail -n 20 "$OUT/nsys-$arm.log"; rc=1; }
  done
  python3 - "$OUT" <<'PY' || { echo "INKLING_CUDA_PPKERN FAILED"; rc=1; }
import csv, glob, sys
def load(arm):
    f = glob.glob(f"{sys.argv[1]}/pp-{arm}*cuda_gpu_kern_sum*.csv")[0]
    return {r["Name"][:110]: (float(r["Total Time (ns)"]) / 1e6, int(r["Instances"])) for r in csv.DictReader(open(f))}
on, off = load("on"), load("off")
print(f"INKLING_CUDA_PPKERN total_ms on={sum(v[0] for v in on.values()):.1f} off={sum(v[0] for v in off.values()):.1f}")
keys = sorted(set(on) | set(off), key=lambda k: -abs(on.get(k, (0, 0))[0] - off.get(k, (0, 0))[0]))
for k in keys[:15]:
    a, b = on.get(k, (0, 0)), off.get(k, (0, 0))
    print(f"INKLING_CUDA_PPKERN d={a[0]-b[0]:+7.2f}ms on={a[0]:8.2f}/{a[1]} off={b[0]:8.2f}/{b[1]} {k}")
PY
fi
log done
exit "$rc"
