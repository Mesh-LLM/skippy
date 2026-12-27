#!/usr/bin/env bash
# Nsight Compute counters of the expert mat-vec kernels in a verify-sized batch (llama-bench -p ROWS at 1K context).
#   NCU_ROWS="8 4"   batch sizes; NCU_ARMS="DEFAULT=1;GGML_CUDA_MMQ_FEW_NVFP4_OFF=1" ';'-separated environments
#   NCU_KERNELS      kernel-name regex (default the MMVQ MoE and few-row MMQ kernels)
# Writes ncu-<arm>-<rows>.csv (raw metrics, one row per kernel launch) and prints INKLING_NCU summaries.
# Exits nonzero when an arm fails or records no kernels, and stops at once when the driver denies the counters to
# this user (ERR_NVGPUCTRPERM): see .agents/skills/gpu-counters/SKILL.md.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"
L="$LLAMA_WORKDIR"; WORK="${INKLING_WORK:-$PWD/inkling-work}"; mkdir -p "$WORK"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -n 1)
[ -x "$NCU" ] || { echo "INKLING_NCU ncu missing"; exit 1; }
"$NCU" --version | tail -n 1
timeout 2400 env INKLING_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
S="$WORK/llama-ncu"; rm -rf "$S"; cp -a "$L" "$S"; rm -rf "$S"/build*
log "build"
cmake -S "$S" -B "$S/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_CUDA_FLAGS=-lineinfo \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$S/build" --target llama-bench -j 16 >"$OUT/build.log" 2>&1 || { grep -m 20 error "$OUT/build.log"; exit 1; }
B="$S/build/bin/llama-bench"
MET="gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,lts__t_bytes.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,smsp__average_warp_latency_issue_stalled_long_scoreboard.ratio,smsp__average_warp_latency_issue_stalled_lg_throttle.ratio,smsp__average_warp_latency_issue_stalled_math_pipe_throttle.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__block_size,launch__registers_per_thread"
IFS=';' read -ra ARMS <<< "${NCU_ARMS:-DEFAULT=1;GGML_CUDA_MMQ_FEW_NVFP4_OFF=1}"
rc=0
for rows in ${NCU_ROWS:-8 4}; do
  for i in "${!ARMS[@]}"; do
    e="${ARMS[$i]}"; f="$OUT/ncu-$i-$rows.csv"
    log "ncu arm=$i [$e] rows=$rows"
    env $e GGML_CUDA_DISABLE_GRAPHS=1 timeout 1800 "$NCU" --kernel-name "regex:${NCU_KERNELS:-mul_mat_vec_q_moe|mul_mat_q_few}" \
      --launch-count 240 --metrics "$MET" --csv --page raw \
      "$B" -m "$M" -ngl 999 -fa 1 -p "$rows" -n 0 -d 1024 -r 1 >"$f" 2>"$OUT/ncu-$i-$rows.err"; nrc=$?
    echo "INKLING_NCU_RC arm=$i rows=$rows rc=$nrc lines=$(wc -l < "$f")"; grep -m 3 -iE 'ERR_NVGPUCTRPERM|error' "$OUT/ncu-$i-$rows.err"
    if grep -q ERR_NVGPUCTRPERM "$f" "$OUT/ncu-$i-$rows.err"; then
      echo "INKLING_NCU counters denied to $(id -un): the driver restricts them to admin users (RmProfilingAdminOnly=1)"; exit 1
    fi
    [[ $nrc == 0 ]] || rc=1
    python3 - "$f" "$i" "$rows" <<'PY'
import csv, sys, collections
f, arm, rows = sys.argv[1:4]
lines = [l for l in open(f) if l.startswith('"')]
if len(lines) < 3: print(f"INKLING_NCU arm={arm} rows={rows} no data"); sys.exit(1)
r = list(csv.DictReader(lines)); r = [x for x in r[1:] if x.get("Kernel Name")]  # row 0 holds units
def v(x, k):
    try: return float(x[k].replace(",", ""))
    except Exception: return 0.0
g = collections.defaultdict(list)
for x in r: g[(x["Kernel Name"][:60], x.get("launch__grid_size"))].append(x)
for (k, grid), xs in sorted(g.items(), key=lambda kv: -sum(v(x, "gpu__time_duration.sum") for x in kv[1])):
    n = len(xs); t = sum(v(x, "gpu__time_duration.sum") for x in xs) / n
    by = sum(v(x, "dram__bytes_read.sum") for x in xs) / n; l2 = sum(v(x, "lts__t_bytes.sum") for x in xs) / n
    m = lambda key: sum(v(x, key) for x in xs) / n
    print(f"INKLING_NCU arm={arm} rows={rows} n={n} grid={grid} block={xs[0].get('launch__block_size')} regs={xs[0].get('launch__registers_per_thread')} "
          f"us={t/1000:.1f} dramMB={by/1e6:.2f} GBs={by/t:.0f} dram%={m('dram__throughput.avg.pct_of_peak_sustained_elapsed'):.0f} "
          f"l2hit={m('lts__t_sector_hit_rate.pct'):.0f} l2MB={l2/1e6:.2f} sm%={m('sm__throughput.avg.pct_of_peak_sustained_elapsed'):.0f} "
          f"issue%={m('smsp__issue_active.avg.pct_of_peak_sustained_active'):.0f} warps%={m('sm__warps_active.avg.pct_of_peak_sustained_active'):.0f} "
          f"stall_lsb={m('smsp__average_warp_latency_issue_stalled_long_scoreboard.ratio'):.1f} stall_lg={m('smsp__average_warp_latency_issue_stalled_lg_throttle.ratio'):.1f} "
          f"stall_math={m('smsp__average_warp_latency_issue_stalled_math_pipe_throttle.ratio'):.1f} k={k}")
PY
    [[ $? == 0 ]] || rc=1
  done
done
exit "$rc"
