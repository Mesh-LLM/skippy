#!/usr/bin/env bash
# DFlash2 step breakdown on a DGX Spark with llama-spec-bench: draft, verify and repair time per window,
# for speculative windows SPEC_WINDOWS (default "4 8"), on the public vLLM Spark recipe's three prompts.
# Every window runs; the job exits nonzero when any of them fails.
set +e
set -uo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SR="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-/tmp/inkling-cuda-out}"; mkdir -p "$OUT"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
M="$MODELS/Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}.gguf"; D="$MODELS/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
timeout 2400 env INKLING_MODEL_DIR="$MODELS" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh" || { log "model staging failed"; exit 1; }
log "build"
(cd "$SR" && just build backend=cuda cuda_arch=121) >"$OUT/just-build.log" 2>&1 || { grep -m 20 error "$OUT/just-build.log"; exit 1; }
(cd "$SR" && cargo build --locked -p llama-spec-bench) >"$OUT/specbench-build.log" 2>&1 || { grep -m 20 error "$OUT/specbench-build.log"; exit 1; }
export SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR="$SR/target/debug/native-runtimes"
P1="Write a self-contained Python 3 example of a bounded least-recently-used cache using OrderedDict, with typed methods and a full demonstration. Explain edge cases after the code."
P2="Write a long scene about two coworkers restoring a 1980s synthesizer on a rainy afternoon. Use believable dialogue and concrete descriptions; write at least 350 words."
P3="Explain how to derive the variance of a sum of dependent random variables. Include a worked example for three variables and discuss both positive and negative covariance."
rc=0
for w in ${SPEC_WINDOWS:-4 8}; do
  log "window $w"
  "$SR/target/debug/llama-spec-bench" --target-model-path "$M" --draft-model-path "$D" --dflash --n-gpu-layers 999 \
    --prompt "$P1" --prompt "$P2" --prompt "$P3" --max-new-tokens 160 --speculative-window "$w" --allow-mismatch \
    --json-out "$OUT/specbench-w$w.json" >"$OUT/specbench-w$w.out" 2>"$OUT/specbench-w$w.err"; src=$?
  [[ $src == 0 ]] || rc=1
  echo "INKLING_CUDA_SPEC window=$w rc=$src"
  sed -n '/speculative pair benchmark/,$p' "$OUT/specbench-w$w.err" | sed "s/^/INKLING_CUDA_SPEC w=$w | /" | head -n 40
done
log done
exit "$rc"
