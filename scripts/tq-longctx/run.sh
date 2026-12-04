#!/usr/bin/env bash
# Paired F16 vs Turbo4 decode benchmark at several context depths.
# Each depth is measured on both arms in alternating order so thermal drift
# does not favour either arm.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="$ROOT/target/release/skippy"
MODEL="$HOME/.cache/turboquant-metal-models/Qwen3-8B-Q4_K_M.gguf"
BUNDLE="$ROOT/dist/native-runtimes/skippy-native-runtime-darwin-aarch64-metal"
OUT="${1:-/tmp/tq-longctx-bench}"
mkdir -p "$OUT"

start_server() {
  local port="$1" ctx="$2" ktype="$3" vtype="$4"
  "$BIN" serve --model-path "$MODEL" --bind-addr "127.0.0.1:$port" \
    --ctx-size "$ctx" --n-gpu-layers -1 --flash-attention enabled \
    --kv-cache-offload --kv-cache-type-k "$ktype" --kv-cache-type-v "$vtype" \
    --prefix-cache off --runtime-bundle "$BUNDLE" \
    > "$OUT/server-$port.log" 2>&1 &
  echo $!
}

wait_ready() {
  local port="$1" pid="$2"
  for _ in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "server on $port died" >&2
      tail -20 "$OUT/server-$port.log" >&2
      return 1
    fi
    sleep 1
  done
  echo "server on $port did not become ready" >&2
  return 1
}

run_arm() {
  local ctx="$1" prompt_tokens="$2" arm="$3" port="$4" ktype="$5" vtype="$6"
  local pid
  pid=$(start_server "$port" "$ctx" "$ktype" "$vtype")
  wait_ready "$port" "$pid"
  python3 "$ROOT/scripts/tq-longctx/bench.py" \
    --port "$port" --prompt-tokens "$prompt_tokens" --max-tokens 128 \
    --reps 3 --out "$OUT/$arm-$ctx.json" | sed "s/^/$arm ctx=$ctx /"
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  sleep 3
}

read -r -a depths <<< "${DEPTHS:-2048 4096 8192}"
for d in "${depths[@]}"; do
  prompt=$((d - 256))
  port=$((19000 + d / 1000))
  # Alternate arm order per depth to cancel ordering effects.
  if (( d % 8192 == 0 )); then
    run_arm "$d" "$prompt" f16 "$port" q8_0 f16
    run_arm "$d" "$prompt" turbo4 "$port" q8_0 turbo4
  else
    run_arm "$d" "$prompt" turbo4 "$port" q8_0 turbo4
    run_arm "$d" "$prompt" f16 "$port" q8_0 f16
  fi
done

python3 "$ROOT/scripts/tq-longctx/compare.py" --dir "$OUT"
