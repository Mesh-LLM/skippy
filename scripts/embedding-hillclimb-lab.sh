#!/usr/bin/env bash
# Compare pinned Skippy embedding runtimes on an otherwise idle Metal host.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The lab runner's nested workspace path can exceed sccache's Unix socket
# limit. Keep both native and Cargo compilation independent of that socket.
export LLAMA_STAGE_USE_SCCACHE=0
export RUSTC_WRAPPER=
work_dir="${TMPDIR:-/tmp}/skippy-embedding-hillclimb-${JIANYANG_RUN_ID:-local}"
mkdir -p "$work_dir"
control_dir="${SKIPPY_HILLCLIMB_CONTROL_DIR:-$work_dir/control}"
runtime_dir="$work_dir/runtimes"
mkdir -p "$runtime_dir"

progress() {
    printf '%s%% %s\n' "$1" "$2" > "${JIANYANG_PROGRESS_PATH:-/dev/null}"
    printf 'PROGRESS %s%% %s\n' "$1" "$2"
}

cleanup() {
    for pid in ${server_pids:-}; do
        kill "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT

progress 2 'preparing pinned inputs'
if [[ -n "${SKIPPY_HILLCLIMB_PASSAGES_PATH:-}" ]]; then
    cp "$SKIPPY_HILLCLIMB_PASSAGES_PATH" "$work_dir/passages.json"
else
    printf '%s' "${SKIPPY_HILLCLIMB_PASSAGES_GZIP_BASE64:?missing passages}" \
        | base64 -D | gzip -dc > "$work_dir/passages.json"
fi
printf '%s  %s\n' \
    'c2af922b7f3b90dd5418e6d8f964e46c41dbca57586938f168a4b5e45be7fa1f' \
    "$work_dir/passages.json" | shasum -a 256 -c -
model="${SKIPPY_HILLCLIMB_MODEL_PATH:-$work_dir/granite-embedding-small-english-r2.Q4_K_M.gguf}"
if [[ -z "${SKIPPY_HILLCLIMB_MODEL_PATH:-}" ]]; then
    curl --fail --location --retry 3 --silent --show-error \
        'https://huggingface.co/generalinference/granite-embedding-small-english-r2-GGUF/resolve/af326a10e703ae0527b45f12629548d472eaf4bd/granite-embedding-small-english-r2.Q4_K_M.gguf' \
        --output "$model"
fi
printf '%s  %s\n' \
    '9e77bd613a94f8ff76c489320eb617a1375853bda1880cebbfb618a9fc47d644' \
    "$model" | shasum -a 256 -c -

progress 15 'building pinned control native runtime'
if [[ ! -d "$control_dir/.git" && ! -f "$control_dir/.git" ]]; then
    git -C "$repo_dir" worktree add --detach "$control_dir" \
        8c927089b5f822ceeb142c0e9a1f26d9efca3fea
fi
[[ "$(git -C "$control_dir" rev-parse HEAD)" == \
    8c927089b5f822ceeb142c0e9a1f26d9efca3fea ]]
for variant in control candidate; do
    if [[ "$variant" == control ]]; then
        source_dir="$control_dir"
    else
        source_dir="$repo_dir"
    fi
    cd "$source_dir"
    LLAMA_STAGE_BACKEND=metal LLAMA_STAGE_LINK_MODE=dynamic \
        SKIPPY_SPEECH_RECOGNITION=OFF just llama-build
    SKIPPY_NATIVE_RUNTIME_ARCHIVE=0 scripts/package-native-runtime.sh \
        --backend metal --no-model-package-tool --out "$runtime_dir/$variant"
    progress "$([[ "$variant" == control ]] && echo 40 || echo 65)" \
        "built $variant native runtime"
done

cd "$repo_dir"
just skippy-cli-build
binary="$repo_dir/target/debug/skippy"
progress 75 'starting isolated Metal servers'
server_pids=''
for variant in control candidate serial; do
    case "$variant" in
        control) port=19411; bundle=control ;;
        candidate) port=19412; bundle=candidate ;;
        serial) port=19413; bundle=candidate ;;
    esac
    if [[ "$variant" == serial ]]; then
        SKIPPY_EMBEDDING_SERIAL_DIAGNOSTIC=1 \
        SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR="$runtime_dir/$bundle" \
            "$binary" serve --model-path "$model" --model-id granite-embedding \
            --bind-addr "127.0.0.1:$port" --ctx-size 8192 --batch-size 2048 \
            --microbatch-size 2048 --n-gpu-layers -1 \
            --generation-concurrency 4 > "$work_dir/$variant.log" 2>&1 &
    else
        SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR="$runtime_dir/$bundle" \
            "$binary" serve --model-path "$model" --model-id granite-embedding \
            --bind-addr "127.0.0.1:$port" --ctx-size 8192 --batch-size 2048 \
            --microbatch-size 2048 --n-gpu-layers -1 \
            --generation-concurrency 4 > "$work_dir/$variant.log" 2>&1 &
    fi
    pid=$!
    server_pids="$server_pids $pid"
    printf '%s\n' "$pid" > "$work_dir/$variant.pid"
    ready=0
    for _ in $(seq 1 120); do
        if curl --fail --silent "http://127.0.0.1:$port/v1/models" >/dev/null; then
            ready=1
            break
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 2
    done
    if [[ "$ready" != 1 ]]; then
        tail -60 "$work_dir/$variant.log"
        exit 1
    fi
done

progress 85 'comparing reset and packed paths'
python3 scripts/embedding-hillclimb.py compare \
    --passages "$work_dir/passages.json" --model granite-embedding \
    --control http://127.0.0.1:19411 --candidate http://127.0.0.1:19412 \
    --control-pid "$(cat "$work_dir/control.pid")" \
    --candidate-pid "$(cat "$work_dir/candidate.pid")" \
    --control-log "$work_dir/control.log" --candidate-log "$work_dir/candidate.log" \
    --output "$work_dir/reset.json"

parity_status=strict
if ! python3 scripts/embedding-hillclimb.py compare \
    --passages "$work_dir/passages.json" --model granite-embedding \
    --control http://127.0.0.1:19413 --candidate http://127.0.0.1:19412 \
    --control-mode serial --candidate-mode packed \
    --control-pid "$(cat "$work_dir/serial.pid")" \
    --candidate-pid "$(cat "$work_dir/candidate.pid")" \
    --control-log "$work_dir/serial.log" --candidate-log "$work_dir/candidate.log" \
    --output "$work_dir/batching.json"; then
    parity_status=failed_strict
    python3 scripts/embedding-hillclimb.py compare \
        --passages "$work_dir/passages.json" --model granite-embedding \
        --control http://127.0.0.1:19413 --candidate http://127.0.0.1:19412 \
        --control-mode serial --candidate-mode packed --tolerance 0.03 \
        --control-pid "$(cat "$work_dir/serial.pid")" \
        --candidate-pid "$(cat "$work_dir/candidate.pid")" \
        --control-log "$work_dir/serial.log" --candidate-log "$work_dir/candidate.log" \
        --output "$work_dir/batching.json"
fi
printf '%s\n' "$parity_status" > "$work_dir/batching-parity-status.txt"

if [[ -n "${JIANYANG_ARTIFACT_DIR:-}" ]]; then
    cp "$work_dir"/{reset,batching}.json "$work_dir/batching-parity-status.txt" \
        "$work_dir"/{control,candidate,serial}.log "$JIANYANG_ARTIFACT_DIR/"
fi
progress 100 'Metal comparison complete'
