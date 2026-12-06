#!/usr/bin/env bash
# Stage the pinned Qwen4-35B-A3B UD-Q4_K_M shards into $QWEN4_MODEL_DIR as real files
# (Skippy refuses symlinked GGUFs): hard-link a verified copy from an earlier run on this
# volume, else download, then verify sha256. Idempotent. Written for bash 3.2.
set -uo pipefail
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
REV=baa46a43ed24a6d0a8f058087cab2cae7f4e84cd
URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV/UD-Q4_K_M"
mkdir -p "$MODELS"
stage() {
  local f="$1" sha="$2" src
  [[ -L "$MODELS/$f" ]] && rm -f "$MODELS/$f" "$MODELS/$f.ok"
  [[ -f "$MODELS/$f.ok" ]] && return 0
  for src in /Users/Shared/pi-eval/models /Users/Shared/spec-trial/models; do
    if [[ -f "$src/$f.ok" && ! -e "$MODELS/$f" ]]; then ln "$src/$f" "$MODELS/$f" && echo "hard-linked $f from $src" && break; fi
  done
  if [[ ! -e "$MODELS/$f" ]]; then
    curl -fsSL --retry 5 -C - "$URL/$f" -o "$MODELS/$f.partial" && mv "$MODELS/$f.partial" "$MODELS/$f" || return 1
  fi
  echo "$sha  $MODELS/$f" | shasum -a 256 -c - && touch "$MODELS/$f.ok"
}
stage Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76 || exit 1
stage Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 || exit 1
