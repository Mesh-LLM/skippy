#!/usr/bin/env bash
# Stage the pinned Inkling 2 Mini GGUF on local disk (Linux), verified by sha256. Local disk only:
# the lab NAS corrupts large writes. INKLING_QUANT=UD-Q4_K_M (default) or IQ4_NL.
set -uo pipefail
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
mkdir -p "$MODELS"
stage() { # URL FILE SHA
  local url="$1" f="$2" sha="$3" n=0
  [[ -f "$MODELS/$f.ok" ]] && return 0
  until curl -fsSL --speed-limit 102400 --speed-time 60 -C - "$url" -o "$MODELS/$f.partial"; do
    n=$((n + 1)); [[ $n -ge 100 ]] && return 1; sleep 5
  done
  mv "$MODELS/$f.partial" "$MODELS/$f"
  if echo "$sha  $MODELS/$f" | sha256sum -c -; then touch "$MODELS/$f.ok"; return 0; fi
  rm -f "$MODELS/$f"; return 1
}
if [[ "${INKLING_QUANT:-UD-Q4_K_M}" == IQ4_NL ]]; then
  stage "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-IQ4_NL.gguf" \
    Inkling-2-Mini-IQ4_NL.gguf cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4
else
  stage "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_M.gguf" \
    Inkling-2-Mini-UD-Q4_K_M.gguf 78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae
fi
