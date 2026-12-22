#!/usr/bin/env bash
# Stage the pinned Inkling 2 Mini GGUF on local disk (Linux), verified by sha256. Takes it from a
# lab Hugging Face store when one has it (read, then checked), else downloads it with visible
# progress and per-attempt timeouts. Local disk only: the lab NAS corrupts large writes.
# INKLING_QUANT=UD-Q4_K_M (default) or IQ4_NL.
set -uo pipefail
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
mkdir -p "$MODELS"
log() { printf '[%s] stage: %s\n' "$(date -u +%H:%M:%S)" "$*"; }
# The lab model store (NFS, mounted by Fleet). Verified downloads are published to
# $STORE/gi-models/<repo>/<rev>/<file> so the next machine copies them over the LAN instead of downloading.
# Writes to the store have corrupted large files before, so a copy is written under a temporary name, read back
# past the page cache (O_DIRECT) and checked against the pinned sha256, and only then renamed into place.
# INKLING_STORE_PUBLISH=0 turns publishing off.
STORE="${INKLING_STORE:-/mnt/model-store}"
publish() { # REPO REV FILE SHA LOCAL_PATH
  local repo="$1" rev="$2" f="$3" sha="$4" src="$5"
  [[ "${INKLING_STORE_PUBLISH:-1}" == 1 ]] || return 0
  local dir="$STORE/gi-models/$repo/$rev"
  [[ -f "$dir/$f" ]] && { log "$f already in the store"; return 0; }
  mkdir -p "$dir" 2>/dev/null || { log "store not writable ($dir), not publishing"; return 0; }
  local tmp="$dir/.$f.$(hostname).$$.partial"
  log "publishing $f to $dir"
  if ! cp "$src" "$tmp"; then log "copy to the store failed"; rm -f "$tmp"; return 0; fi
  sync
  local got
  got=$(dd if="$tmp" iflag=direct bs=16M status=none | sha256sum | cut -d' ' -f1)
  if [[ "$got" != "$sha" ]]; then
    log "store copy of $f read back as $got, expected $sha: deleting it"; rm -f "$tmp"; return 0
  fi
  mv -n "$tmp" "$dir/$f" && log "published $dir/$f"
  rm -f "$tmp"
}
stage() { # REPO REV FILE SHA
  local repo="$1" rev="$2" f="$3" sha="$4" n=0 src
  [[ -f "$MODELS/$f.ok" ]] && { log "$f already staged"; publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f"; return 0; }
  if [[ -f "$STORE/gi-models/$repo/$rev/$f" ]]; then
    local cand="$STORE/gi-models/$repo/$rev/$f"
    log "copying from the store: $cand"
    if cp "$cand" "$MODELS/$f.partial" && echo "$sha  $MODELS/$f.partial" | sha256sum -c - >/dev/null 2>&1; then
      mv "$MODELS/$f.partial" "$MODELS/$f"; touch "$MODELS/$f.ok"; log "$f from the store"; return 0
    fi
    log "store copy of $f failed its sha256, ignoring it"; rm -f "$MODELS/$f.partial"
  fi
  for src in /mnt/model-store/huggingface/hub /mnt/*/huggingface/hub "$HOME/.cache/huggingface/hub"; do
    for cand in "$src"/models--${repo//\//--}/snapshots/*/"$f"; do
      [[ -e "$cand" ]] || continue
      log "checking $cand"
      if echo "$sha  $cand" | sha256sum -c - >/dev/null 2>&1; then
        log "copying from $cand"; cp "$cand" "$MODELS/$f.partial" && mv "$MODELS/$f.partial" "$MODELS/$f"
        if echo "$sha  $MODELS/$f" | sha256sum -c -; then touch "$MODELS/$f.ok"; return 0; fi
        rm -f "$MODELS/$f"
      else
        log "sha256 mismatch in $cand, skipping"
      fi
    done
  done
  # a lab machine that already has the file can serve it over the LAN (INKLING_MIRROR=http://host:port, see
  # run_mirror.sh); the copy is used only if its sha256 matches
  if [[ -n "${INKLING_MIRROR:-}" ]]; then
    local t
    for t in $(seq 1 60); do
      if curl -fsS --connect-timeout 10 -o "$MODELS/$f.mirror" "$INKLING_MIRROR/$f"; then
        if echo "$sha  $MODELS/$f.mirror" | sha256sum -c - >/dev/null 2>&1; then
          mv "$MODELS/$f.mirror" "$MODELS/$f"; touch "$MODELS/$f.ok"; log "$f from mirror $INKLING_MIRROR"
          publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f"; return 0
        fi
        log "mirror copy of $f failed its sha256"; rm -f "$MODELS/$f.mirror"; break
      fi
      log "mirror $INKLING_MIRROR not reachable yet ($t/60)"; sleep 30
    done
  fi
  local url="https://huggingface.co/$repo/resolve/$rev/$f"
  log "downloading $url"
  until curl -fSL --connect-timeout 30 --speed-limit 1048576 --speed-time 60 --progress-bar -C - "$url" -o "$MODELS/$f.partial" 2> >(tr '\r' '\n' | awk 'NR % 400 == 0' >&2); do
    n=$((n + 1)); log "attempt $n stopped at $(stat -c %s "$MODELS/$f.partial" 2>/dev/null || echo 0) bytes"
    [[ $n -ge 30 ]] && return 1; sleep 5
  done
  mv "$MODELS/$f.partial" "$MODELS/$f"
  if echo "$sha  $MODELS/$f" | sha256sum -c -; then touch "$MODELS/$f.ok"; publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f"; return 0; fi
  rm -f "$MODELS/$f"; return 1
}
if [[ "${INKLING_QUANT:-UD-Q4_K_M}" == NVFP4 ]]; then
  # ggml-org: as UD-Q4_K_M but the gate/up experts of layers 20-23 are Q8_0 (native MXFP8) instead of Q5_K
  stage ggml-org/Inkling-2-Mini-GGUF 0bdc580634ceac4c4d921f452777bf44228de9af Inkling-2-Mini-NVFP4.gguf \
    d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37
elif [[ "${INKLING_QUANT:-UD-Q4_K_M}" == IQ4_NL ]]; then
  stage ggml-org/Inkling-2-Mini-GGUF 0bdc580634ceac4c4d921f452777bf44228de9af Inkling-2-Mini-IQ4_NL.gguf \
    cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4
else
  stage unsloth/Inkling-2-Mini-GGUF 8078d149286eec7193795413b9e0643da6d11fa1 Inkling-2-Mini-UD-Q4_K_M.gguf \
    78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae
fi
if [[ "${INKLING_STAGE_DRAFT:-0}" == 1 ]]; then
  stage maternion/Inkling-2-Mini-DFlash2-GGUF 376876d5c1a89df5d7987fa0c2bcbf125e920f3d Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf \
    fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168
fi
