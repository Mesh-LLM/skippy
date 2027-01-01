#!/usr/bin/env bash
# Stage the pinned Inkling 2 Mini GGUF on local disk (Linux), verified by sha256. Takes it from a
# lab Hugging Face store when one has it (read, then checked), else downloads it with visible
# progress and per-attempt timeouts. Local disk only: the lab NAS corrupts large writes.
# INKLING_QUANT=UD-Q4_K_M (default) or IQ4_NL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
mkdir -p "$MODELS"
log() { printf '[%s] stage: %s\n' "$(date -u +%H:%M:%S)" "$*"; }
# The lab model store (NFS, mounted by Fleet). Verified downloads are published to
# $STORE/gi-models/<repo>/<rev>/<file> so the next machine copies them over the LAN instead of downloading.
# Writes to the store have corrupted large files before, so a copy is written under a temporary name, read back
# past the page cache (O_DIRECT) and checked against the pinned sha256, and only then renamed into place.
# INKLING_STORE_PUBLISH=0 turns publishing off. Publishing is best effort unless INKLING_STORE_STRICT=1
# (run_publish.sh): then an entry already in the store is read back and replaced when it does not match, and
# a file that could not be published fails the run.
STORE="${INKLING_STORE:-/mnt/model-store}"
STRICT="${INKLING_STORE_STRICT:-0}"
direct_sha() { dd if="$1" iflag=direct bs=16M status=none | sha256sum | cut -d' ' -f1; }
sha_ok() { echo "$2  $1" | sha256sum -c - >/dev/null 2>&1; } # FILE SHA
not_published() { log "$1"; [[ "$STRICT" == 1 ]] && return 1; return 0; }
publish() { # REPO REV FILE SHA LOCAL_PATH [REPLACE]: REPLACE=1 when the store entry is known to be bad
  local repo="$1" rev="$2" f="$3" sha="$4" src="$5" replace="${6:-0}"
  [[ "${INKLING_STORE_PUBLISH:-1}" == 1 ]] || return 0
  local dir="$STORE/gi-models/$repo/$rev"
  if [[ -f "$dir/$f" && "$replace" != 1 ]]; then
    [[ "$STRICT" == 1 ]] || { log "$f already in the store"; return 0; }
    [[ "$(direct_sha "$dir/$f")" == "$sha" ]] && { log "$f in the store, read back and verified"; return 0; }
    log "store copy of $f does not match $sha: replacing it"
  fi
  mkdir -p "$dir" 2>/dev/null || { not_published "store not writable ($dir), not publishing"; return; }
  local tmp got
  tmp="$dir/.$f.$(hostname).$$.partial"
  log "publishing $f to $dir"
  cp "$src" "$tmp" || { rm -f "$tmp"; not_published "copy of $f to the store failed"; return; }
  sync
  got=$(direct_sha "$tmp")
  if [[ "$got" != "$sha" ]]; then
    rm -f "$tmp"; not_published "store copy of $f read back as $got, expected $sha: deleted it"; return
  fi
  # the copy is verified, so it replaces whatever is at the name, including an entry that failed its check
  mv -f "$tmp" "$dir/$f" || { rm -f "$tmp"; not_published "could not rename $f into the store"; return; }
  log "published $dir/$f"
}
# commit a verified temporary file as the staged model, then its readiness record
commit() { mv -f "$1" "$MODELS/$2" && marker_write "$MODELS/$2" "$3"; } # TMP FILE SHA
stage_unlocked() { # REPO REV FILE SHA
  local repo="$1" rev="$2" f="$3" sha="$4" n=0 src cand bad_store=0 tmp="$MODELS/.$3.$$.partial"
  if marker_valid "$MODELS/$f" "$sha"; then
    log "$f already staged"; publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f"; return
  fi
  rm -f "$MODELS/$f.ok"
  # a file without a valid record (an older kit, or one renamed over the checked one): check it once
  if [[ -f "$MODELS/$f" ]]; then
    log "checking the local $f"
    if sha_ok "$MODELS/$f" "$sha"; then
      marker_write "$MODELS/$f" "$sha"; publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f"; return
    fi
    log "local $f does not match $sha: staging it again"; rm -f "$MODELS/$f"
  fi
  if [[ -f "$STORE/gi-models/$repo/$rev/$f" ]]; then
    cand="$STORE/gi-models/$repo/$rev/$f"
    log "copying from the store: $cand"
    if cp "$cand" "$tmp" && sha_ok "$tmp" "$sha"; then
      commit "$tmp" "$f" "$sha" && { log "$f from the store"; return 0; }
    fi
    log "store copy of $f failed its sha256, ignoring it"; rm -f "$tmp"; bad_store=1
  fi
  for src in /mnt/model-store/huggingface/hub /mnt/*/huggingface/hub "$HOME/.cache/huggingface/hub"; do
    for cand in "$src"/models--${repo//\//--}/snapshots/*/"$f"; do
      [[ -e "$cand" ]] || continue
      log "checking $cand"
      if sha_ok "$cand" "$sha"; then
        log "copying from $cand"
        if cp "$cand" "$tmp" && sha_ok "$tmp" "$sha" && commit "$tmp" "$f" "$sha"; then
          publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f" "$bad_store"; return
        fi
        rm -f "$tmp"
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
      if curl -fsS --connect-timeout 10 -o "$tmp" "$INKLING_MIRROR/$f"; then
        if sha_ok "$tmp" "$sha" && commit "$tmp" "$f" "$sha"; then
          log "$f from mirror $INKLING_MIRROR"; publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f" "$bad_store"; return
        fi
        log "mirror copy of $f failed its sha256"; rm -f "$tmp"; break
      fi
      log "mirror $INKLING_MIRROR not reachable yet ($t/60)"; sleep 30
    done
  fi
  local url="https://huggingface.co/$repo/resolve/$rev/$f" part="$MODELS/$f.partial"
  log "downloading $url"
  # resumable: a later run continues $f.partial (stage holds this file's lock, so no other job writes it)
  until curl -fSL --connect-timeout 30 --speed-limit 1048576 --speed-time 60 --progress-bar -C - "$url" -o "$part" 2> >(tr '\r' '\n' | awk 'NR % 400 == 0' >&2); do
    n=$((n + 1)); log "attempt $n stopped at $(stat -c %s "$part" 2>/dev/null || echo 0) bytes"
    [[ $n -ge 30 ]] && return 1; sleep 5
  done
  if sha_ok "$part" "$sha" && commit "$part" "$f" "$sha"; then
    publish "$repo" "$rev" "$f" "$sha" "$MODELS/$f" "$bad_store"; return
  fi
  log "download of $f does not match $sha"; rm -f "$part"; return 1
}
# One job at a time per file on this machine (flock, where available), so overlapping jobs sharing the model
# directory never write or rename the same file while another one checks it.
stage() { # REPO REV FILE SHA
  local rc
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$MODELS/.$3.lock" && flock 9 || { log "could not lock $3"; return 1; }
  fi
  stage_unlocked "$@"; rc=$?
  exec 9>&-
  return $rc
}
if [[ "${INKLING_QUANT:-UD-Q4_K_M}" == NVFP4 ]]; then
  # ggml-org: as UD-Q4_K_M but the gate/up experts of layers 20-23 are Q8_0 (native MXFP8) instead of Q5_K
  stage ggml-org/Inkling-2-Mini-GGUF 0bdc580634ceac4c4d921f452777bf44228de9af Inkling-2-Mini-NVFP4.gguf \
    d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37 || exit 1
elif [[ "${INKLING_QUANT:-UD-Q4_K_M}" == IQ4_NL ]]; then
  stage ggml-org/Inkling-2-Mini-GGUF 0bdc580634ceac4c4d921f452777bf44228de9af Inkling-2-Mini-IQ4_NL.gguf \
    cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4 || exit 1
else
  stage unsloth/Inkling-2-Mini-GGUF 8078d149286eec7193795413b9e0643da6d11fa1 Inkling-2-Mini-UD-Q4_K_M.gguf \
    78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae || exit 1
fi
if [[ "${INKLING_STAGE_DRAFT:-0}" == 1 ]]; then
  stage maternion/Inkling-2-Mini-DFlash2-GGUF 376876d5c1a89df5d7987fa0c2bcbf125e920f3d Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf \
    fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168 || exit 1
fi
exit 0
