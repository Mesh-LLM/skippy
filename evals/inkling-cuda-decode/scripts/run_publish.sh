#!/usr/bin/env bash
# Publish this machine's verified Inkling models to the lab model store (see stage_model.sh): every quant in
# PUBLISH_QUANTS (default "UD-Q4_K_M NVFP4") plus the DFlash2 draft. Files not staged here yet are downloaded first.
# Runs stage_model.sh with INKLING_STORE_STRICT=1, so every store entry is read back and checked against its pinned
# sha256 (a bad one is replaced), and the job fails unless every requested file ends up verified in the store.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORE="${INKLING_STORE:-/mnt/model-store}"
ls -ld "$STORE" "$STORE/gi-models" 2>&1
rc=0
for q in ${PUBLISH_QUANTS:-UD-Q4_K_M NVFP4}; do
  INKLING_QUANT="$q" INKLING_STAGE_DRAFT=1 INKLING_STORE_PUBLISH=1 INKLING_STORE_STRICT=1 bash "$HERE/stage_model.sh" \
    || { echo "INKLING_PUBLISH_FAILED quant=$q"; rc=1; }
done
find "$STORE/gi-models" -type f -printf '%p %s\n' 2>/dev/null | sed 's/^/INKLING_STORE_FILE /'
exit "$rc"
