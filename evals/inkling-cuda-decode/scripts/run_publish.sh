#!/usr/bin/env bash
# Publish this machine's verified Inkling models to the lab model store (see stage_model.sh): every quant in
# PUBLISH_QUANTS (default "UD-Q4_K_M NVFP4") plus the DFlash2 draft. Files not staged here yet are downloaded first.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ls -ld /mnt/model-store /mnt/model-store/gi-models 2>&1
for q in ${PUBLISH_QUANTS:-UD-Q4_K_M NVFP4}; do
  INKLING_QUANT="$q" INKLING_STAGE_DRAFT=1 bash "$HERE/stage_model.sh"
done
find /mnt/model-store/gi-models -type f -printf '%p %s\n' 2>/dev/null | sed 's/^/INKLING_STORE_FILE /'
