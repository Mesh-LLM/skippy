#!/usr/bin/env bash
# Serve this machine's staged Inkling models (only the sha256-verified ones) over HTTP on the lab LAN for
# MIRROR_MINUTES (default 60), so another lab machine can stage them with INKLING_MIRROR=http://<this host>:MIRROR_PORT.
# Listens on one address only: MIRROR_BIND, default this machine's first 10.x address (the lab LAN).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
MODELS="$(cd "${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}" && pwd -P)" || { echo "no model directory"; exit 1; }
PORT="${MIRROR_PORT:-8765}"
BIND="${MIRROR_BIND:-$(hostname -I | tr ' ' '\n' | grep -m 1 -E '^10\.')}"
[[ -n "$BIND" ]] || { echo "no 10.x address on this machine; set MIRROR_BIND"; exit 1; }
D="$(mktemp -d)"; trap 'rm -rf "$D"' EXIT
# a record that no longer describes its file (renamed over, or still being staged) is not served
for ok in "$MODELS"/*.ok; do f="${ok%.ok}"; marker_valid "$f" "" && ln -s "$f" "$D/$(basename "$f")"; done
ls -la "$D"
echo "INKLING_MIRROR http://$BIND:$PORT"
timeout $(( ${MIRROR_MINUTES:-60} * 60 )) python3 -m http.server "$PORT" --bind "$BIND" --directory "$D"
echo "mirror stopped"
