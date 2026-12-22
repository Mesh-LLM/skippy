#!/usr/bin/env bash
# Serve this machine's staged Inkling models (only the sha256-verified ones) over HTTP on the lab LAN for
# MIRROR_MINUTES (default 60), so another lab machine can stage them with INKLING_MIRROR=http://<this host>:MIRROR_PORT.
set -uo pipefail
MODELS="${INKLING_MODEL_DIR:-/var/tmp/inkling-cuda/models}"
PORT="${MIRROR_PORT:-8765}"
D="$(mktemp -d)"; trap 'rm -rf "$D"' EXIT
for ok in "$MODELS"/*.ok; do f="${ok%.ok}"; [[ -f "$f" ]] && ln -s "$f" "$D/$(basename "$f")"; done
ls -la "$D"
hostname -I | tr ' ' '\n' | grep -E '^10\.' | sed "s|^|INKLING_MIRROR http://|; s|$|:$PORT|"
timeout $(( ${MIRROR_MINUTES:-60} * 60 )) python3 -m http.server "$PORT" --bind 0.0.0.0 --directory "$D"
echo "mirror stopped"
