#!/usr/bin/env bash
# Concatenate the BUNDLE_n env chunks into one base64 stream on stdout.
# The control plane caps one string at 16384 characters, so a large bundle is
# split across several env vars; this reads them back in numeric order.
set -uo pipefail
i=1
while :; do
  key="BUNDLE_$i"
  val="${!key-}"
  [[ -n "$val" ]] || break
  printf '%s' "$val"
  i=$((i + 1))
done