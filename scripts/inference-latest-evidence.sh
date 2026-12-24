#!/usr/bin/env bash
# Merge each configuration's newest qualification evidence for one run.
# A re-run of failed jobs keeps the legs that passed earlier, but their artifacts
# carry the earlier attempt number. Reading only the current attempt's artifacts
# would report those inherited legs as Unavailable.
set -euo pipefail
raw=${1:?Usage: inference-latest-evidence.sh RAW_DIR OUT_DIR RUN_ID ATTEMPT}
out=${2:?}; run=${3:?}; attempt=${4:?}
[[ $run =~ ^[1-9][0-9]*$ && $attempt =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid run identity' >&2; exit 1; }
mkdir -p "$out"
seen=$(mktemp -d)
trap 'rm -rf -- "$seen"' EXIT
shopt -s nullglob
# Newest attempt first, so each configuration takes its latest evidence only.
for (( number = attempt; number >= 1; number-- )); do
  for dir in "$raw"/inference-*-"$run"-"$number"/; do
    configuration=$(basename "$dir")
    configuration=${configuration%-"$run"-"$number"}
    [[ -e $seen/$configuration ]] && continue
    touch "$seen/$configuration"
    cp -R "$dir." "$out/"
  done
done
