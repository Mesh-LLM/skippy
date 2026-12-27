#!/usr/bin/env bash
# Collect each configuration's newest qualification evidence for one run.
# A re-run of failed jobs keeps the legs that passed earlier, but their artifacts
# carry the earlier attempt number. Reading only the current attempt's artifacts
# would report those inherited legs as Unavailable.
set -euo pipefail
out=${1:?Usage: inference-latest-evidence.sh OUT_DIR RUN_ID ATTEMPT}
run=${2:?}; attempt=${3:?}
[[ $run =~ ^[1-9][0-9]*$ && $attempt =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid run identity' >&2; exit 1; }
mkdir -p "$out"
temporary=$(mktemp -d)
trap 'rm -rf -- "$temporary"' EXIT
raw=$temporary/artifacts seen=$temporary/seen
mkdir -p "$seen"
# A pattern download extracts every artifact into a directory named after it,
# even when only one matches, so each keeps its configuration and attempt.
if ! gh run download "$run" --repo Mesh-LLM/skippy \
    --pattern "inference-*-$run-*" --dir "$raw"; then
  echo "No qualification evidence could be downloaded for run $run" >&2
  exit 0
fi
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
