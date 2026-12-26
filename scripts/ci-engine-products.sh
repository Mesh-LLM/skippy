#!/usr/bin/env bash
# Build, test and stage every engine registered for this host from a clean
# commit, without a GPU or CUDA driver. Archives are written once by the
# release-profile build; tests and Clippy use the separate debug profile, so
# no archived executable is rebuilt with other features.
set -euo pipefail
export LC_ALL=C

output=${1:-dist/release-engines}
python=${SKIPPY_PYTHON:?SKIPPY_PYTHON must name the automation Python}

# rust-toolchain.toml selects the workspace toolchain and the PTX producer names
# its nightly; an inherited override would build with neither.
for name in RUSTUP_TOOLCHAIN CARGO_TARGET_DIR CARGO_BUILD_TARGET; do
  if [[ -n "${!name:-}" ]]; then
    echo "engine-products refuses inherited $name" >&2
    exit 1
  fi
done
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS RUSTDOCFLAGS CARGO_BUILD_RUSTFLAGS

just engine-check
"$python" -B scripts/engine.py products "$output"
