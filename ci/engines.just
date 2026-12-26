# Engine v1 packages registered in ci/engines.json. Builds use the commit
# checked out here, or a Git-free source verified with --source-tree <tree>.

# Registered engines: id, recipe, targets and release flag.
engine-list:
    @"{{ automation_python }}" -B scripts/engine.py list

# Static registry, descriptor and Cargo manifest checks; no build.
engine-check:
    @"{{ automation_python }}" -B scripts/engine.py check

# Engine IDs registered for this host; pass --release for published entries only.
[positional-arguments]
engine-host *args:
    @"{{ automation_python }}" -B scripts/engine.py host "$@"

# Private engine starter crates/skippy-engine-<id> copied from the CPU example; release false.
[positional-arguments]
engine-new id:
    @"{{ automation_python }}" -B scripts/engine-new.py "$@"

# Build, describe and package one engine into dist/engines.
[positional-arguments]
engine-build id *args:
    @"{{ automation_python }}" -B scripts/engine.py build "$@"

# Build every engine registered for this host into dist/engines.
[positional-arguments]
engine-build-host *args:
    @"{{ automation_python }}" -B scripts/engine.py build-host "$@"

# Data-only verification of archives against the registry and this source.
[positional-arguments]
engine-verify archive *args:
    @"{{ automation_python }}" -B scripts/engine.py verify "$@"

# Copy the exact release roster from dist/engines into an empty directory.
[positional-arguments]
engine-stage output:
    @"{{ automation_python }}" -B scripts/engine.py stage "$@"

# Explicit toolchains for engine products: the workspace pin and each registered device image recipe's own.
engine-toolchains:
    rustup toolchain install
    rustup show active-toolchain
    @"{{ automation_python }}" -B scripts/engine.py toolchains

# Host engine products: registry check, device images when needed, archives, per-feature-set tests and Clippy, release staging.
[positional-arguments]
engine-products output="dist/release-engines":
    @SKIPPY_PYTHON="{{ automation_python }}" bash scripts/ci-engine-products.sh "$@"

# Offline engine registry, archive and release contracts.
engine-contracts:
    @PYTHONPATH=scripts "{{ automation_python }}" -B scripts/tests/engine_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" -B scripts/tests/engine_recipe_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" -B scripts/tests/engine_release_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" -B scripts/tests/engine_qualification_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" -B scripts/tests/engine_products_contracts.py
    @PYTHONPATH=scripts "{{ automation_python }}" -B scripts/tests/engine_starter_contracts.py

# Online dependency warmup for engine builds and device image producers, after engine-toolchains.
engine-prepare:
    cargo fetch --locked --target "$(rustc --print host-tuple)"
    @"{{ automation_python }}" -B scripts/engine.py prepare
