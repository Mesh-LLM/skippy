# Device kernels for the CUDA engines. The device toolchain is never used by the host build.
[unix]
specialize-ptx:
    bash scripts/specialize-ptx.sh

specialize-check features="":
    cargo fmt -p skippy-specialize --check
    cargo check --offline --locked -p skippy-specialize --all-targets --features {{ quote(features) }}
    cargo clippy --offline --locked -p skippy-specialize --all-targets --features {{ quote(features) }} -- -D warnings
    cargo test --offline --locked -p skippy-specialize --features {{ quote(features) }}

ninfer-serving-check features="":
    cargo fmt -p skippy-engine-ninfer --check
    cargo check --offline --locked -p skippy-engine-ninfer --all-targets --features {{ quote(features) }}
    cargo clippy --offline --locked -p skippy-engine-ninfer --all-targets --features {{ quote(features) }} -- -D warnings
    cargo test --offline --locked -p skippy-engine-ninfer --features {{ quote(features) }}
