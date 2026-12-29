cli:
    cd ../../.. && cargo build --locked --profile ci-perf -p skippy-cli

checks:
    cd ../../.. && cargo fmt --check -p skippy-api -p skippy-serving
    cd ../../.. && cargo check --locked --profile ci-perf -p skippy-api -p skippy-serving
    cd ../../.. && cargo clippy --locked --profile ci-perf -p skippy-api -p skippy-serving --all-targets -- -D warnings
    cd ../../.. && cargo test --locked --profile ci-perf -p skippy-api -p skippy-serving --no-fail-fast
