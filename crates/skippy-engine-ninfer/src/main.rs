use std::process::ExitCode;

use skippy_engine_ninfer::engine::NinferAdapter;

fn main() -> ExitCode {
    match NinferAdapter::new() {
        Ok(adapter) => skippy_engine::run(adapter),
        Err(error) => {
            skippy_engine::log_diagnostic(format_args!("{}: {error}", env!("CARGO_PKG_NAME")));
            ExitCode::FAILURE
        }
    }
}
