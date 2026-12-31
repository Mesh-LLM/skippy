use std::process::ExitCode;

use skippy_engine_table::TableAdapter;

fn main() -> ExitCode {
    match TableAdapter::new() {
        Ok(adapter) => skippy_engine::run(adapter),
        Err(error) => {
            skippy_engine::log_diagnostic(format_args!("{}: {error}", env!("CARGO_PKG_NAME")));
            ExitCode::FAILURE
        }
    }
}
