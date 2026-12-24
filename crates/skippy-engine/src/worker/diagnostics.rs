//! Diagnostics on stderr.

use std::fmt::Display;
use std::io::{self, Write};

/// Writes `message` and a line break to stderr, or nothing if stderr is
/// closed. The message must not contain credentials, prompts or other request
/// content.
///
/// An engine uses this in place of `eprintln!`, which panics when the write
/// fails. The host reads the other end of stderr, so the write fails once the
/// host has crashed, which is when the engine still has to stop its backend
/// and exit with the right status.
pub fn log_diagnostic(message: impl Display) {
    let line = format!("{message}\n");
    // There is nowhere left to report that stderr is closed.
    let _ = io::stderr().write_all(line.as_bytes());
}
