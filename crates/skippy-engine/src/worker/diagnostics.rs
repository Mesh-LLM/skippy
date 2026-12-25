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

/// `text` with each control character replaced by a space, so that text from
/// a library cannot start a diagnostic line of its own.
pub(super) fn one_line(text: &str) -> String {
    text.replace(char::is_control, " ")
}

/// Reports a panic on any thread by its place only. The message, which the
/// default hook prints, can quote a prompt or generated text.
pub(super) fn report_panics_by_place() {
    std::panic::set_hook(Box::new(|panic| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed");
        match panic.location() {
            Some(place) => {
                log_diagnostic(format_args!(
                    "engine worker: thread {name} panicked at {place}"
                ));
            }
            None => log_diagnostic(format_args!("engine worker: thread {name} panicked")),
        }
    }));
}
