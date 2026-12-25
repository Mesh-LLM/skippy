//! The worker side of `engine --describe` and `engine --stdio`.
//!
//! An engine binary implements [`Adapter`] and calls [`run`] from `main`.

mod admission;
mod diagnostics;
mod generate;
mod job;
mod reader;
mod session;
#[cfg(test)]
mod tests;
mod watchdog;

use std::ffi::OsString;
use std::io::{self, Write};
use std::process::ExitCode;
use std::sync::Arc;

use skippy_inference_api::InferenceBackend;

use crate::{Descriptor, DescriptorError, ErrorKind, Load, MAX_DESCRIPTOR_BYTES, Ready};
pub use diagnostics::log_diagnostic;
use session::Exit;

/// Exit status for a command line that is neither `--describe` nor `--stdio`.
const USAGE_EXIT: u8 = 2;

/// Supplies an engine's descriptor and loads its one backend.
pub trait Adapter {
    /// The descriptor printed for `--describe`. Producing it must not touch a
    /// device, open weights or have other side effects.
    fn descriptor(&self) -> &Descriptor;

    /// Opens the model and starts the backend for a `load` that already fits
    /// [`Adapter::descriptor`].
    ///
    /// The returned [`Ready`] must describe what was actually opened and
    /// measured, never the requested values copied back. The worker checks it
    /// against the request before announcing readiness.
    fn load(&mut self, load: &Load) -> Result<Loaded, LoadFailure>;
}

/// Whether a started backend can still serve requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendState {
    /// A later request can succeed, whatever happened to earlier ones.
    Serving,
    /// No later request can succeed in this process, for example because the
    /// owner thread has ended or the device context is lost. This is final.
    Failed,
}

/// Owns whatever keeps a started backend running, such as the thread that
/// holds the device context.
///
/// Neither method has a default, so an engine cannot be built without
/// deciding how it reports a permanent failure and how it shuts down. An
/// engine that cannot fail permanently returns [`BackendState::Serving`].
pub trait BackendOwner: Send + 'static {
    /// Reports whether the backend can still serve. After [`BackendState::Failed`]
    /// the worker delivers no further job and exits unsuccessfully, so that
    /// the host withdraws the model.
    ///
    /// A failed request, a cancellation or a full queue is not a permanent
    /// failure. When a job causes one, record it before ending that job's
    /// stream: the worker asks right after it has written the job's terminal
    /// reply, and then about once a second while no job is active.
    ///
    /// The worker cannot read messages during the call, so return at once.
    /// Read a flag; do not call the device or wait for the owner.
    #[must_use]
    fn state(&self) -> BackendState;

    /// Stops admission, cancels outstanding work and joins the owner. It runs
    /// exactly once, after the worker has released its last handle on the
    /// backend, and also after a permanent failure.
    ///
    /// The process is ended with a failure status if retirement takes longer
    /// than 45 seconds, so a call blocked in a driver cannot keep device
    /// memory allocated.
    fn close(self: Box<Self>) -> Result<(), ShutdownFailure>;
}

/// The backend owner did not shut down cleanly. It carries no detail so that
/// nothing from the model or its requests reaches the host; the adapter logs
/// specifics to stderr.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShutdownFailure;

impl std::fmt::Display for ShutdownFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("engine owner shutdown failed")
    }
}

impl std::error::Error for ShutdownFailure {}

/// A started backend, the evidence that it matches the load, and the owner
/// that is closed once the backend is no longer used.
///
/// The worker closes it explicitly and reports a failed shutdown through its
/// exit status. Dropping it without closing still runs the shutdown once.
pub struct Loaded {
    ready: Ready,
    backend: Option<Arc<dyn InferenceBackend>>,
    owner: Option<Box<dyn BackendOwner>>,
}

impl Loaded {
    /// `owner` is closed exactly once, after the worker has released its last
    /// handle on `backend`.
    #[must_use]
    pub fn new(ready: Ready, backend: Arc<dyn InferenceBackend>, owner: impl BackendOwner) -> Self {
        Self {
            ready,
            backend: Some(backend),
            owner: Some(Box::new(owner)),
        }
    }

    /// A closed backend no longer serves.
    #[must_use]
    fn state(&self) -> BackendState {
        self.owner
            .as_ref()
            .map_or(BackendState::Failed, |owner| owner.state())
    }

    /// Releases the worker's handle on the backend, then runs the owner
    /// shutdown.
    fn close(mut self) -> Result<(), ShutdownFailure> {
        self.shutdown()
    }

    fn shutdown(&mut self) -> Result<(), ShutdownFailure> {
        drop(self.backend.take());
        self.owner.take().map_or(Ok(()), BackendOwner::close)
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        if self.shutdown().is_err() {
            log_diagnostic("engine worker: engine owner shutdown failed");
        }
    }
}

/// Why a load was refused. The message is sent to the host, so it must not
/// contain credentials, prompts or other request content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadFailure {
    kind: ErrorKind,
    message: String,
}

impl LoadFailure {
    #[must_use]
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Describe,
    Stdio,
}

fn parse_mode(mut args: impl Iterator<Item = OsString>) -> Option<Mode> {
    let mode = match args.next()?.to_str()? {
        "--describe" => Mode::Describe,
        "--stdio" => Mode::Stdio,
        _ => return None,
    };
    args.next().is_none().then_some(mode)
}

/// Runs the worker for the process command line: `--describe` prints the
/// descriptor, `--stdio` serves the private protocol on stdin and stdout.
///
/// Stdout carries only protocol output; diagnostics go to stderr. While
/// serving, a panic is reported there by its place without its message, which
/// can quote a request.
///
/// Return from `main` with the result. Once input has ended or the worker has
/// begun to retire, the process is ended after 45 seconds even if this
/// function, or cleanup after it, is still running.
pub fn run<A: Adapter>(adapter: A) -> ExitCode {
    match parse_mode(std::env::args_os().skip(1)) {
        Some(Mode::Describe) => describe(adapter.descriptor()),
        Some(Mode::Stdio) => {
            diagnostics::report_panics_by_place();
            let serve: job::Serve = Arc::new(generate::translate);
            match session::serve(adapter, io::stdin(), io::stdout(), serve) {
                Exit::Clean => ExitCode::SUCCESS,
                Exit::Failed => ExitCode::FAILURE,
            }
        }
        None => {
            log_diagnostic("usage: engine --describe | engine --stdio");
            ExitCode::from(USAGE_EXIT)
        }
    }
}

/// The `--describe` output: descriptor JSON and LF, at most
/// [`MAX_DESCRIPTOR_BYTES`] in total.
fn describe_line(descriptor: &Descriptor) -> Result<String, DescriptorError> {
    let mut line = descriptor.to_json()?;
    line.push('\n');
    if line.len() > MAX_DESCRIPTOR_BYTES {
        return Err(DescriptorError::TooLarge { bytes: line.len() });
    }
    Ok(line)
}

fn describe(descriptor: &Descriptor) -> ExitCode {
    let line = match describe_line(descriptor) {
        Ok(line) => line,
        Err(error) => {
            log_diagnostic(format_args!("engine worker: {error}"));
            return ExitCode::FAILURE;
        }
    };
    let mut out = io::stdout().lock();
    match out.write_all(line.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}
