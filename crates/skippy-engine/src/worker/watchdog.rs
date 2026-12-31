//! Ends a retiring worker that does not exit on its own.

use std::io;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// How long the process may outlive its input or the start of its
/// retirement, whichever comes first. It covers the grace for an active job,
/// the owner's shutdown and process exit.
///
/// MeshLLM kills a worker 30 seconds after asking it to shut down, so a live
/// host decides first. This limit is for a worker whose host has crashed or
/// is not waiting for it to exit.
pub(super) const SHUTDOWN_LIMIT: Duration = if cfg!(test) {
    Duration::from_secs(2)
} else {
    Duration::from_secs(45)
};

/// The exit status of a process that the watchdog ended.
#[cfg(unix)]
pub(super) const OVERDUE_EXIT: u8 = 3;

/// A handle on the thread that enforces the limit.
///
/// The thread exists from the start, so arming it needs no resources and
/// works while the async runtime or the backend owner is blocked. Nothing
/// disarms it or waits for it: a process that exits in time takes it along,
/// and one that blocks in an exit handler is still ended.
#[derive(Debug, Clone)]
pub(super) struct Watchdog {
    arm: mpsc::Sender<()>,
}

impl Watchdog {
    /// Runs `expire` once, `limit` after the first [`Self::arm`]. The thread
    /// ends without running it if every handle is dropped unarmed.
    pub(super) fn start(
        limit: Duration,
        expire: impl FnOnce() + Send + 'static,
    ) -> io::Result<Self> {
        let (arm, armed) = mpsc::channel();
        thread::Builder::new()
            .name("engine-watchdog".to_owned())
            .spawn(move || {
                if armed.recv().is_ok() {
                    thread::sleep(limit);
                    expire();
                }
            })?;
        Ok(Self { arm })
    }

    /// Starts the limit. Only the first call counts.
    pub(super) fn arm(&self) {
        // The thread holds the receiver until `expire` returns.
        let _ = self.arm.send(());
    }
}

/// Ends the process at once with [`OVERDUE_EXIT`].
///
/// It skips exit handlers, since a vendor driver may block in one, and writes
/// nothing, since a blocked thread may hold the stderr lock.
#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "process must end at once without unwinding or exit handlers"
)]
pub(super) fn end_process() {
    // SAFETY: `_exit` has no preconditions and does not return.
    unsafe { libc::_exit(i32::from(OVERDUE_EXIT)) }
}

/// Ends the process at once with a failure status.
#[cfg(not(unix))]
pub(super) fn end_process() {
    std::process::abort();
}
