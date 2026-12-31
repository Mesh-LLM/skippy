//! Reads LF-terminated frames from the host without unbounded allocation.

use std::io::{self, BufRead, BufReader, Read};
use std::thread;

use tokio::sync::mpsc;

use super::diagnostics::log_diagnostic;
use super::watchdog::Watchdog;
use crate::MAX_MESSAGE_BYTES;

/// Why no further frame can be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReadEnd {
    /// The input closed between frames.
    Eof,
    /// The input closed inside a frame.
    Truncated,
    /// A frame exceeded [`MAX_MESSAGE_BYTES`] before its LF.
    TooLarge,
    Io,
}

/// One frame without its LF, or the end of the input.
pub(super) type Frame = Result<Vec<u8>, ReadEnd>;

/// Reads one frame. The length is checked before bytes are copied, so a
/// frame never grows past [`MAX_MESSAGE_BYTES`].
pub(super) fn read_frame(reader: &mut impl BufRead) -> Frame {
    let mut line = Vec::new();
    loop {
        let buf = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(ReadEnd::Io),
        };
        if buf.is_empty() {
            return Err(if line.is_empty() {
                ReadEnd::Eof
            } else {
                ReadEnd::Truncated
            });
        }
        let (take, complete) = match buf.iter().position(|&b| b == b'\n') {
            Some(end) => (end, true),
            None => (buf.len(), false),
        };
        if line.len() + take > MAX_MESSAGE_BYTES {
            return Err(ReadEnd::TooLarge);
        }
        line.extend_from_slice(&buf[..take]);
        reader.consume(if complete { take + 1 } else { take });
        if complete {
            return Ok(line);
        }
    }
}

/// Reads frames on a dedicated thread so that a blocked read never delays
/// shutdown. The thread ends after the first [`ReadEnd`] or once the
/// receiver is dropped and the next frame arrives; it is never joined.
///
/// The end of input arms `watchdog` here because the worker thread may be
/// blocked in the adapter and unable to receive it.
pub(super) fn spawn(
    input: impl Read + Send + 'static,
    watchdog: Watchdog,
) -> mpsc::Receiver<Frame> {
    let (sender, receiver) = mpsc::channel(1);
    let spawned = thread::Builder::new()
        .name("engine-stdin".to_owned())
        .spawn(move || {
            let mut reader = BufReader::new(input);
            loop {
                let frame = read_frame(&mut reader);
                let end = frame.is_err();
                if end {
                    watchdog.arm();
                }
                if sender.blocking_send(frame).is_err() || end {
                    return;
                }
            }
        });
    if spawned.is_err() {
        log_diagnostic("engine worker: cannot start the input reader");
    }
    receiver
}
