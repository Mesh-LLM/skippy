//! Reading a return stream whose frames are digested.
//!
//! The final stage may still be sending when the request ends, and closes the
//! stream once it has stopped. So an observed stream is not cancelled with its
//! waiter: it is read on for [`PREDICTION_RETURN_DRAIN`], unless the request
//! ended without an answer. That one limit starts when the request ends and
//! also bounds a reply that is half read then.

use std::{io, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use tokio::{net::TcpStream, time::Instant};

use super::{
    CancelSet, FrameStart, InFlightReplyHeader, ReturnSender, await_frame_start,
    read_reply_frame_after_first_read,
};
use crate::stage_frames::AttemptFrames;

/// How long an observed stream is read for frames still on their way after its
/// request ended.
const PREDICTION_RETURN_DRAIN: Duration = Duration::from_secs(5);

/// The attempt an observed return stream is digested into. Dropping it before
/// the stream was read to its end withholds the direct-return digest, since
/// frames the other end sent may be missing from it.
pub(super) struct ObservedReturn {
    attempt: Arc<AttemptFrames>,
    complete: bool,
    /// When reading stops, set once the request has ended.
    deadline: Option<Instant>,
}

impl Drop for ObservedReturn {
    fn drop(&mut self) {
        if !self.complete {
            self.attempt.cut_direct_return();
        }
    }
}

enum Frame {
    Reply(Box<skippy_protocol::binary::StageReply>),
    /// The request ended while the stream was idle.
    RequestEnded,
    /// The peer closed the stream between frames.
    Closed,
    /// The connection broke between frames, so the digest may be short.
    Disconnected,
    /// Reading stops here and the rest of the stream stays unread.
    GivenUp,
}

impl ObservedReturn {
    pub(super) fn new(attempt: Arc<AttemptFrames>) -> Self {
        Self {
            attempt,
            complete: false,
            deadline: None,
        }
    }

    pub(super) fn attempt(&self) -> Arc<AttemptFrames> {
        Arc::clone(&self.attempt)
    }

    /// Delivers replies while the request waits for them, then drains. A
    /// `speculative` stream that closes before its first byte was declined by
    /// its peer, which leaves the reply channel alone.
    pub(super) async fn serve(
        mut self,
        mut stream: TcpStream,
        sender: &ReturnSender,
        cancel: &mut CancelSet,
        speculative: bool,
    ) -> Result<()> {
        let mut first = true;
        loop {
            match self.next_reply(&mut stream, cancel).await {
                Ok(Frame::Reply(reply)) => {
                    first = false;
                    if sender.send(Ok(*reply)).is_err() {
                        break;
                    }
                }
                Ok(Frame::RequestEnded) => break,
                Ok(Frame::GivenUp) => return Ok(()),
                Ok(closed @ (Frame::Closed | Frame::Disconnected)) => {
                    // A declined speculative stream carried nothing.
                    let declined = speculative && first;
                    self.complete = declined || matches!(closed, Frame::Closed);
                    if !declined {
                        let _ = sender.send(Err(
                            "direct prediction return closed before the next reply: unexpected end of file"
                                .to_string(),
                        ));
                    }
                    return Ok(());
                }
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    self.complete = true;
                    let _ = sender.send(Err(format!(
                        "direct prediction return closed before the next reply: {error}"
                    )));
                    return Ok(());
                }
                Err(error) => {
                    let _ = sender.send(Err(error.to_string()));
                    return Err(error).context("read direct prediction return");
                }
            }
        }
        self.drain(stream, cancel).await;
        Ok(())
    }

    /// The next reply of a request that still waits.
    async fn next_reply(
        &mut self,
        stream: &mut TcpStream,
        cancel: &mut CancelSet,
    ) -> io::Result<Frame> {
        let in_flight = match await_frame_start(stream, cancel).await? {
            FrameStart::Started(in_flight) => in_flight,
            FrameStart::ClosedBeforeFrame => return Ok(Frame::Closed),
            FrameStart::Disconnected => return Ok(Frame::Disconnected),
            FrameStart::Cancelled if cancel.hub_shutdown.is_requested() => {
                return Ok(Frame::GivenUp);
            }
            FrameStart::Cancelled => return Ok(Frame::RequestEnded),
        };
        self.finish_reply(stream, in_flight, cancel).await
    }

    async fn finish_reply(
        &mut self,
        stream: &mut TcpStream,
        in_flight: InFlightReplyHeader,
        cancel: &mut CancelSet,
    ) -> io::Result<Frame> {
        #[cfg(test)]
        tests::note_reply_begun(&self.attempt);
        let read = read_reply_frame_after_first_read(stream, in_flight, Some(&self.attempt));
        tokio::pin!(read);
        loop {
            let deadline = self.deadline;
            tokio::select! {
                biased;
                () = cancel.hub_shutdown.wait() => return Ok(Frame::GivenUp),
                () = request_ended(&mut cancel.waiter_cancel, &mut cancel.guard_cancel), if deadline.is_none() => {
                    if self.attempt.is_abandoned() {
                        return Ok(Frame::GivenUp);
                    }
                    let deadline = Instant::now() + PREDICTION_RETURN_DRAIN;
                    #[cfg(test)]
                    tests::note_deadline(&self.attempt, deadline);
                    self.deadline = Some(deadline);
                }
                () = tokio::time::sleep_until(deadline.unwrap_or_else(Instant::now)), if deadline.is_some() => {
                    return Ok(Frame::GivenUp);
                }
                reply = &mut read => return reply.map(|reply| Frame::Reply(Box::new(reply))),
            }
        }
    }

    /// Digests the frames still sent to a request that no longer waits for
    /// them, such as a draft that follows the last verdict.
    async fn drain(mut self, mut stream: TcpStream, cancel: &mut CancelSet) {
        let deadline = self
            .deadline
            .unwrap_or_else(|| Instant::now() + PREDICTION_RETURN_DRAIN);
        #[cfg(test)]
        tests::note_deadline(&self.attempt, deadline);
        while !self.attempt.is_abandoned() {
            let next = tokio::select! {
                biased;
                () = cancel.hub_shutdown.wait() => return,
                next = tokio::time::timeout_at(deadline, drain_frame(&mut stream, &self.attempt)) => next,
            };
            match next {
                Ok(Ok(true)) => {}
                Ok(Ok(false)) => {
                    self.complete = true;
                    return;
                }
                Ok(Err(_)) | Err(_) => return,
            }
        }
    }
}

async fn request_ended(
    waiter: &mut super::ShutdownWatch,
    guard: &mut Option<super::ShutdownWatch>,
) {
    match guard {
        Some(guard) => tokio::select! {
            () = waiter.wait() => {}
            () = guard.wait() => {}
        },
        None => waiter.wait().await,
    }
}

/// Reads one more frame, or reports the end of the stream.
async fn drain_frame(stream: &mut TcpStream, attempt: &AttemptFrames) -> io::Result<bool> {
    use std::num::NonZeroUsize;
    use tokio::io::AsyncReadExt;

    let mut header = [0_u8; super::REPLY_FIXED_HEADER_BYTES];
    let Some(read) = NonZeroUsize::new(stream.read(&mut header).await?) else {
        return Ok(false);
    };
    let in_flight = InFlightReplyHeader { header, read };
    read_reply_frame_after_first_read(stream, in_flight, Some(attempt)).await?;
    Ok(true)
}

#[cfg(test)]
mod tests;
