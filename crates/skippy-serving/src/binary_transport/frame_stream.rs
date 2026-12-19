//! A stage connection that only moves whole frames.
//!
//! The socket is not itself a reader or writer, so every frame passes through
//! one of the methods here and a digest over the connection cannot miss one.
//! The ready handshake and the lane marker are not frames; they use the plain
//! socket before it is wrapped.

use std::{
    io::{self, Read, Write},
    net::TcpStream,
    sync::Arc,
};

use sha2::{Digest, Sha256};
use skippy_protocol::binary::{
    StageMessageWriteView, StageReply, StageReplyStats, StageWireMessage, WireReplyKind,
    recv_reply, send_reply_ack, send_reply_ack_with_stats, send_reply_message,
    write_stage_message_view,
};

use crate::stage_frames::{ConnectionFrames, FrameDigest, FrameLane, MessageHeader};

/// Which neighbour a connection leads to, seen from this stage.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FramePeer {
    /// Replies go out on it. Its messages are read by the inbound reader.
    Upstream,
    /// Messages go out on it and replies come back.
    Downstream,
    /// The final stage's predictions go out on it, straight to stage 0.
    DirectReturn,
}

#[derive(Clone, Debug)]
struct FrameTap {
    frames: Arc<ConnectionFrames>,
    peer: FramePeer,
}

#[derive(Debug)]
pub(crate) struct FrameStream {
    socket: TcpStream,
    tap: Option<FrameTap>,
}

impl FrameStream {
    /// Digests the connection's frames into `frames` when there is one.
    pub(crate) fn new(
        socket: TcpStream,
        peer: FramePeer,
        frames: Option<&Arc<ConnectionFrames>>,
    ) -> Self {
        Self {
            socket,
            tap: frames.map(|frames| FrameTap {
                frames: Arc::clone(frames),
                peer,
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn unobserved(socket: TcpStream) -> Self {
        Self::new(socket, FramePeer::Downstream, None)
    }

    /// For socket options and readiness checks. Moving frame bytes through it
    /// would bypass the digest.
    pub(crate) fn socket(&self) -> &TcpStream {
        &self.socket
    }

    /// A second handle on the same socket, digesting into the same attempts.
    pub(crate) fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            socket: self.socket.try_clone()?,
            tap: self.tap.clone(),
        })
    }

    pub(crate) fn frames(&self) -> Option<&Arc<ConnectionFrames>> {
        self.tap.as_ref().map(|tap| &tap.frames)
    }

    pub(crate) fn write_message(&mut self, message: &StageWireMessage) -> io::Result<()> {
        self.write_message_view(&message.as_write_view())
    }

    pub(crate) fn write_message_view(
        &mut self,
        message: &StageMessageWriteView<'_>,
    ) -> io::Result<()> {
        let Some(tap) = &self.tap else {
            return write_stage_message_view(&mut self.socket, message);
        };
        let header = MessageHeader {
            kind: message.kind,
            token_count: message.token_count,
            request_id: message.request_id,
            session_id: message.session_id,
        };
        let attempt = tap.frames.message_attempt(header);
        let mut writer = DigestingIo::new(&mut self.socket);
        write_stage_message_view(&mut writer, message)?;
        tap.frames.sent(&attempt, header, &writer.finish());
        Ok(())
    }

    pub(crate) fn read_reply(&self) -> io::Result<StageReply> {
        self.read_reply_through(&self.socket)
    }

    /// Reads one reply through `reader`, which must read this stream's socket.
    pub(crate) fn read_reply_through(&self, reader: impl Read) -> io::Result<StageReply> {
        let Some(tap) = &self.tap else {
            return recv_reply(reader);
        };
        let mut reader = DigestingIo::new(reader);
        let reply = recv_reply(&mut reader)?;
        tap.frames
            .reply(FrameLane::DownstreamReplies, reply.kind, &reader.finish());
        Ok(reply)
    }

    pub(crate) fn send_reply(&mut self, reply: &StageReply) -> io::Result<()> {
        self.send_reply_with(reply.kind, |writer| send_reply_message(writer, reply))
    }

    pub(crate) fn send_ack(&mut self) -> io::Result<()> {
        self.send_reply_with(WireReplyKind::Ack, |writer| send_reply_ack(writer))
    }

    pub(crate) fn send_ack_with_stats(&mut self, stats: StageReplyStats) -> io::Result<()> {
        self.send_reply_with(WireReplyKind::Ack, |writer| {
            send_reply_ack_with_stats(writer, stats)
        })
    }

    fn send_reply_with(
        &mut self,
        kind: WireReplyKind,
        send: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(tap) = &self.tap else {
            return send(&mut self.socket);
        };
        let lane = match tap.peer {
            FramePeer::DirectReturn => FrameLane::DirectReturn,
            FramePeer::Upstream | FramePeer::Downstream => FrameLane::UpstreamReplies,
        };
        let mut writer = DigestingIo::new(&mut self.socket);
        send(&mut writer)?;
        tap.frames.reply(lane, kind, &writer.finish());
        Ok(())
    }
}

/// Hashes the bytes that pass through `inner`. The frame codec neither reads
/// past a frame nor writes outside one, so one of these spans one frame.
pub(crate) struct DigestingIo<T> {
    inner: T,
    hasher: Sha256,
}

impl<T> DigestingIo<T> {
    pub(crate) fn new(inner: T) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    pub(crate) fn finish(self) -> FrameDigest {
        self.hasher.finalize().into()
    }
}

impl<T: Read> Read for DigestingIo<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let read = self.inner.read(buf)?;
        self.hasher.update(&buf[..read]);
        Ok(read)
    }
}

impl<T: Write> Write for DigestingIo<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// A message read off a connection, with the digest of its bytes as they
/// arrived. The parsed message cannot reproduce them: the codec re-encodes the
/// activation.
#[derive(Debug)]
pub(crate) struct ReceivedMessage {
    pub(crate) message: StageWireMessage,
    pub(crate) digest: Option<FrameDigest>,
}

impl ReceivedMessage {
    /// Reads one message from `reader`, hashing its bytes if `digest` is set.
    pub(crate) fn read<R: Read>(
        reader: R,
        digest: bool,
        read: impl FnOnce(&mut dyn Read) -> io::Result<StageWireMessage>,
    ) -> io::Result<Self> {
        if !digest {
            let mut reader = reader;
            return Ok(Self {
                message: read(&mut reader)?,
                digest: None,
            });
        }
        let mut reader = DigestingIo::new(reader);
        let message = read(&mut reader)?;
        Ok(Self {
            message,
            digest: Some(reader.finish()),
        })
    }
}

#[cfg(test)]
mod tests;
