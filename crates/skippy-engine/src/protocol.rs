//! The private worker protocol spoken over `engine --stdio`.
//!
//! Each message is one JSON object with a top-level `type`, followed by LF.

mod handshake;
mod ids;
mod messages;
#[cfg(test)]
mod tests;

use std::fmt;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::wire_shape::{self, Shape};

pub use handshake::HandshakeError;
pub use ids::{AbsolutePath, DeviceUuid, JobId, JobSequence, ReplyId, RequestId, Sha256Hex};
pub use messages::{
    DeviceSelector, ErrorKind, ErrorReply, FinishReason, Finished, Job, Load, Ready, ReadyDevice,
    Reply, Request, Usage,
};

/// Upper bound on one message, excluding the terminating LF.
pub const MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolError {
    TooLarge { bytes: usize },
    Malformed(String),
    InvalidField { field: &'static str, value: String },
    NonMonotonicId { last: JobId, received: JobId },
    InvalidRequestBody(&'static str),
    InvalidUsage(Usage),
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { bytes } => {
                write!(f, "message is {bytes} bytes, limit is {MAX_MESSAGE_BYTES}")
            }
            Self::Malformed(message) => write!(f, "malformed message: {message}"),
            Self::InvalidField { field, value } => write!(f, "invalid {field} {value:?}"),
            Self::NonMonotonicId { last, received } => {
                write!(f, "job id {received} does not follow {last}")
            }
            Self::InvalidRequestBody(reason) => write!(f, "invalid request body: {reason}"),
            Self::InvalidUsage(usage) => write!(
                f,
                "usage total {} is not prompt {} plus completion {}",
                usage.total_tokens, usage.prompt_tokens, usage.completion_tokens
            ),
        }
    }
}

impl std::error::Error for ProtocolError {}

fn decode<T: DeserializeOwned>(line: &[u8], shape: &'static Shape) -> Result<T, ProtocolError> {
    if line.len() > MAX_MESSAGE_BYTES {
        return Err(ProtocolError::TooLarge { bytes: line.len() });
    }
    if line.contains(&b'\n') {
        return Err(ProtocolError::Malformed("embedded line feed".to_owned()));
    }
    let malformed = |error: serde_json::Error| ProtocolError::Malformed(error.to_string());
    wire_shape::check(line, shape).map_err(malformed)?;
    serde_json::from_slice(line).map_err(malformed)
}

const DEVICE: Shape = Shape::Nullable(&Shape::Object(&[]));

static REQUEST_SHAPE: Shape = Shape::Object(&[("type", Shape::Str), ("device", DEVICE)]);

static REPLY_SHAPE: Shape = Shape::Object(&[
    ("type", Shape::Str),
    ("device", DEVICE),
    ("usage", Shape::Object(&[])),
    ("finish_reason", Shape::Str),
    ("kind", Shape::Str),
]);

fn encode<T: Serialize>(message: &T) -> Result<Vec<u8>, ProtocolError> {
    let mut line =
        serde_json::to_vec(message).map_err(|error| ProtocolError::Malformed(error.to_string()))?;
    if line.len() > MAX_MESSAGE_BYTES {
        return Err(ProtocolError::TooLarge { bytes: line.len() });
    }
    line.push(b'\n');
    Ok(line)
}

impl Request {
    /// Parses one host message. `line` excludes the terminating LF.
    #[must_use = "the parsed request or the reason it was rejected"]
    pub fn decode(line: &[u8]) -> Result<Self, ProtocolError> {
        decode(line, &REQUEST_SHAPE)
    }

    /// Serializes this message followed by LF.
    #[must_use = "the framed message or the reason it could not be written"]
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        encode(self)
    }
}

impl Reply {
    /// Parses one worker message. `line` excludes the terminating LF.
    #[must_use = "the parsed reply or the reason it was rejected"]
    pub fn decode(line: &[u8]) -> Result<Self, ProtocolError> {
        decode(line, &REPLY_SHAPE)
    }

    /// Serializes this message followed by LF.
    #[must_use = "the framed message or the reason it could not be written"]
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        encode(self)
    }
}
