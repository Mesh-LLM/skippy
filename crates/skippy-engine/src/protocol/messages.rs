use std::num::NonZeroU32;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use super::ProtocolError;
use super::ids::{AbsolutePath, DeviceUuid, JobId, ReplyId, RequestId, Sha256Hex};
use crate::{EngineId, ModelId, ProfileId, WeightsId};

/// A field that must be present and may be `null`.
fn nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// An optional field that, when present, must not be `null`.
fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// A host message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Load(Load),
    Chat(Job),
    Completion(Job),
    /// Counts the prompt tokens of a chat body.
    Count(Job),
    Cancel {
        id: JobId,
    },
    Shutdown {},
}

/// A worker message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Reply {
    Ready(Ready),
    Counted { id: JobId, tokens: u32 },
    Started { id: JobId },
    Delta { id: JobId, text: String },
    Finished(Finished),
    Error(ErrorReply),
    Stopped {},
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceSelector {
    /// Zero-based position in the worker's visible device set.
    pub ordinal: u32,
    pub uuid: DeviceUuid,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Load {
    pub protocol_version: u32,
    pub engine_id: EngineId,
    pub profile: ProfileId,
    pub model_path: AbsolutePath,
    pub model_id: ModelId,
    pub weights_id: WeightsId,
    pub context: NonZeroU32,
    /// `None` selects the CPU.
    #[serde(deserialize_with = "nullable")]
    pub device: Option<DeviceSelector>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub qualification_directory: Option<AbsolutePath>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadyDevice {
    pub ordinal: u32,
    pub uuid: DeviceUuid,
    pub device_name: String,
    pub architecture: String,
    /// `None` only when the descriptor sets no driver API minimum.
    #[serde(deserialize_with = "nullable")]
    pub driver_api: Option<NonZeroU32>,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub required_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ready {
    pub protocol_version: u32,
    pub engine_id: EngineId,
    pub profile: ProfileId,
    pub model_id: ModelId,
    pub weights_id: WeightsId,
    pub context: NonZeroU32,
    #[serde(deserialize_with = "nullable")]
    pub device: Option<ReadyDevice>,
    /// `None` when the engine embeds no device image.
    #[serde(deserialize_with = "nullable")]
    pub image_sha256: Option<Sha256Hex>,
}

/// A `chat`, `completion` or `count` job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub id: JobId,
    pub request_id: RequestId,
    /// The OpenAI JSON body, naming the canonical model ID.
    pub request: Value,
}

impl Job {
    /// Checks that the body is a JSON object whose `model` is `model_id`.
    #[must_use = "a rejected body must not be forwarded"]
    pub fn check_body(&self, model_id: &ModelId) -> Result<(), ProtocolError> {
        let body = self
            .request
            .as_object()
            .ok_or(ProtocolError::InvalidRequestBody("not a JSON object"))?;
        match body.get("model").and_then(Value::as_str) {
            Some(model) if model == model_id.as_str() => Ok(()),
            Some(_) => Err(ProtocolError::InvalidRequestBody(
                "model is not the canonical ID",
            )),
            None => Err(ProtocolError::InvalidRequestBody("model is missing")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

impl Usage {
    /// Checks that the total is the sum of its parts.
    #[must_use = "inconsistent usage must not be reported"]
    pub fn check(&self) -> Result<(), ProtocolError> {
        let sum = self.prompt_tokens.checked_add(self.completion_tokens);
        if sum == Some(self.total_tokens) {
            Ok(())
        } else {
            Err(ProtocolError::InvalidUsage(*self))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Finished {
    pub id: JobId,
    pub finish_reason: FinishReason,
    pub usage: Usage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    InvalidRequest,
    Unsupported,
    NotFound,
    TooLarge,
    ContextLength,
    Busy,
    Cancelled,
    Timeout,
    Unavailable,
    Internal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorReply {
    pub id: ReplyId,
    pub kind: ErrorKind,
    pub message: String,
}
