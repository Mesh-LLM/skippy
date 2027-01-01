//! The engine descriptor a worker prints for `--describe` and a package ships
//! as `engine.json`.
//!
//! Every value is parsed once here. Code holding a [`Descriptor`] can rely on
//! the version 1 contract without re-checking it.

mod hardware;
mod ids;
mod source;
#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::fmt;
use std::num::NonZeroU32;

use serde::{Deserialize, Deserializer, Serialize};

use crate::wire_shape::{self, Shape};

pub use hardware::{AcceleratorRequirement, Hardware, HardwareError};
pub use ids::{
    EngineId, FormatId, MagicHex, ModelId, ProfileId, RESERVED_ENGINE_SELECTORS, WeightsId,
};
pub use source::{ModelSource, SourceFile, SourceRepo, SourceRevision};

pub const SCHEMA_VERSION: u32 = 1;
pub const PROTOCOL_VERSION: u32 = 1;
/// Upper bound on the serialized descriptor, in bytes.
pub const MAX_DESCRIPTOR_BYTES: usize = 64 * 1024;

const MAX_MODELS: usize = 256;
const MAX_PROFILES: usize = 32;

static DESCRIPTOR_SHAPE: Shape = Shape::Object(&[
    ("format", Shape::Object(&[])),
    (
        "models",
        Shape::ArrayOf(&Shape::Object(&[("source", Shape::Object(&[]))])),
    ),
    ("hardware", Shape::Object(&[("backend", Shape::Str)])),
    ("capabilities", Shape::ArrayOf(&Shape::Str)),
]);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DescriptorError {
    TooLarge {
        bytes: usize,
    },
    Malformed(String),
    UnsupportedSchemaVersion(u32),
    UnsupportedProtocolVersion(u32),
    InvalidId {
        kind: &'static str,
        value: String,
    },
    ReservedEngineId(String),
    InvalidMagic(String),
    InvalidModelId(String),
    InvalidWeightsId(String),
    InvalidSource {
        field: &'static str,
        value: String,
    },
    ModelCount(usize),
    DuplicateWeightsId(String),
    ProfileCount(usize),
    DuplicateProfile(String),
    DefaultProfileNotListed(String),
    OutputExceedsContext {
        max_output_tokens: u32,
        max_context: u32,
    },
    DuplicateCapability(Capability),
    MissingCapability(Capability),
    Hardware(HardwareError),
}

impl fmt::Display for DescriptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { bytes } => {
                write!(
                    f,
                    "descriptor is {bytes} bytes, limit is {MAX_DESCRIPTOR_BYTES}"
                )
            }
            Self::Malformed(message) => write!(f, "malformed descriptor: {message}"),
            Self::UnsupportedSchemaVersion(v) => write!(f, "unsupported schema_version {v}"),
            Self::UnsupportedProtocolVersion(v) => write!(f, "unsupported protocol_version {v}"),
            Self::InvalidId { kind, value } => write!(f, "invalid {kind} ID {value:?}"),
            Self::ReservedEngineId(value) => write!(f, "engine ID {value:?} is reserved"),
            Self::InvalidMagic(value) => write!(f, "invalid magic_hex {value:?}"),
            Self::InvalidModelId(value) => write!(f, "invalid model_id {value:?}"),
            Self::InvalidWeightsId(value) => write!(f, "invalid weights_id {value:?}"),
            Self::InvalidSource { field, value } => {
                write!(f, "invalid model source {field} {value:?}")
            }
            Self::ModelCount(n) => write!(f, "{n} models listed, expected 1 to {MAX_MODELS}"),
            Self::DuplicateWeightsId(value) => write!(f, "duplicate weights_id {value:?}"),
            Self::ProfileCount(n) => {
                write!(f, "{n} profiles listed, expected 1 to {MAX_PROFILES}")
            }
            Self::DuplicateProfile(value) => write!(f, "duplicate profile {value:?}"),
            Self::DefaultProfileNotListed(value) => {
                write!(f, "default_profile {value:?} is not in profiles")
            }
            Self::OutputExceedsContext {
                max_output_tokens,
                max_context,
            } => write!(
                f,
                "max_output_tokens {max_output_tokens} exceeds max_context {max_context}"
            ),
            Self::DuplicateCapability(c) => write!(f, "duplicate capability {}", c.as_str()),
            Self::MissingCapability(c) => write!(f, "missing required capability {}", c.as_str()),
            Self::Hardware(error) => write!(f, "invalid hardware: {error}"),
        }
    }
}

impl std::error::Error for DescriptorError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Format {
    pub id: FormatId,
    pub magic_hex: MagicHex,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub model_id: ModelId,
    pub weights_id: WeightsId,
    /// Absent for a model whose file is not published.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub source: Option<ModelSource>,
}

/// Deserializes a present field; an explicit `null` is rejected so that an
/// absent value has exactly one spelling.
fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Hardware backends, named as Mesh names its accelerators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cpu,
    Cuda,
    Metal,
    Rocm,
    Vulkan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Chat,
    Completion,
    Count,
    Stream,
    RawTokens,
    Greedy,
    Sampling,
    /// Requests may carry stop sequences.
    Stop,
}

impl Capability {
    /// Capabilities every version 1 engine must declare.
    pub const REQUIRED: [Self; 5] = [
        Self::Chat,
        Self::Completion,
        Self::Count,
        Self::Stream,
        Self::Greedy,
    ];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Completion => "completion",
            Self::Count => "count",
            Self::Stream => "stream",
            Self::RawTokens => "raw_tokens",
            Self::Greedy => "greedy",
            Self::Sampling => "sampling",
            Self::Stop => "stop",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DescriptorWire {
    schema_version: u32,
    protocol_version: u32,
    id: EngineId,
    format: Format,
    models: Vec<Model>,
    hardware: Hardware,
    profiles: Vec<ProfileId>,
    default_profile: ProfileId,
    max_context: NonZeroU32,
    max_output_tokens: NonZeroU32,
    capabilities: Vec<Capability>,
    priority: u16,
}

/// A validated version 1 engine descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "DescriptorWire", into = "DescriptorWire")]
pub struct Descriptor(DescriptorWire);

impl Descriptor {
    /// Parses descriptor JSON from `--describe` output or `engine.json`.
    #[must_use = "the parsed descriptor or the reason it was rejected"]
    pub fn from_json(bytes: &[u8]) -> Result<Self, DescriptorError> {
        if bytes.len() > MAX_DESCRIPTOR_BYTES {
            return Err(DescriptorError::TooLarge { bytes: bytes.len() });
        }
        let malformed = |error: serde_json::Error| DescriptorError::Malformed(error.to_string());
        wire_shape::check(bytes, &DESCRIPTOR_SHAPE).map_err(malformed)?;
        serde_json::from_slice(bytes).map_err(malformed)
    }

    #[must_use = "the serialized descriptor or the reason it could not be written"]
    pub fn to_json(&self) -> Result<String, DescriptorError> {
        let json = serde_json::to_string(self)
            .map_err(|error| DescriptorError::Malformed(error.to_string()))?;
        if json.len() > MAX_DESCRIPTOR_BYTES {
            return Err(DescriptorError::TooLarge { bytes: json.len() });
        }
        Ok(json)
    }

    #[must_use]
    pub fn id(&self) -> &EngineId {
        &self.0.id
    }

    #[must_use]
    pub fn format(&self) -> &Format {
        &self.0.format
    }

    #[must_use]
    pub fn models(&self) -> &[Model] {
        &self.0.models
    }

    #[must_use]
    pub fn hardware(&self) -> &Hardware {
        &self.0.hardware
    }

    #[must_use]
    pub fn profiles(&self) -> &[ProfileId] {
        &self.0.profiles
    }

    #[must_use]
    pub fn default_profile(&self) -> &ProfileId {
        &self.0.default_profile
    }

    #[must_use]
    pub fn max_context(&self) -> NonZeroU32 {
        self.0.max_context
    }

    #[must_use]
    pub fn max_output_tokens(&self) -> NonZeroU32 {
        self.0.max_output_tokens
    }

    #[must_use]
    pub fn capabilities(&self) -> &[Capability] {
        &self.0.capabilities
    }

    /// Larger wins within a hardware tier.
    #[must_use]
    pub fn priority(&self) -> u16 {
        self.0.priority
    }

    #[must_use]
    pub fn supports(&self, capability: Capability) -> bool {
        self.0.capabilities.contains(&capability)
    }

    /// The listed profile named `name`, if this engine offers it.
    #[must_use]
    pub fn profile(&self, name: &str) -> Option<&ProfileId> {
        self.0
            .profiles
            .iter()
            .find(|profile| profile.as_str() == name)
    }

    /// The model this engine serves with the given weights digest.
    #[must_use]
    pub fn model_for_weights(&self, weights_id: &WeightsId) -> Option<&Model> {
        self.0
            .models
            .iter()
            .find(|model| &model.weights_id == weights_id)
    }
}

/// Weights digests identify what an engine serves, so each may appear once.
/// A model ID may repeat across entries with different weights, such as two
/// revisions of one model.
fn check_models(models: &[Model]) -> Result<(), DescriptorError> {
    if !(1..=MAX_MODELS).contains(&models.len()) {
        return Err(DescriptorError::ModelCount(models.len()));
    }
    let mut weights_ids = HashSet::new();
    for model in models {
        if !weights_ids.insert(&model.weights_id) {
            return Err(DescriptorError::DuplicateWeightsId(
                model.weights_id.to_string(),
            ));
        }
    }
    Ok(())
}

fn check_profiles(profiles: &[ProfileId], default: &ProfileId) -> Result<(), DescriptorError> {
    if !(1..=MAX_PROFILES).contains(&profiles.len()) {
        return Err(DescriptorError::ProfileCount(profiles.len()));
    }
    let mut seen = HashSet::new();
    for profile in profiles {
        if !seen.insert(profile) {
            return Err(DescriptorError::DuplicateProfile(profile.to_string()));
        }
    }
    if !seen.contains(&default) {
        return Err(DescriptorError::DefaultProfileNotListed(
            default.to_string(),
        ));
    }
    Ok(())
}

fn check_capabilities(capabilities: &[Capability]) -> Result<(), DescriptorError> {
    let mut seen = HashSet::new();
    for &capability in capabilities {
        if !seen.insert(capability) {
            return Err(DescriptorError::DuplicateCapability(capability));
        }
    }
    match Capability::REQUIRED.into_iter().find(|c| !seen.contains(c)) {
        Some(missing) => Err(DescriptorError::MissingCapability(missing)),
        None => Ok(()),
    }
}

impl TryFrom<DescriptorWire> for Descriptor {
    type Error = DescriptorError;

    fn try_from(wire: DescriptorWire) -> Result<Self, Self::Error> {
        if wire.schema_version != SCHEMA_VERSION {
            return Err(DescriptorError::UnsupportedSchemaVersion(
                wire.schema_version,
            ));
        }
        if wire.protocol_version != PROTOCOL_VERSION {
            return Err(DescriptorError::UnsupportedProtocolVersion(
                wire.protocol_version,
            ));
        }
        check_models(&wire.models)?;
        check_profiles(&wire.profiles, &wire.default_profile)?;
        if wire.max_output_tokens > wire.max_context {
            return Err(DescriptorError::OutputExceedsContext {
                max_output_tokens: wire.max_output_tokens.get(),
                max_context: wire.max_context.get(),
            });
        }
        check_capabilities(&wire.capabilities)?;
        Ok(Self(wire))
    }
}

impl From<Descriptor> for DescriptorWire {
    fn from(descriptor: Descriptor) -> Self {
        descriptor.0
    }
}
