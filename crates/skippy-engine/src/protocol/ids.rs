use std::fmt;
use std::num::NonZeroU64;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::ProtocolError;

const MAX_DEVICE_UUID_LEN: usize = 128;
const CUDA_UUID_PREFIX: &str = "GPU-";
const SHA256_HEX_LEN: usize = 64;

/// A validated string newtype. `$check` decides whether the value is valid.
macro_rules! wire_string {
    ($(#[$meta:meta])* $name:ident, $field:literal, $check:path) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            #[must_use = "the parsed value or the reason it was rejected"]
            pub fn parse(value: &str) -> Result<Self, ProtocolError> {
                Self::try_from(value.to_owned())
            }

            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl TryFrom<String> for $name {
            type Error = ProtocolError;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                if $check(&value) {
                    Ok(Self(value))
                } else {
                    Err(ProtocolError::InvalidField { field: $field, value })
                }
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

fn is_lowercase_hex(value: &str) -> bool {
    value
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

const UUID_LEN: usize = 36;
const UUID_HYPHENS: [usize; 4] = [8, 13, 18, 23];

/// Canonical hyphenated UUID text in lowercase: 8-4-4-4-12 hex digits.
fn is_lowercase_uuid(value: &str) -> bool {
    value.len() == UUID_LEN
        && value.bytes().enumerate().all(|(index, b)| {
            if UUID_HYPHENS.contains(&index) {
                b == b'-'
            } else {
                b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
            }
        })
}

fn is_stable_device_id(value: &str) -> bool {
    value.len() <= MAX_DEVICE_UUID_LEN
        && value.bytes().all(|b| b.is_ascii_graphic())
        && !value.is_empty()
}

fn is_absolute_path(value: &str) -> bool {
    !value.contains('\0') && Path::new(value).is_absolute()
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == SHA256_HEX_LEN && is_lowercase_hex(value)
}

wire_string!(
    /// A lowercase hyphenated UUID the host uses to correlate a job.
    RequestId,
    "request_id",
    is_lowercase_uuid
);
wire_string!(
    /// A stable hardware identifier: 1 to 128 printable ASCII characters
    /// without spaces. CUDA devices additionally use [`DeviceUuid::is_cuda_stable`].
    DeviceUuid,
    "device uuid",
    is_stable_device_id
);
wire_string!(
    /// An absolute UTF-8 filesystem path.
    AbsolutePath,
    "path",
    is_absolute_path
);
wire_string!(
    /// 64 lowercase hex digits of a SHA-256 digest.
    Sha256Hex,
    "sha256",
    is_sha256_hex
);

impl DeviceUuid {
    /// Whether this is a CUDA stable UUID, `GPU-` and a lowercase UUID.
    #[must_use]
    pub fn is_cuda_stable(&self) -> bool {
        self.0
            .strip_prefix(CUDA_UUID_PREFIX)
            .is_some_and(is_lowercase_uuid)
    }
}

impl AbsolutePath {
    #[must_use]
    pub fn as_path(&self) -> &Path {
        Path::new(&self.0)
    }
}

/// A positive job ID. Successive jobs on one worker use increasing IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JobId(NonZeroU64);

impl JobId {
    #[must_use]
    pub fn new(id: u64) -> Option<Self> {
        NonZeroU64::new(id).map(Self)
    }

    #[must_use]
    pub fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// What an `error` reply refers to. The wire spells a load failure as id 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "u64", into = "u64")]
pub enum ReplyId {
    Load,
    Job(JobId),
}

impl From<u64> for ReplyId {
    fn from(id: u64) -> Self {
        JobId::new(id).map_or(Self::Load, Self::Job)
    }
}

impl From<ReplyId> for u64 {
    fn from(id: ReplyId) -> Self {
        match id {
            ReplyId::Load => 0,
            ReplyId::Job(job) => job.get(),
        }
    }
}

/// Admits job IDs in strictly increasing order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JobSequence {
    last: Option<JobId>,
}

impl JobSequence {
    #[must_use = "a rejected ID must not be submitted"]
    pub fn admit(&mut self, id: JobId) -> Result<(), ProtocolError> {
        if let Some(last) = self.last.filter(|last| id <= *last) {
            return Err(ProtocolError::NonMonotonicId { last, received: id });
        }
        self.last = Some(id);
        Ok(())
    }

    #[must_use]
    pub fn last(&self) -> Option<JobId> {
        self.last
    }
}
