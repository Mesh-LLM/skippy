use serde::{Deserialize, Serialize};

use super::DescriptorError;

const MAX_SLUG_LEN: usize = 64;
const MAX_MODEL_ID_LEN: usize = 256;
const MIN_MAGIC_BYTES: usize = 4;
const MAX_MAGIC_BYTES: usize = 64;
const SHA256_PREFIX: &str = "sha256:";
const SHA256_HEX_LEN: usize = 64;

/// Engine selector words a host gives meaning to; no engine may take them as its ID.
pub const RESERVED_ENGINE_SELECTORS: [&str; 2] = ["native", "auto"];

/// A validated string newtype. `$check` returns the value, or the error naming it.
macro_rules! string_id {
    ($(#[$meta:meta])* $name:ident, $check:path) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            #[must_use = "the parsed ID or the reason it was rejected"]
            pub fn parse(value: &str) -> Result<Self, DescriptorError> {
                Self::try_from(value.to_owned())
            }

            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl TryFrom<String> for $name {
            type Error = DescriptorError;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                $check(value).map(Self)
            }
        }

        impl From<$name> for String {
            fn from(id: $name) -> Self {
                id.0
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}
pub(super) use string_id;

fn is_slug(value: &str) -> bool {
    value.len() <= MAX_SLUG_LEN
        && value.split('-').all(|word| {
            !word.is_empty()
                && word
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
}

pub(super) fn is_lowercase_hex(value: &str) -> bool {
    value
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn check_slug(kind: &'static str, value: String) -> Result<String, DescriptorError> {
    if is_slug(&value) {
        Ok(value)
    } else {
        Err(DescriptorError::InvalidId { kind, value })
    }
}

fn check_engine_id(value: String) -> Result<String, DescriptorError> {
    let value = check_slug("engine", value)?;
    if RESERVED_ENGINE_SELECTORS.contains(&value.as_str()) {
        return Err(DescriptorError::ReservedEngineId(value));
    }
    Ok(value)
}

fn check_format_id(value: String) -> Result<String, DescriptorError> {
    check_slug("format", value)
}

fn check_profile_id(value: String) -> Result<String, DescriptorError> {
    check_slug("profile", value)
}

fn check_model_id(value: String) -> Result<String, DescriptorError> {
    let valid = !value.is_empty()
        && value.len() <= MAX_MODEL_ID_LEN
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:/+-".contains(&b));
    if valid {
        Ok(value)
    } else {
        Err(DescriptorError::InvalidModelId(value))
    }
}

fn check_weights_id(value: String) -> Result<String, DescriptorError> {
    let valid = value
        .strip_prefix(SHA256_PREFIX)
        .is_some_and(|hex| hex.len() == SHA256_HEX_LEN && is_lowercase_hex(hex));
    if valid {
        Ok(value)
    } else {
        Err(DescriptorError::InvalidWeightsId(value))
    }
}

string_id!(
    /// An engine ID. Never one of [`RESERVED_ENGINE_SELECTORS`].
    EngineId,
    check_engine_id
);
string_id!(FormatId, check_format_id);
string_id!(ProfileId, check_profile_id);
string_id!(
    /// A canonical model ID: 1 to 256 ASCII letters, digits or `._:/+-`.
    ModelId,
    check_model_id
);
string_id!(
    /// A complete SHA-256 weights digest, written `sha256:` and 64 lowercase hex digits.
    WeightsId,
    check_weights_id
);

impl WeightsId {
    /// The 64 lowercase hex digits after the `sha256:` prefix.
    #[must_use]
    pub fn hex_digest(&self) -> &str {
        &self.0[SHA256_PREFIX.len()..]
    }
}

/// The 4 to 64 byte prefix every file of a format starts with at byte zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct MagicHex(Vec<u8>);

impl MagicHex {
    #[must_use = "the parsed magic or the reason it was rejected"]
    pub fn parse(value: &str) -> Result<Self, DescriptorError> {
        Self::try_from(value.to_owned())
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }

    /// Whether `header`, read from byte zero of a file, begins with this magic.
    #[must_use]
    pub fn matches(&self, header: &[u8]) -> bool {
        header.starts_with(&self.0)
    }
}

impl TryFrom<String> for MagicHex {
    type Error = DescriptorError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        // `hex` also accepts uppercase digits; the contract allows only lowercase.
        let bytes = is_lowercase_hex(&value)
            .then(|| hex::decode(&value).ok())
            .flatten()
            .filter(|bytes| (MIN_MAGIC_BYTES..=MAX_MAGIC_BYTES).contains(&bytes.len()));
        bytes.map(Self).ok_or(DescriptorError::InvalidMagic(value))
    }
}

impl From<MagicHex> for String {
    fn from(magic: MagicHex) -> Self {
        hex::encode(magic.0)
    }
}
