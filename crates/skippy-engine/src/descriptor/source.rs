use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

use super::DescriptorError;
use super::ids::{is_lowercase_hex, string_id};

const MAX_REPO_WORD_LEN: usize = 96;
const COMMIT_HEX_LEN: usize = 40;
const MAX_FILE_LEN: usize = 256;

/// Where a model's file is published: one file at one commit of a Hugging
/// Face model repository.
///
/// This is a location, not evidence. [`Model::weights_id`](super::Model) is
/// what a fetched file has to match.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSource {
    pub repo: SourceRepo,
    pub revision: SourceRevision,
    pub file: SourceFile,
    /// Exact length of the file.
    pub size_bytes: NonZeroU64,
}

string_id!(
    /// A Hugging Face model repository, written `owner/name`.
    SourceRepo,
    check_repo
);
string_id!(
    /// A full commit ID: 40 lowercase hex digits. A branch or tag can move to
    /// other bytes, so neither is accepted.
    SourceRevision,
    check_revision
);
string_id!(
    /// A file's path inside its repository, with `/` between folders.
    SourceFile,
    check_file
);

/// Whether `word` reads the same in a URL and in a file name: ASCII letters,
/// digits, `.`, `_`, `-` and the characters of `also`, with no leading `.` or
/// `-`, no trailing `.` and no `..`.
fn is_plain_word(word: &str, also: &[u8]) -> bool {
    !word.is_empty()
        && word
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b) || also.contains(&b))
        && !word.starts_with(['.', '-'])
        && !word.ends_with('.')
        && !word.contains("..")
}

/// Hugging Face caches join owner and name with `--`, so neither may hold it.
fn is_repo_word(word: &str) -> bool {
    word.len() <= MAX_REPO_WORD_LEN && is_plain_word(word, b"") && !word.contains("--")
}

fn checked(field: &'static str, value: String, valid: bool) -> Result<String, DescriptorError> {
    if valid {
        Ok(value)
    } else {
        Err(DescriptorError::InvalidSource { field, value })
    }
}

fn check_repo(value: String) -> Result<String, DescriptorError> {
    let valid = value
        .split_once('/')
        .is_some_and(|(owner, name)| is_repo_word(owner) && is_repo_word(name));
    checked("repo", value, valid)
}

fn check_revision(value: String) -> Result<String, DescriptorError> {
    let valid = value.len() == COMMIT_HEX_LEN && is_lowercase_hex(&value);
    checked("revision", value, valid)
}

fn check_file(value: String) -> Result<String, DescriptorError> {
    let valid =
        value.len() <= MAX_FILE_LEN && value.split('/').all(|word| is_plain_word(word, b"+"));
    checked("file", value, valid)
}
