use std::ffi::CStr;

use anyhow::Result;
use skippy_ffi::Error as RawError;

use crate::Status;

pub(crate) fn format_skippy_error(status: Status, message: &str) -> String {
    if message.is_empty() {
        format!("{:?}: native runtime returned no error detail", status)
    } else {
        format!("{:?}: {}", status, message)
    }
}

/// A failed native call, keeping its `Status` so callers can classify the
/// failure without parsing the rendered message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeError {
    pub status: Status,
    pub message: String,
}

impl std::fmt::Display for NativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&format_skippy_error(self.status, &self.message))
    }
}

impl std::error::Error for NativeError {}

impl NativeError {
    /// Finds the native failure anywhere in an error chain, including where it
    /// was attached as context, as `with_last_native_error` does.
    pub fn find(error: &anyhow::Error) -> Option<&NativeError> {
        error.downcast_ref::<NativeError>().or_else(|| {
            error
                .chain()
                .find_map(|cause| cause.downcast_ref::<NativeError>())
        })
    }
}

/// Codec whose Rust-side KV archive validation or decode failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvArchiveCodecKind {
    CacheGen,
    TurboQuant,
}

impl KvArchiveCodecKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::CacheGen => "cachegen",
            Self::TurboQuant => "turboquant",
        }
    }
}

/// A Rust-side KV archive decode, header, or descriptor validation failure
/// raised outside native FFI import calls.
///
/// Kept as a typed error in the `anyhow` chain so callers can classify corrupt
/// CacheGen and TurboQuant archives deterministically without inspecting error
/// strings.
#[derive(Debug)]
pub struct KvArchiveDecodeError {
    pub codec: KvArchiveCodecKind,
    pub source: anyhow::Error,
}

impl KvArchiveDecodeError {
    pub fn new(codec: KvArchiveCodecKind, source: anyhow::Error) -> Self {
        Self { codec, source }
    }

    /// Finds a `KvArchiveDecodeError` anywhere in an error chain.
    pub fn find(error: &anyhow::Error) -> Option<&KvArchiveDecodeError> {
        error.downcast_ref::<KvArchiveDecodeError>().or_else(|| {
            error
                .chain()
                .find_map(|cause| cause.downcast_ref::<KvArchiveDecodeError>())
        })
    }
}

impl std::fmt::Display for KvArchiveDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} archive decode failed", self.codec.as_str())
    }
}

impl std::error::Error for KvArchiveDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&*self.source)
    }
}

pub(crate) fn ensure_ok(status: Status, error: *mut RawError) -> Result<()> {
    if status == Status::Ok {
        free_error(error);
        Ok(())
    } else {
        let message = error_message(error);
        free_error(error);
        Err(anyhow::Error::new(NativeError { status, message }))
    }
}

fn error_message(error: *mut RawError) -> String {
    if error.is_null() {
        return String::new();
    }

    let message = unsafe { (*error).message };
    if message.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    }
}

pub(crate) fn free_error(error: *mut RawError) {
    if !error.is_null() {
        unsafe {
            skippy_ffi::skippy_error_free(error);
        }
    }
}
