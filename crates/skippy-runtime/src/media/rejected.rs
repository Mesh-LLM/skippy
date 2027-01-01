//! The error for media a request is not allowed to send.
//!
//! Media past the size limits, or that does not decode, fails in the runtime,
//! after the request has been accepted. Callers tell this error apart from
//! runtime failures so the client gets an invalid-request response rather than
//! a server error it might retry.

use std::fmt;

/// A media part did not decode, or a request's media exceeded a limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaRejected(String);

impl MediaRejected {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for MediaRejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MediaRejected {}

#[cfg(test)]
mod tests {
    use super::super::{MediaProjector, MediaProjectorId, tokenize_media};
    use super::MediaRejected;
    use crate::MediaInput;

    #[test]
    fn media_that_does_not_decode_is_rejected() {
        crate::test_support::require_native_runtime();
        // Decoding an image never reads the projector.
        let projector = MediaProjector {
            id: MediaProjectorId::next(),
            raw: std::ptr::null_mut(),
            marker: String::new(),
        };
        // A valid 1x1 WebP, a format the native decoder is built without.
        let webp =
            b"RIFF\x1a\0\0\0WEBPVP8L\x0d\0\0\0\x2f\0\0\0\x10\x07\x10\x11\x11\x88\x88\xfe\x07\0";
        for bytes in [Vec::new(), b"not an image".to_vec(), webp.to_vec()] {
            let Err(error) = tokenize_media(&projector, "hi", &[MediaInput { bytes }]) else {
                panic!("media that does not decode must be refused");
            };
            assert!(error.downcast_ref::<MediaRejected>().is_some(), "{error:#}");
        }
    }
}
