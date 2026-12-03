use crate::frontend::generation::{InferenceGenerationIds, StageOpenAiBackend};
use std::sync::LazyLock;

/// When a finished local generation drops its session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend) enum SessionRelease {
    /// Before the generation returns, so the response waits for the
    /// checkpoints the request queued and for the session drop.
    BeforeResponse,
    /// After a streamed response has ended, while the request still holds its
    /// admission, so the lane cannot serve another request before the drop.
    AfterResponse,
}

impl SessionRelease {
    /// Off by default. `SKIPPY_RELEASE_SESSION_AFTER_RESPONSE=1` ends a
    /// streamed response before its end-of-request checkpoint and session drop.
    pub(in crate::frontend) fn configured() -> Self {
        static CONFIGURED: LazyLock<SessionRelease> = LazyLock::new(|| {
            SessionRelease::from_setting(
                std::env::var("SKIPPY_RELEASE_SESSION_AFTER_RESPONSE")
                    .ok()
                    .as_deref(),
            )
        });
        *CONFIGURED
    }

    pub(super) fn from_setting(setting: Option<&str>) -> Self {
        match setting {
            Some("1") => Self::AfterResponse,
            _ => Self::BeforeResponse,
        }
    }
}

/// A finished generation's session. Dropping it drops the session on the
/// iteration worker, after every runtime operation queued before it (the
/// request's checkpoints), and waits for that drop.
#[must_use = "dropping it releases the session; hold it until the response has ended"]
pub(in crate::frontend) struct HeldLocalSession {
    backend: StageOpenAiBackend,
    session_id: String,
    ids: InferenceGenerationIds,
}

impl HeldLocalSession {
    pub(in crate::frontend) fn new(
        backend: StageOpenAiBackend,
        session_id: String,
        ids: InferenceGenerationIds,
    ) -> Self {
        Self {
            backend,
            session_id,
            ids,
        }
    }
}

impl Drop for HeldLocalSession {
    fn drop(&mut self) {
        self.backend
            .cleanup_local_generation_session(&self.session_id, &self.ids);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_turns_release_after_response_on() {
        assert_eq!(
            SessionRelease::from_setting(None),
            SessionRelease::BeforeResponse
        );
        for setting in ["0", "", "true", "yes", " 1"] {
            assert_eq!(
                SessionRelease::from_setting(Some(setting)),
                SessionRelease::BeforeResponse,
                "{setting:?}"
            );
        }
        assert_eq!(
            SessionRelease::from_setting(Some("1")),
            SessionRelease::AfterResponse
        );
    }
}
