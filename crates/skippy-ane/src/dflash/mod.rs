//! Conversion and stateful Core ML execution for paired DFlash drafts.

#[cfg(feature = "conversion")]
pub mod conversion;
pub(crate) mod gguf_rows;
pub mod profile;
mod types;

#[cfg(any(feature = "conversion", target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum EmbeddingGguf {
    Draft,
    Target,
}

#[cfg(target_os = "macos")]
mod runtime;

pub use crate::{AnePoolConfig, AnePoolPolicy, AneRunnerPoolCapacity, AppleSiliconChipClass};
pub use gguf_rows::{GgufOutputHeadProjector, OutputHeadProjector};
#[cfg(all(target_os = "macos", feature = "conversion"))]
pub use runtime::PairedGguf;
#[cfg(all(target_os = "macos", feature = "ane-scheduler"))]
pub use runtime::schedule_ane_grant;
#[cfg(target_os = "macos")]
pub use runtime::{
    AneBodyOutcome, AneBodyProposal, AneCancelledBeforeMutation, AneDraft, AneProposal,
    BatchedBodyRequest, CancellationToken as AneCancellationToken, PendingAneOutput,
    PendingAneProposal,
};
pub use types::{AtomicLaneGeneration, BucketRows, ContextSize, LaneGeneration};

#[cfg(all(test, target_os = "macos", feature = "conversion"))]
fn max_abs_error(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    assert!(!lhs.is_empty());
    assert!(
        lhs.iter().chain(rhs).all(|v| v.is_finite()),
        "non-finite ANE comparison"
    );
    lhs.iter()
        .zip(rhs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}
