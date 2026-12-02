//! How many generations share the scheduler worker.
//!
//! Native MTP drafts, verifies and repairs each lane as its own runtime
//! operation, so lanes that speculate together run one after another on the
//! worker instead of in one batch. A generation claims a lane for its whole
//! life and reads how many others held one when it started.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Default)]
pub(crate) struct GenerationLanes(Arc<AtomicUsize>);

impl GenerationLanes {
    pub(crate) fn claim(&self) -> GenerationLaneClaim {
        let others = self.0.fetch_add(1, Ordering::AcqRel);
        GenerationLaneClaim {
            lanes: Arc::clone(&self.0),
            others,
        }
    }
}

/// One generation's lane, released when dropped.
pub(crate) struct GenerationLaneClaim {
    lanes: Arc<AtomicUsize>,
    others: usize,
}

impl GenerationLaneClaim {
    /// Whether another generation held a lane when this one claimed its own.
    pub(crate) fn shared(&self) -> bool {
        self.others > 0
    }
}

impl Drop for GenerationLaneClaim {
    fn drop(&mut self) {
        self.lanes.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lone_generation_does_not_share_the_worker() {
        let lanes = GenerationLanes::default();
        assert!(!lanes.claim().shared());
    }

    #[test]
    fn a_generation_that_starts_beside_another_shares_the_worker() {
        let lanes = GenerationLanes::default();
        let first = lanes.claim();
        let second = lanes.claim();
        assert!(!first.shared());
        assert!(second.shared());
    }

    #[test]
    fn a_released_lane_no_longer_counts() {
        let lanes = GenerationLanes::default();
        drop(lanes.claim());
        assert!(!lanes.claim().shared());
    }
}
