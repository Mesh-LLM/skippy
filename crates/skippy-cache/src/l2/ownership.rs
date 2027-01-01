//! Segment ownership is independent of admission order and LRU recency.
use std::collections::HashSet;

use super::{ExactStatePayloadMirror, L2Inner, L2Tier};

impl ExactStatePayloadMirror {
    /// Preserve first occurrence order for journal and release operations.
    pub(super) fn segment_digests(&self) -> impl Iterator<Item = &str> {
        let mut seen = HashSet::with_capacity(self.layout().segments.len());
        self.layout()
            .segments
            .iter()
            .map(|(key, _)| key.as_str())
            .filter(move |key| seen.insert(*key))
    }

    pub(super) fn references(&self, digest: &str) -> bool {
        self.layout().segments.iter().any(|(key, _)| key == digest)
    }
}

impl L2Tier {
    /// The lowest live cache key owns each distinct pooled segment. Visit
    /// layouts once in that order, including during rollback when a handle
    /// can temporarily have no owner. Repeated ranges cost nothing extra.
    pub(super) fn recompute_all_charges(inner: &mut L2Inner) {
        let mut entries: Vec<_> = inner.map.iter_mut().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut charged = HashSet::with_capacity(inner.segments.len());
        for (_, entry) in entries {
            entry.charge_bytes = entry
                .payload
                .layout()
                .segments
                .iter()
                .filter(|(digest, _)| charged.insert(digest.as_str()))
                .filter_map(|(digest, _)| inner.segments.get(digest))
                .map(|handle| handle.bytes.len() as u64)
                .sum();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l2::{ExactStatePayloadKind, L2Layout};

    #[test]
    fn repeated_windows_keep_first_wire_order() {
        let mirror = ExactStatePayloadMirror::FullState {
            layout: L2Layout {
                payload_kind: ExactStatePayloadKind::FullState,
                total_bytes: 4,
                kv_bytes: 4,
                recurrent_bytes: 0,
                kv_desc_json: None,
                segments: vec![
                    ("z".into(), 0..1),
                    ("a".into(), 1..2),
                    ("z".into(), 2..3),
                    ("m".into(), 3..4),
                ],
            },
        };
        assert!(mirror.segment_digests().eq(["z", "a", "m"]));
        assert!(mirror.references("a"));
        assert!(!mirror.references("b"));
    }
}
