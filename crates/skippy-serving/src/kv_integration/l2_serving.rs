use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use skippy_cache::{L2Hit, L2Origin, L2Stats, L2Tier, l2_cache_key};

use super::{ExactStateExtra, PrefillKvIdentity};

const PROMOTION_MAX_BYTES: u64 = 64 * 1024 * 1024;
const RESTORE_WORTH_TOKENS: u64 = 4_096;
const SECOND_HIT_WINDOW: Duration = Duration::from_secs(10 * 60);
const MAX_PROMOTION_OBSERVATIONS: usize = 4_096;

#[derive(Clone, Copy)]
struct PromotionObservation {
    first_seen: Instant,
    hits: u8,
    terminal: bool,
}

/// Stage-scoped view of the host-RAM tier. The identities are fixed when the
/// model loads, so every lookup and promotion uses the same numerical boundary
/// as L3 without exposing model or prompt fingerprints in telemetry.
#[derive(Clone)]
pub(crate) struct StageL2 {
    tier: Arc<L2Tier>,
    model_identity: String,
    state_identity: String,
    promotions: Arc<Mutex<HashMap<String, PromotionObservation>>>,
}

impl StageL2 {
    pub(crate) fn new(budget_bytes: u64, model_identity: String, state_identity: String) -> Self {
        Self {
            tier: Arc::new(L2Tier::new(budget_bytes)),
            model_identity,
            state_identity,
            promotions: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub(super) fn tier(&self) -> &Arc<L2Tier> {
        &self.tier
    }

    pub(crate) fn get(
        &self,
        identity: &PrefillKvIdentity,
        location: &skippy_cache::L3Location,
    ) -> Option<(String, L2Hit)> {
        let token_count = usize::try_from(location.token_count).ok()?;
        let tokens = identity.token_ids.get(..token_count)?;
        let key = self.cache_key(&identity.namespace, tokens);
        let hit = self.tier.get(&key)?;
        if hit.token_count == 0
            || hit.token_count != location.token_count
            || hit.payload_digest != location.manifest_key
        {
            self.remove(&key);
            return None;
        }
        Some((key, hit))
    }

    pub(crate) fn remove(&self, key: &str) {
        let _ = self.tier.remove(key);
    }

    pub(crate) fn invalidate_digest(&self, payload_digest: &str) {
        let _ = self.tier.remove_by_digest(payload_digest);
    }

    pub(crate) fn consider_l3_fill(
        &self,
        manifest_key: &str,
        token_count: u64,
        payload_bytes: u64,
    ) -> bool {
        self.should_promote(manifest_key, token_count, payload_bytes)
    }

    pub(crate) fn promote(
        &self,
        namespace: &str,
        tokens: &[i32],
        expected_payload_digest: &str,
        payload: &skippy_cache::ExactStatePayload,
        extra: &ExactStateExtra,
    ) -> bool {
        let key = self.cache_key(namespace, tokens);
        let kv_desc_json = extra
            .kv_desc
            .as_ref()
            .and_then(|desc| serde_json::to_string(desc).ok());
        let admitted = self
            .tier
            .admit_manifest_payload(
                key,
                tokens.len() as u64,
                expected_payload_digest,
                None,
                payload,
                kv_desc_json,
                L2Origin::FromL3,
            )
            .is_ok();
        if let Some(observation) = self
            .promotions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(expected_payload_digest)
        {
            observation.terminal = true;
        }
        admitted
    }

    pub(crate) fn stats(&self) -> L2Stats {
        self.tier.stats()
    }

    fn cache_key(&self, namespace: &str, tokens: &[i32]) -> String {
        l2_cache_key(
            &self.model_identity,
            &self.state_identity,
            namespace,
            tokens,
        )
    }

    fn should_promote(&self, manifest_key: &str, token_count: u64, payload_bytes: u64) -> bool {
        let now = Instant::now();
        let mut observations = self
            .promotions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        observations.retain(|_, observation| {
            now.saturating_duration_since(observation.first_seen) <= SECOND_HIT_WINDOW
        });
        if observations.len() >= MAX_PROMOTION_OBSERVATIONS
            && !observations.contains_key(manifest_key)
            && let Some(oldest) = observations
                .iter()
                .min_by(|left, right| {
                    left.1
                        .first_seen
                        .cmp(&right.1.first_seen)
                        .then_with(|| left.0.cmp(right.0))
                })
                .map(|(key, _)| key.clone())
        {
            observations.remove(&oldest);
        }
        let observation =
            observations
                .entry(manifest_key.to_string())
                .or_insert(PromotionObservation {
                    first_seen: now,
                    hits: 0,
                    terminal: false,
                });
        if observation.terminal {
            return false;
        }
        observation.hits = observation.hits.saturating_add(1);
        if payload_bytes > PROMOTION_MAX_BYTES {
            observation.terminal = true;
            return false;
        }
        // Keep the observation eligible until the worker has attempted the
        // promotion. If the bounded worker queue drops this fill, the next L3
        // restore may retry instead of suppressing the entry for ten minutes.
        token_count >= RESTORE_WORTH_TOKENS || observation.hits >= 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(tokens: Vec<i32>) -> PrefillKvIdentity {
        PrefillKvIdentity {
            identity: crate::kv_proto::PageIdentity::default(),
            page_id: "page".to_string(),
            namespace: "namespace".to_string(),
            token_ids: tokens,
        }
    }

    fn location(token_count: u64, manifest_key: String) -> skippy_cache::L3Location {
        skippy_cache::L3Location {
            namespace_key: "namespace-key".to_string(),
            prefix_key: "prefix-key".to_string(),
            token_count,
            manifest_key,
            kv_desc_json: None,
            kv_bytes: 0,
            native_kv_passthrough: false,
            kv_archive: None,
            kv_decoded_bytes: 0,
            manifest_version: skippy_cache::MANIFEST_VERSION,
        }
    }

    #[test]
    fn second_l3_fill_promotes_and_serves_the_located_prefix() {
        let l2 = StageL2::new(1 << 20, "model".to_string(), "state".to_string());
        let bytes = vec![7; 128];
        let digest = skippy_cache::segment_digest(&bytes);
        let payload = skippy_cache::ExactStatePayload::full_state(bytes);
        let identity = identity(vec![1, 2, 3, 4]);
        let location = location(3, digest.clone());

        assert!(!l2.consider_l3_fill(&digest, 3, payload.byte_len()));
        assert!(l2.consider_l3_fill(&digest, 3, payload.byte_len()));
        assert!(l2.promote(
            &identity.namespace,
            &identity.token_ids[..3],
            &digest,
            &payload,
            &ExactStateExtra { kv_desc: None },
        ));
        assert!(!l2.consider_l3_fill(&digest, 3, payload.byte_len()));

        let (_, hit) = l2
            .get(&identity, &location)
            .expect("longer query should hit the located L3 prefix mirror");
        assert_eq!(hit.token_count, 3);
        assert_eq!(hit.payload_digest, digest);
    }

    #[test]
    fn restart_class_prefix_promotes_on_first_fill_but_oversized_payload_does_not() {
        let l2 = StageL2::new(1 << 20, "model".to_string(), "state".to_string());
        assert!(l2.consider_l3_fill("restart", RESTORE_WORTH_TOKENS, 1 << 20));
        assert!(!l2.consider_l3_fill("oversized", RESTORE_WORTH_TOKENS, PROMOTION_MAX_BYTES + 1,));
        assert!(!l2.consider_l3_fill("oversized", RESTORE_WORTH_TOKENS, PROMOTION_MAX_BYTES,));
    }

    #[test]
    fn a_changed_durable_digest_invalidates_the_mirror() {
        let l2 = StageL2::new(1 << 20, "model".to_string(), "state".to_string());
        let bytes = vec![7; 128];
        let digest = skippy_cache::segment_digest(&bytes);
        let payload = skippy_cache::ExactStatePayload::full_state(bytes);
        let identity = identity(vec![1, 2, 3]);
        assert!(l2.promote(
            &identity.namespace,
            &identity.token_ids,
            &digest,
            &payload,
            &ExactStateExtra { kv_desc: None },
        ));

        let changed = location(3, skippy_cache::segment_digest(b"changed"));
        assert!(l2.get(&identity, &changed).is_none());
        assert_eq!(l2.stats().entries, 0);
    }

    #[test]
    fn chained_manifest_key_promotes_and_serves_warm_l2_hits() {
        let l2 = StageL2::new(1 << 20, "model".to_string(), "state".to_string());
        let bytes = vec![0xAB; 256];
        let seg_digest = skippy_cache::segment_digest(&bytes);
        let parent_digest = skippy_cache::segment_digest(b"parent-prefix");
        let chained_key =
            skippy_cache::chained_payload_digest(&parent_digest, 3, [(0, seg_digest.as_str())])
                .expect("valid chained manifest digest");
        assert_ne!(chained_key, seg_digest);

        let payload = skippy_cache::ExactStatePayload::full_state(bytes);
        let identity = identity(vec![10, 20, 30, 40]);
        let location = location(3, chained_key.clone());

        assert!(l2.promote(
            &identity.namespace,
            &identity.token_ids[..3],
            &chained_key,
            &payload,
            &ExactStateExtra { kv_desc: None },
        ));
        let (_, hit) = l2
            .get(&identity, &location)
            .expect("chained v5 manifest key must hit L2 on subsequent warm restore");
        assert_eq!(hit.token_count, 3);
        assert_eq!(hit.payload_digest, chained_key);
    }
}
