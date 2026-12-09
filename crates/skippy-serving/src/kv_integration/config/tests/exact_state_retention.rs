use super::*;
use crate::kv_integration::RadixResidentEntry;

#[test]
fn exact_state_retention_floor_survives_a_hard_cap_blind_to_recurrent_state() {
    // Regression: the byte limits are derived from attention KV metadata,
    // so hybrid snapshots (recurrent state the estimate cannot see) can
    // push the retained working set past the hard cap. The retention floor
    // must keep every concurrent session's entry; collapsing to a single
    // entry made sessions evict each other on every request.
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    let budget = StorageBudget::new();
    // Each snapshot is 32 bytes; four of them (128) exceed the hard cap
    // of 80 even though each individually fits the 8x headroom.
    let oversized_for_attention_estimate = limits(10, 80);
    for index in 0..4 {
        store_exact_radix_record(
            &radix,
            &blobs,
            512,
            oversized_for_attention_estimate,
            None,
            None,
            pending(
                &format!("session-{index}"),
                &[1, index + 2],
                &distinct_payload(index as u8, 32),
                &budget,
            ),
        )
        .unwrap();
    }
    // Distinct blocks, so the retained set really is past the hard cap and
    // the pre-floor policy would have evicted down to one entry.
    assert!(blobs.lock().unwrap().physical_bytes() > 80);
    let mut radix = radix.lock().unwrap();
    assert_eq!(radix.stats().recurrent_entries, 4);
    for index in 0..4 {
        assert!(
            radix.lookup_recurrent("model", &[1, index + 2]).is_some(),
            "session {index} must retain its exact-state entry"
        );
    }
}

/// Payload bytes that dedupe into distinct 4-byte blocks per `seed`.
///
/// Seeds 0..7 map to disjoint 32-byte ranges: a wrapped `seed * 64` used to
/// alias seed 4 onto seed 0, which deduped the fifth snapshot's blocks and
/// removed the byte pressure this helper exists to create.
fn distinct_payload(seed: u8, len: usize) -> Vec<u8> {
    let base = (seed % 4) * 64 + 32 * (seed / 4);
    (0..len)
        .map(|offset| base.wrapping_add(offset as u8))
        .collect()
}

fn store_sessions(
    radix: &Mutex<UnifiedRadixCache<RadixResidentEntry, RadixExactEntry>>,
    blobs: &Mutex<CacheBlobStore>,
    limits: ExactStateByteLimits,
    sessions: &[(&str, &[i32], u8)],
) {
    let budget = StorageBudget::new();
    for (page, tokens, seed) in sessions {
        store_exact_radix_record(
            radix,
            blobs,
            512,
            limits,
            None,
            None,
            pending(page, tokens, &distinct_payload(*seed, 32), &budget),
        )
        .unwrap();
    }
}

fn store_with_retention(
    radix: &Mutex<UnifiedRadixCache<RadixResidentEntry, RadixExactEntry>>,
    blobs: &Mutex<CacheBlobStore>,
    max_entries: usize,
    limits: ExactStateByteLimits,
    entries: &[(&str, &[i32], u8, u64)],
) {
    let budget = StorageBudget::new();
    for (page, tokens, seed, retention_priority) in entries {
        let mut record = pending(page, tokens, &distinct_payload(*seed, 32), &budget);
        record.retention_priority = *retention_priority;
        store_exact_radix_record(radix, blobs, max_entries, limits, None, None, record).unwrap();
    }
}

/// `PrefillKvIdentity::exact_state_retention_priority`: post-decode
/// continuations rank below the shared prefill boundaries.
const CONTINUATION: u64 = 0;
const SHARED_BOUNDARY: u64 = 1;

#[test]
fn post_decode_continuations_leave_before_shared_boundaries_under_entry_pressure() {
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    store_with_retention(
        &radix,
        &blobs,
        3,
        limits(0, 0),
        &[
            ("shared", &[1, 2], 0, SHARED_BOUNDARY),
            ("a-decode", &[1, 2, 3], 1, CONTINUATION),
            ("b-decode", &[1, 2, 4], 2, CONTINUATION),
            ("c-decode", &[1, 2, 5], 3, CONTINUATION),
        ],
    );
    let mut radix = radix.lock().unwrap();
    assert!(
        radix.lookup_recurrent("model", &[1, 2, 6]).is_some(),
        "a sibling branching at the shared boundary must still hit it"
    );
    assert!(
        radix.recurrent_exact("model", &[1, 2, 3]).is_none(),
        "the oldest continuation leaves first"
    );
    for tokens in [&[1, 2, 4][..], &[1, 2, 5]] {
        assert!(radix.recurrent_exact("model", tokens).is_some());
    }
}

#[test]
fn post_decode_continuations_leave_before_shared_boundaries_under_byte_pressure() {
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    // An explicit ceiling of three snapshots. The hard pass reclaims
    // superseded checkpoints first; the boundary and its first continuation
    // are both superseded by the longer continuation.
    let ceiling = ExactStateByteLimits {
        soft_bytes: 0,
        hard_bytes: 3 * 32,
        hard_is_explicit: true,
    };
    store_with_retention(
        &radix,
        &blobs,
        512,
        ceiling,
        &[
            ("shared", &[1, 2], 0, SHARED_BOUNDARY),
            ("a-decode", &[1, 2, 3], 1, CONTINUATION),
            ("a-decode-2", &[1, 2, 3, 4], 2, CONTINUATION),
            ("b", &[7, 8], 3, CONTINUATION),
        ],
    );
    let mut radix = radix.lock().unwrap();
    assert!(
        radix.lookup_recurrent("model", &[1, 2, 6]).is_some(),
        "the superseded shared boundary survives"
    );
    assert!(
        radix.recurrent_exact("model", &[1, 2, 3]).is_none(),
        "the superseded continuation is reclaimed first"
    );
    assert_eq!(blobs.lock().unwrap().physical_bytes(), 3 * 32);
}

#[test]
fn explicit_exact_budget_stays_a_strict_ceiling_past_the_retention_floor() {
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    let explicit_ceiling = ExactStateByteLimits {
        soft_bytes: 10,
        hard_bytes: 40,
        hard_is_explicit: true,
    };
    store_sessions(
        &radix,
        &blobs,
        explicit_ceiling,
        &[
            ("a", &[1, 2], 0),
            ("b", &[1, 3], 1),
            ("c", &[1, 4], 2),
            ("d", &[1, 5], 3),
        ],
    );
    // One indivisible 32-byte snapshot fits the ceiling; a second does not.
    assert_eq!(radix.lock().unwrap().stats().recurrent_entries, 1);
    assert!(blobs.lock().unwrap().physical_bytes() <= 40);
}

#[test]
fn explicit_exact_budget_evicts_a_continuation_when_its_parent_is_leased() {
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    let explicit_ceiling = ExactStateByteLimits {
        soft_bytes: 10,
        hard_bytes: 40,
        hard_is_explicit: true,
    };
    let checkpoint = [1, 2];
    let continuation = [1, 2, 3];
    store_sessions(&radix, &blobs, explicit_ceiling, &[("a", &checkpoint, 0)]);
    radix
        .lock()
        .unwrap()
        .acquire_recurrent("model", &checkpoint)
        .unwrap();
    store_sessions(
        &radix,
        &blobs,
        explicit_ceiling,
        &[("a-continued", &continuation, 1)],
    );

    let mut radix = radix.lock().unwrap();
    assert_eq!(radix.stats().recurrent_entries, 1);
    assert!(radix.recurrent_exact("model", &continuation).is_none());
    assert!(radix.release_recurrent("model", &checkpoint));
    assert_eq!(blobs.lock().unwrap().physical_bytes(), 32);
}

#[test]
fn unbounded_byte_limits_keep_every_entry_the_entry_limit_allows() {
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    store_sessions(
        &radix,
        &blobs,
        limits(0, 0),
        &[
            ("a", &[1, 2], 0),
            ("b", &[1, 3], 1),
            ("c", &[1, 4], 2),
            ("d", &[1, 5], 3),
            ("e", &[1, 6], 4),
        ],
    );
    assert_eq!(radix.lock().unwrap().stats().recurrent_entries, 5);
}

#[test]
fn retention_floor_keeps_each_sessions_latest_continuation() {
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    // Session A stores a prefill and a post-decode checkpoint between the
    // other sessions' prefills. Five snapshots exceed the derived hard
    // cap; the superseded prefill must go, not another session's only one.
    store_sessions(
        &radix,
        &blobs,
        limits(10, 80),
        &[
            ("a-prefill", &[1, 2], 0),
            ("b", &[1, 3], 1),
            ("a-decode", &[1, 2, 9, 9], 2),
            ("c", &[1, 4], 3),
            ("d", &[1, 5], 4),
        ],
    );
    let mut radix = radix.lock().unwrap();
    assert!(radix.lookup_recurrent("model", &[1, 2]).is_none());
    for tokens in [&[1, 2, 9, 9][..], &[1, 3], &[1, 4], &[1, 5]] {
        assert!(
            radix.lookup_recurrent("model", tokens).is_some(),
            "latest continuation {tokens:?} must survive"
        );
    }
}

#[test]
fn entry_limit_keeps_a_matched_checkpoint_over_a_colder_conversation() {
    // Count pressure follows use, not prefix position: a matched checkpoint
    // may still be the only reusable entry for sibling branches that
    // diverge at it, so a colder conversation's entry leaves first even
    // when a longer checkpoint extends the matched one.
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    let budget = StorageBudget::new();
    let limits = limits(0, 0);
    let store = |page, tokens, seed| {
        store_exact_radix_record(
            &radix,
            &blobs,
            4,
            limits,
            None,
            None,
            pending(page, tokens, &distinct_payload(seed, 32), &budget),
        )
        .unwrap();
    };
    store("a-prefill", &[1, 2], 0);
    store("b", &[1, 3], 1);
    store("c", &[1, 4], 2);
    store("d", &[1, 5], 3);
    radix
        .lock()
        .unwrap()
        .lookup_recurrent("model", &[1, 2])
        .unwrap();
    store("a-continued", &[1, 2, 9], 4);

    let mut radix = radix.lock().unwrap();
    assert!(
        radix.recurrent_exact("model", &[1, 2]).is_some(),
        "the just-matched checkpoint must survive its conversation extending past it"
    );
    assert!(
        radix.recurrent_exact("model", &[1, 3]).is_none(),
        "the coldest conversation leaves first"
    );
    for tokens in [&[1, 2, 9][..], &[1, 4], &[1, 5]] {
        assert!(radix.recurrent_exact("model", tokens).is_some());
    }
}

#[test]
fn entry_limit_keeps_a_fresh_branch_point_over_a_colder_conversation() {
    // Flash Next AgentX replay shape: a request records its shared-boundary
    // checkpoint and then its own post-decode continuation extends past
    // it. The boundary must survive while an older, unused conversation
    // entry is available to evict instead, because the next sibling
    // request matches exactly that boundary.
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    let budget = StorageBudget::new();
    let limits = limits(0, 0);
    let store = |page, tokens, seed| {
        store_exact_radix_record(
            &radix,
            &blobs,
            4,
            limits,
            None,
            None,
            pending(page, tokens, &distinct_payload(seed, 32), &budget),
        )
        .unwrap();
    };
    store("b", &[1, 3], 1);
    store("c", &[1, 4], 2);
    store("d", &[1, 5], 3);
    store("a-shared", &[1, 2], 0);
    store("a-decode", &[1, 2, 9], 4);

    let mut radix = radix.lock().unwrap();
    assert!(
        radix.lookup_recurrent("model", &[1, 2, 6]).is_some(),
        "a sibling branch diverging at the shared boundary must still hit it"
    );
    assert!(
        radix.recurrent_exact("model", &[1, 3]).is_none(),
        "the older conversation leaves before the fresh boundary"
    );
}

#[test]
fn soft_pressure_keeps_a_branch_point_sibling_conversations_still_match() {
    // Regression: the attention-derived soft cap sits below one indivisible
    // snapshot, so the soft pass runs on every insert. Evicting superseded
    // checkpoints under it removed the shared-prefix checkpoint the moment
    // its own conversation extended past it, and every sibling branch that
    // diverges at that prefix lost its only reusable entry. Recency and
    // the floor bound the soft pass; only the hard ceiling may reclaim
    // superseded entries ahead of recency.
    let radix = Mutex::new(UnifiedRadixCache::new());
    let blobs = Mutex::new(CacheBlobStore::new(4));
    let budget = StorageBudget::new();
    // The soft cap is below one 32-byte snapshot, so the catalog is over it
    // from the first insert; a zero hard cap disables the hard pass.
    let always_over_soft = limits(10, 0);
    let store = |page, tokens, seed| {
        store_exact_radix_record(
            &radix,
            &blobs,
            512,
            always_over_soft,
            None,
            None,
            pending(page, tokens, &distinct_payload(seed, 32), &budget),
        )
        .unwrap();
    };
    // Conversations b and c branch off the shared [1, 2] context, and
    // conversation a extends past it.
    store("a-shared", &[1, 2], 0);
    store("b-branch", &[1, 2, 7], 1);
    store("c-branch", &[1, 2, 8], 2);
    store("a-decode", &[1, 2, 3, 4], 3);
    let mut radix = radix.lock().unwrap();
    assert_eq!(radix.stats().recurrent_entries, 4);
    assert!(
        radix.lookup_recurrent("model", &[1, 2, 6]).is_some(),
        "a sibling branch diverging at the shared prefix must still hit it"
    );
}
