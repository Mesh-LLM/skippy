use super::*;
use NodeKind::{Kernel as K, Memcpy as M, Other as O};

#[test]
fn only_full_verifies_with_a_long_history_are_captured_and_replayed() {
    let verified = Capture::Verified("graphs");
    assert_eq!(
        decide(5, READER, &Capture::<()>::Missing),
        Decision::Capture
    );
    assert_eq!(decide(5, READER, &verified), Decision::Replay(&"graphs"));
    let eager = [
        (5, READER, Capture::Rejected, Fallback::Unverified),
        (5, Entry::AttentionReuse, Capture::Missing, Fallback::Reader),
        (5, Entry::AttentionReuse, verified, Fallback::Reader),
        (1, READER, verified, Fallback::Rows),
        (4, Entry::AttentionReuse, Capture::Rejected, Fallback::Rows),
    ];
    for (rows, reader, capture, fallback) in eager {
        assert_eq!(decide(rows, reader, &capture), Decision::Eager(fallback));
    }
}

#[test]
fn each_fallback_has_its_own_count() {
    let mut trace = RoundGraphTrace::default();
    for (fallback, count) in [
        (Fallback::Rows, 1),
        (Fallback::Reader, 2),
        (Fallback::Unverified, 3),
    ] {
        (0..count).for_each(|_| trace.count(fallback));
    }
    assert_eq!((trace.rows, trace.reader, trace.unverified), (1, 2, 3));
}

fn layer(extra: bool) -> Vec<Option<Role>> {
    let mut roles = vec![None];
    roles.extend([Some(Role::Prepare), Some(Role::Prepare)]);
    if extra {
        roles.push(None);
    }
    roles.extend([Some(Role::Append), None, Some(Role::Reader), None]);
    roles
}

#[test]
fn four_nodes_of_every_attention_layer_follow_the_position() {
    let roles: Vec<_> = (0..ATTENTION_LAYERS)
        .flat_map(|index| layer(index % 3 == 0))
        .collect();
    let nodes = positioned_nodes(&roles).unwrap();
    assert_eq!(nodes.len(), POSITIONED_NODES);
    assert!(nodes.iter().all(|&i| roles[i].is_some()));
    assert_eq!(&nodes[..4], &[1, 2, 4, 6]);
    let mut short = roles.clone();
    let last = short.iter().rposition(Option::is_some).unwrap();
    short[last] = None;
    assert!(positioned_nodes(&short).is_err());
    let mut swapped = roles.clone();
    swapped.swap(2, 4);
    assert!(positioned_nodes(&swapped).is_err());
    let mut extra = roles;
    extra.push(Some(Role::Reader));
    assert!(positioned_nodes(&extra).is_err());
}

#[test]
fn the_last_copy_separates_the_forward_from_the_head() {
    let kinds = [K, M, K, K, M, K, K, K, K];
    let expected = Split {
        forward: 0..4,
        export: 4,
        head: 5..9,
    };
    assert_eq!(split(&kinds).unwrap(), expected);
    assert!(split(&[K, K, K]).is_err());
    assert!(split(&[K, K, M]).is_err());
    assert!(split(&[M, K, K]).is_err());
    assert!(split(&[K, M, K, O]).is_err());
}

#[test]
fn the_lead_holds_eight_kernels_and_no_positioned_node() {
    let mut kinds = vec![K, K, K, M];
    kinds.extend([K; 20]);
    let mut roles = vec![None; kinds.len()];
    roles[9] = Some(Role::Prepare);
    assert_eq!(lead_length(&kinds, &roles).unwrap(), 9);
    for index in [0, 8] {
        let mut inside = roles.clone();
        inside[index] = Some(Role::Append);
        assert!(lead_length(&kinds, &inside).is_err());
    }
    assert!(
        lead_length(&kinds[..9], &roles[..9]).is_err(),
        "nothing left"
    );
    assert!(lead_length(&kinds[..5], &roles[..5]).is_err());
    assert!(lead_length(&kinds, &roles[..3]).is_err());
}
