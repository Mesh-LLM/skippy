use super::*;

fn history(tokens: impl IntoIterator<Item = u32>) -> History {
    History {
        tokens: tokens.into_iter().collect(),
        next: 8192,
    }
}

fn long(history: &[u32], prefix: &[u32]) -> Option<u32> {
    successor::<SPAN>(history, prefix)
}

#[test]
fn earlier_occurrences_must_agree_on_a_committed_successor() {
    let span: Vec<_> = (0..16).collect();
    assert_eq!(long(&span, &[]), None, "no earlier occurrence");
    let mut committed = [&span[..], &[99], &span].concat();
    assert_eq!(long(&committed, &[]), Some(99));
    committed.push(77);
    committed.extend(&span);
    assert_eq!(long(&committed, &[]), None, "99 and 77 disagree");
    committed[33] = 99;
    assert_eq!(long(&committed, &[]), Some(99));
    let filler = vec![42; LOOKBACK];
    let old = [&span[..], &[99], &filler, &span].concat();
    assert_eq!(long(&old, &[]), None, "outside the lookback");
}

#[test]
fn a_prefix_extends_the_lookup_but_never_supplies_a_successor() {
    let tokens: Vec<_> = (1..=24).chain(1..=13).collect();
    assert_eq!(long(&tokens, &[14, 15, 16]), Some(17));
    assert_eq!(long(&tokens, &[14, 15, 19]), None);
    assert_eq!(
        long(&tokens, &[14, 15, 16, 17]),
        None,
        "no proposal follows"
    );
    assert_eq!(long(&[1; 16], &[1]), None);
    assert_eq!(long(&[1; 17], &[1]), Some(1));
}

#[test]
fn a_short_repeat_only_predicts_tokens_the_draft_cannot_name() {
    let head = Coverage::new(&[1, 3, 4, 7], 10).unwrap();
    let pattern = [1, 2, 3, 4];
    for (token, expected) in [(6, Some(6)), (7, None), (10, None)] {
        for depth in 0..4 {
            let (tail, prefix) = pattern.split_at(4 - depth);
            let h = history([&pattern[..], &[token], tail].concat());
            assert_eq!(h.replacement(prefix, &head), expected, "{token} {depth}");
        }
    }
    let ambiguous = history([1, 2, 3, 4, 6, 1, 2, 3, 4, 8, 1, 2, 3, 4]);
    assert_eq!(ambiguous.replacement(&[], &head), None);
}

#[test]
fn a_long_repeat_wins_even_for_tokens_the_draft_can_name() {
    let head = Coverage::new(&[3, 7], 32).unwrap();
    let h = history((0..16).chain([7]).chain(0..16));
    assert_eq!(h.replacement(&[], &head), Some(7));
}

#[test]
fn completion_covers_every_missing_proposal_or_changes_nothing() {
    let repeated = history((0..=32).chain(0..=15));
    for count in 1..=4_usize {
        for start in 0..count {
            let expected: Vec<_> = (16..16 + count as u32).collect();
            let mut proposals = expected[..start].to_vec();
            assert!(repeated.complete(&mut proposals, count));
            assert_eq!(proposals, expected);
        }
    }
    // 17 and 81 follow the 16 tokens that end in 16.
    let conflict = history((1..=32).chain(1..=16).chain([81]).chain(1..=15));
    // The third repetition has no successor yet.
    let terminal = history((1..=17).map(|i| i % 2));
    for (h, first) in [(conflict, 16), (terminal, 0)] {
        for count in [0, 1, 3, 4, 5] {
            let mut proposals = vec![first];
            assert!(!h.complete(&mut proposals, count), "{count}");
            assert_eq!(proposals, [first]);
        }
    }
}

#[test]
fn a_prediction_after_a_round_holds_once_the_round_is_remembered() {
    for kept in 1..=5_u32 {
        for count in 1..=4_usize {
            let tokens: Vec<_> = (1..=32).chain(1..=16 - kept).collect();
            let mut h = history(tokens.clone());
            let proposals: Vec<_> = (17 - kept..21 - kept)
                .enumerate()
                .map(|(i, id)| if i as u32 + 1 == kept { 98 } else { id })
                .collect();
            let mut verify: Vec<_> = (17 - kept..=16).collect();
            verify.resize(5, 99);
            let round = Round::new(8192, &proposals, &verify).unwrap();
            assert_eq!(round.emitted.len(), kept as usize);
            assert!(h.will_predict(&round, count));
            assert_eq!(h.committed(), tokens, "the round is not remembered yet");
            h.begin(8192 + kept as usize, 16, Some(&round)).unwrap();
            let mut next = Vec::new();
            assert!(h.complete(&mut next, count));
            assert_eq!(next, (17..17 + count as u32).collect::<Vec<_>>());
        }
    }
}

#[test]
fn partial_or_forgotten_predictions_do_not_cover_the_next_round() {
    let round = Round::new(8192, &[99], &[16, 98]).unwrap();
    let partial = history((1..=17).chain([73]).chain(1..=17).chain([74]).chain(1..=15));
    assert!(partial.will_predict(&round, 1));
    for count in [0, 2, 3, 4, 5] {
        assert!(!partial.will_predict(&round, count));
    }
    let forgotten = history(
        (1..=32)
            .chain(std::iter::repeat_n(9, LOOKBACK - 32 - 15))
            .chain(1..=15),
    );
    assert_eq!(forgotten.tokens.len(), LOOKBACK);
    assert!(!forgotten.will_predict(&round, 1));
}

#[test]
fn the_history_follows_the_emissions_of_every_acceptance_length() {
    let mut h = History::new(8192, 7);
    let mut base = 8192;
    h.begin(base, 7, None).unwrap();
    let mut expected = vec![7];
    let mut last = None;
    for step in 0..700_usize {
        let accepted = step % 5;
        let proposals = vec![7; 4];
        let mut verify = vec![7; 5];
        verify[accepted] = 9;
        let round = Round::new(base, &proposals, &verify).unwrap();
        assert_eq!(round.emitted.len(), accepted + 1);
        base += accepted + 1;
        h.begin(base, 9, Some(&round)).unwrap();
        expected.extend(&round.emitted);
        expected.drain(..expected.len().saturating_sub(LOOKBACK));
        assert_eq!(h.committed(), expected);
        last = Some(round);
    }
    assert_eq!(h.committed().len(), LOOKBACK);
    assert!(h.begin(base + 1, 9, last.as_ref()).is_err());
    assert!(h.begin(base, 8, None).is_err());
}
