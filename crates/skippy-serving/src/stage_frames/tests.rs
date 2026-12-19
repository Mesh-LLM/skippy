use super::*;

const COORDINATOR: &str = "node-coordinator-c";
const ATTEMPT: StageAttempt = StageAttempt {
    request_id: 11,
    session_id: 13,
};

fn capacity(reports: usize) -> NonZeroUsize {
    NonZeroUsize::new(reports).unwrap()
}

fn config(stage_index: u32) -> StageConfig {
    StageConfig {
        run_id: "run-1".into(),
        stage_index,
        ..StageConfig::default()
    }
}

fn message(kind: WireMessageKind, request_id: u64) -> StageWireMessage {
    let mut message = StageWireMessage::stop_with_identity(request_id, ATTEMPT.session_id);
    message.kind = kind;
    message.token_count = 3;
    message
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Digests any implementation of the frame digest must reproduce.
#[test]
fn lane_digests_match_the_published_vectors() {
    let vectors: [(&str, u32, &[&[u8]], &str); 4] = [
        (
            "forward",
            0,
            &[],
            "2d3e82dcb5ae8da132f262d24422fe6df8b4568b738ddc42985de5b890f6c06b",
        ),
        (
            "reply",
            1,
            &[&[0, 1, 2]],
            "54e330e1359ae0115b320a206febefa312f8f91d7b586a96a4f4f5811424291d",
        ),
        (
            "forward",
            0,
            &[b"v-frame-0", b"v-frame-1", b"v-frame-2"],
            "0c9d6c3c0c0ec2fcbf5446770f19f35f1dc055e7159572a5b9895289e3427bfc",
        ),
        (
            "direct_return",
            2,
            &[b"d-frame-0", b"d-frame-1"],
            "3453a785c16808bbaf8eb2aba8c3c7f3303a9dd77b8ab0a0b89f70bac732a9e0",
        ),
    ];
    for (lane, hop_index, frames, expected) in vectors {
        let mut folded = LaneFrames::start(
            COORDINATOR,
            "mesh-split-1790000000000000000-g2",
            u64::MAX,
            hop_index,
            lane,
        );
        for frame in frames {
            folded.push(&Sha256::digest(frame).into());
        }
        assert_eq!(folded.frames, frames.len() as u64);
        assert_eq!(hex(&folded.digest), expected, "{lane} over hop {hop_index}");
    }
}

#[test]
fn a_full_channel_drops_the_report_and_counts_it() {
    let (observer, mut reports) = StageFrameObserver::channel(COORDINATOR, 2, capacity(1));
    let connection = ConnectionFrames::new(&observer, &config(1));
    for request_id in 0..3 {
        connection.received(&message(WireMessageKind::DecodeEmbd, request_id), &[0; 32]);
        connection.finish_stopped();
    }
    assert_eq!(observer.dropped_reports(), 2);
    assert_eq!(reports.try_recv().unwrap().attempt.request_id, 0);

    drop(reports);
    connection.received(&message(WireMessageKind::DecodeEmbd, 4), &[0; 32]);
    connection.finish_stopped();
    assert_eq!(observer.dropped_reports(), 3);
}

#[test]
fn overlapping_requests_withhold_every_digest() {
    let (observer, mut reports) = StageFrameObserver::channel(COORDINATOR, 2, capacity(4));
    let connection = ConnectionFrames::new(&observer, &config(1));
    connection.received(&message(WireMessageKind::DecodeEmbd, 1), &[0; 32]);
    connection.received(&message(WireMessageKind::DecodeEmbd, 2), &[0; 32]);
    drop(connection);
    for request_id in [1, 2] {
        let report = reports.try_recv().unwrap();
        assert_eq!(report.attempt.request_id, request_id);
        assert!(report.overlapped);
        assert_eq!(
            (report.upstream, report.downstream, report.direct_return),
            (None, None, None)
        );
    }
}

#[test]
fn a_dropped_connection_still_reports_its_attempt() {
    let (observer, mut reports) = StageFrameObserver::channel(COORDINATOR, 3, capacity(4));
    let connection = ConnectionFrames::new(&observer, &config(0));
    connection.set_frontend_request(Some([7; 16]));
    let sent = message(WireMessageKind::PrefillEmbd, ATTEMPT.request_id);
    let attempt = connection.message_attempt(&sent);
    connection.sent(&attempt, &sent, &[1; 32]);
    connection.set_outcome(StageOutcome::Failed);
    drop(connection);
    assert!(
        reports.try_recv().is_err(),
        "a writer still holds the attempt"
    );
    drop(attempt);

    let report = reports.try_recv().unwrap();
    assert_eq!(report.attempt, ATTEMPT);
    assert_eq!(report.end, AttemptEnd::Disconnected);
    assert_eq!(report.outcome, Some(StageOutcome::Failed));
    assert_eq!(report.frontend_request_id, Some([7; 16]));
    assert_eq!(
        report.tokens,
        StageFrameTokens {
            prefill: 3,
            decode: 0
        }
    );
    assert_eq!(report.upstream, None);
    assert_eq!(report.downstream.unwrap().forward.frames, 1);
}

#[test]
fn a_return_connection_after_the_stop_belongs_to_no_attempt() {
    let (observer, _reports) = StageFrameObserver::channel(COORDINATOR, 2, capacity(4));
    let connection = ConnectionFrames::new(&observer, &config(0));
    assert!(connection.return_attempt(ATTEMPT).is_some());
    let stop = message(WireMessageKind::Stop, ATTEMPT.request_id);
    let attempt = connection.message_attempt(&stop);
    connection.sent(&attempt, &stop, &[0; 32]);
    connection.reply(FrameLane::DownstreamReplies, WireReplyKind::Ack, &[0; 32]);
    assert!(connection.return_attempt(ATTEMPT).is_none());
}
