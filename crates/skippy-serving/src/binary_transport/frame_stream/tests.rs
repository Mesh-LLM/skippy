//! The two ends of a split's connections over real sockets, with no stage
//! worker between them.

use std::{
    net::TcpListener,
    num::NonZeroUsize,
    time::{Duration, Instant},
};

use skippy_protocol::{
    StageConfig,
    binary::{StageStateHeader, WireMessageKind, read_stage_message},
};
use tokio::sync::mpsc::Receiver;

use super::*;
use crate::{
    binary_transport::{PredictionReturnHub, direct_return::PREDICTION_RETURN_WAITER_POLL},
    stage_coordinator::StageOutcome,
    stage_frames::{AttemptEnd, ReturnMode, StageFrameObserver, StageFrameReport},
};

const REQUEST: u64 = 11;
const SESSION: u64 = 13;
const TIMEOUT: Duration = Duration::from_secs(10);

fn socket_pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let near = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (far, _) = listener.accept().unwrap();
    for socket in [&near, &far] {
        socket.set_read_timeout(Some(TIMEOUT)).unwrap();
    }
    (near, far)
}

/// One stage's end of a connection, with the reports it makes.
struct End {
    stream: FrameStream,
    frames: Arc<ConnectionFrames>,
    reports: Receiver<StageFrameReport>,
}

impl End {
    fn new(stage_index: u32, socket: TcpStream, peer: FramePeer) -> Self {
        let capacity = NonZeroUsize::new(8).unwrap();
        let (observer, reports) = StageFrameObserver::channel("coordinator", 2, capacity);
        let config = StageConfig {
            run_id: "run-1".into(),
            stage_index,
            ..StageConfig::default()
        };
        let frames = ConnectionFrames::new(&observer, &config);
        Self {
            stream: FrameStream::new(socket, peer, Some(&frames)),
            frames,
            reports,
        }
    }

    fn report(&mut self) -> StageFrameReport {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if let Ok(report) = self.reports.try_recv() {
                return report;
            }
            assert!(Instant::now() < deadline, "no stage frame report arrived");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Stage 0 and the final stage of a two-stage split.
fn split() -> (End, End) {
    let (near, far) = socket_pair();
    (
        End::new(0, near, FramePeer::Downstream),
        End::new(1, far, FramePeer::Upstream),
    )
}

fn message(kind: WireMessageKind) -> StageWireMessage {
    let mut message = StageWireMessage::stop_with_identity(REQUEST, SESSION);
    message.kind = kind;
    message.state = StageStateHeader::new(kind);
    message
}

fn prediction(predicted: i32) -> StageReply {
    StageReply {
        kind: WireReplyKind::PredictedToken,
        predicted,
        predicted_tokens: vec![predicted],
        log_probabilities: Vec::new(),
        native_mtp_draft: None,
        window: Default::default(),
        stats: Default::default(),
    }
}

/// Sends `message` and takes it off the socket as the final stage does.
fn deliver(first: &mut End, last: &End, message: &StageWireMessage) {
    first.stream.write_message(message).unwrap();
    let received = ReceivedMessage::read(last.stream.socket(), true, |reader| {
        read_stage_message(reader, 0)
    })
    .unwrap();
    last.frames
        .received(&received.message, &received.digest.unwrap());
}

fn stop(first: &mut End, last: &mut End) {
    deliver(first, last, &message(WireMessageKind::Stop));
    last.stream.send_ack().unwrap();
    last.frames.finish_stopped();
    assert_eq!(first.stream.read_reply().unwrap().kind, WireReplyKind::Ack);
    first.frames.release();
}

#[test]
fn both_ends_of_a_hop_report_the_same_frames() {
    let (mut first, mut last) = split();
    let mut digests = Vec::new();
    for number in [1, 2] {
        deliver(
            &mut first,
            &last,
            &message(WireMessageKind::ConfigureGeneration),
        );
        last.stream
            .send_ack_with_stats(StageReplyStats::default())
            .unwrap();
        first.stream.read_reply().unwrap();
        last.stream.send_reply(&prediction(number)).unwrap();
        first.stream.read_reply().unwrap();
        stop(&mut first, &mut last);

        let (sent, received) = (first.report(), last.report());
        let hop = sent.downstream.unwrap();
        assert_eq!(Some(hop), received.upstream);
        assert_eq!((hop.forward.frames, hop.replies.frames), (2, 3));
        for report in [&sent, &received] {
            assert_eq!(i32::try_from(report.attempt_number), Ok(number));
            assert_eq!(report.end, AttemptEnd::Stopped);
            assert_eq!(report.return_mode, Some(ReturnMode::Relayed));
        }
        digests.push(hop.replies.digest);
    }
    assert_ne!(digests[0], digests[1], "the two predictions differ");
}

#[test]
fn a_return_sent_after_the_request_stopped_waiting_is_counted_at_both_ends() {
    assert_late_return_is_counted(Duration::ZERO);
}

/// By then the stream's reader has noticed that nobody waits for a reply.
#[test]
fn a_return_sent_after_the_reader_saw_the_request_end_is_counted_at_both_ends() {
    assert_late_return_is_counted(PREDICTION_RETURN_WAITER_POLL * 3);
}

/// The final stage can send a draft after the verdict that ended the request.
/// Here it does so `delay` after the request stopped waiting.
fn assert_late_return_is_counted(delay: Duration) {
    let (mut first, mut last) = split();
    let (near, far) = socket_pair();
    let hub = Arc::new(PredictionReturnHub::default());
    let returned = hub.register(REQUEST, SESSION).unwrap();
    returned.observe_frames(&first.frames);
    returned.attach_opened_stream(near);
    let mut sink = FrameStream::new(far, FramePeer::DirectReturn, Some(&last.frames));

    deliver(
        &mut first,
        &last,
        &message(WireMessageKind::ConfigureGeneration),
    );
    sink.send_reply(&prediction(1)).unwrap();
    returned
        .recv_expected_timeout(WireReplyKind::PredictedToken, TIMEOUT)
        .unwrap()
        .expect("the first prediction");
    first.frames.set_outcome(StageOutcome::Completed);
    drop(returned);
    std::thread::sleep(delay);
    sink.send_reply(&prediction(2)).unwrap();
    drop(sink);
    stop(&mut first, &mut last);

    let (received, sent) = (first.report(), last.report());
    assert_eq!(sent.direct_return.unwrap().frames, 2);
    assert_eq!(sent.direct_return, received.direct_return);
    assert_eq!(received.return_mode, Some(ReturnMode::Direct));
    assert_eq!(received.outcome, Some(StageOutcome::Completed));
}

#[test]
fn a_cancelled_request_closes_its_return_stream_and_withholds_the_digest() {
    let (mut first, last) = split();
    let (near, mut far) = socket_pair();
    let hub = Arc::new(PredictionReturnHub::default());
    let returned = hub.register(REQUEST, SESSION).unwrap();
    returned.observe_frames(&first.frames);
    returned.attach_opened_stream(near);
    deliver(
        &mut first,
        &last,
        &message(WireMessageKind::ConfigureGeneration),
    );
    first.frames.set_outcome(StageOutcome::Cancelled);

    far.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    drop(returned);
    let closed = far.read(&mut [0]);
    assert!(
        matches!(closed, Ok(0)),
        "the stream closes without a drain: {closed:?}"
    );
    first.frames.release();
    let report = first.report();
    assert_eq!(report.outcome, Some(StageOutcome::Cancelled));
    assert_eq!(report.direct_return, None);
}

#[test]
fn a_message_is_hashed_only_when_asked() {
    let mut frame = Vec::new();
    write_stage_message(&mut frame, &message(WireMessageKind::Stop)).unwrap();
    for digest in [false, true] {
        let received = ReceivedMessage::read(frame.as_slice(), digest, |reader| {
            read_stage_message(reader, 0)
        })
        .unwrap();
        let expected = digest.then(|| FrameDigest::from(Sha256::digest(&frame)));
        assert_eq!(received.digest, expected);
    }
}
