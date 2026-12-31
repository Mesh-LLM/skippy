//! An observed return stream whose request ends while a reply is half read.

use std::{
    io::Write,
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use skippy_protocol::{
    StageConfig,
    binary::{recv_ready, send_reply_predicted_with_stats, write_stage_message},
};
use tokio::sync::mpsc::Receiver;

use super::super::{
    PredictionReturnHub, PredictionReturnListener, PredictionReturnReceiver,
    prediction_return_open_message,
};
use crate::{
    stage_frames::{AttemptFrames, ConnectionFrames, StageFrameObserver, StageFrameReport},
    stage_session::StageAttempt,
};

/// The attempts whose reader has begun a reply.
static REPLIES_BEGUN: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Past the drain limit by a wide margin, for a busy machine.
const WAIT: Duration = Duration::from_secs(20);

pub(super) fn note_reply_begun(attempt: &Arc<AttemptFrames>) {
    REPLIES_BEGUN
        .lock()
        .unwrap()
        .push(Arc::as_ptr(attempt) as usize);
}

struct Request {
    frames: Arc<ConnectionFrames>,
    reports: Receiver<StageFrameReport>,
    receiver: PredictionReturnReceiver,
    /// Kept alive so that its address names this request's attempt alone.
    attempt: Arc<AttemptFrames>,
    _observer: StageFrameObserver,
}

impl Request {
    fn observed(hub: &Arc<PredictionReturnHub>) -> Self {
        let capacity = std::num::NonZeroUsize::new(4).unwrap();
        let (observer, reports) = StageFrameObserver::channel("coordinator", 2, capacity);
        let frames = ConnectionFrames::new(&observer, &StageConfig::default());
        let receiver = hub.register(11, 13).unwrap();
        receiver.observe_frames(&frames);
        let attempt = frames
            .return_attempt(StageAttempt {
                request_id: 11,
                session_id: 13,
            })
            .unwrap();
        Self {
            attempt,
            frames,
            reports,
            receiver,
            _observer: observer,
        }
    }

    fn wait_for_the_reader_to_begin_a_reply(&self) {
        let attempt = Arc::as_ptr(&self.attempt) as usize;
        wait_for(|| REPLIES_BEGUN.lock().unwrap().contains(&attempt));
    }

    /// Ends the request and lets go of its lane.
    fn end(self) -> Ended {
        drop(self.receiver);
        self.frames.release();
        drop(self.attempt);
        Ended {
            reports: self.reports,
            _frames: self.frames,
            _observer: self._observer,
        }
    }
}

struct Ended {
    reports: Receiver<StageFrameReport>,
    _frames: Arc<ConnectionFrames>,
    _observer: StageFrameObserver,
}

impl Ended {
    fn report(&mut self) -> StageFrameReport {
        let mut report = None;
        wait_for(|| {
            report = self.reports.try_recv().ok();
            report.is_some()
        });
        report.unwrap()
    }
}

fn wait_for(mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !done() {
        assert!(Instant::now() < deadline, "timed out");
        thread::sleep(Duration::from_millis(5));
    }
}

fn reply_bytes() -> Vec<u8> {
    let mut bytes = Vec::new();
    send_reply_predicted_with_stats(&mut bytes, 42, Default::default()).unwrap();
    bytes
}

/// A return connection to a listener that has room for only one.
fn one_place_listener() -> (PredictionReturnListener, SocketAddr) {
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let listener = PredictionReturnListener::start_with_connection_limit(address, 1).unwrap();
    (listener, address)
}

fn open_return(address: SocketAddr) -> TcpStream {
    let mut peer = TcpStream::connect(address).unwrap();
    recv_ready(&mut peer).unwrap();
    write_stage_message(&mut peer, &prediction_return_open_message(11, 13)).unwrap();
    peer
}

fn place_is_free(address: SocketAddr) -> bool {
    let mut next = TcpStream::connect(address).unwrap();
    next.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
    recv_ready(&mut next).is_ok()
}

#[test]
fn a_reply_stalled_after_one_byte_is_given_up_when_the_drain_limit_runs_out() {
    let (listener, address) = one_place_listener();
    let request = Request::observed(&listener.hub());
    let mut peer = open_return(address);
    peer.write_all(&reply_bytes()[..1]).unwrap();
    request.wait_for_the_reader_to_begin_a_reply();

    let mut ended = request.end();

    assert_eq!(ended.report().direct_return, None);
    wait_for(|| place_is_free(address));
    drop(peer);
}

#[test]
fn a_reply_completed_within_the_drain_limit_is_counted() {
    let (listener, address) = one_place_listener();
    let request = Request::observed(&listener.hub());
    let mut peer = open_return(address);
    let reply = reply_bytes();
    peer.write_all(&reply[..1]).unwrap();
    request.wait_for_the_reader_to_begin_a_reply();

    let mut ended = request.end();
    peer.write_all(&reply[1..]).unwrap();
    drop(peer);

    assert_eq!(
        ended.report().direct_return.map(|lane| lane.frames),
        Some(1)
    );
}

#[test]
fn an_opened_stream_counts_a_reply_that_arrives_after_its_request_ended() {
    let hub = Arc::new(PredictionReturnHub::default());
    let request = Request::observed(&hub);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let ours = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut peer, _) = listener.accept().unwrap();
    assert!(request.receiver.attach_opened_stream(ours));

    let mut ended = request.end();
    peer.write_all(&reply_bytes()).unwrap();
    drop(peer);

    assert_eq!(
        ended.report().direct_return.map(|lane| lane.frames),
        Some(1)
    );
}
