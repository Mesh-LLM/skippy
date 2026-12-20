//! Run real stage workers without a model and compare what the two ends of
//! each hop report. Control frames and discarded verify windows cross every
//! stage without reaching a model.

use std::thread::{self, JoinHandle};

use super::*;
use crate::binary_transport::direct_return::open_downstream_prediction_return_stream;
use crate::runtime_state::RuntimeState;
use crate::stage_coordinator::StageOutcome;
use crate::stage_frames::{AttemptEnd, HopFrames, ReturnMode, StageFrameReport, StageFrameTokens};
use crate::telemetry::TelemetryLevel;
use skippy_protocol::binary::{StageStateHeader, WireReplyKind, recv_ready};
use std::num::NonZeroUsize;
use tokio::sync::mpsc::{Receiver, error::TryRecvError};

const REQUEST: u64 = 11;
const SESSION: u64 = 13;
const REPORT_CAPACITY: NonZeroUsize = NonZeroUsize::new(16).unwrap();
const REPORT_TIMEOUT: Duration = Duration::from_secs(10);

/// A stage worker serving real connections, and the reports it makes.
struct Worker {
    endpoint: String,
    /// Holds the report channel open when the worker itself is unobserved.
    _observer: StageFrameObserver,
    reports: Receiver<StageFrameReport>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl Worker {
    fn start(
        stage_index: u32,
        stage_count: u32,
        next: Option<&Worker>,
        observed: bool,
    ) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let endpoint = listener.local_addr()?.to_string();
        let config = stage_config(stage_index, next);
        let (observer, reports) =
            StageFrameObserver::channel("coordinator", stage_count, REPORT_CAPACITY);
        let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
        let runtime = Arc::new(Mutex::new(
            RuntimeState::new_modelless_with_capacity_for_test(2, 512),
        ));
        let stage_shutdown = StickyCancel::new();
        let (shutdown, shutdown_signal) = tokio::sync::oneshot::channel::<()>();
        let prediction_return_role = PredictionReturnRole::for_stage(&config);
        let handler = BinaryConnectionHandler {
            iteration_scheduler: IterationScheduler::new(
                runtime.clone(),
                &config,
                2,
                true,
                None,
                telemetry.clone(),
            )?,
            config,
            topology: None,
            kv: None,
            telemetry,
            warm_downstream: Arc::default(),
            shutdown: stage_shutdown.subscribe(),
            prediction_return_role,
            runtime,
            session_ownership: Arc::new(ConnectionSessionOwnership::with_capacity(2)),
            sessions: None,
            input_activation_width: 0,
            output_activation_width: 0,
            // More than one, so forwards go through the async writer.
            max_inflight: 2,
            reply_credit_limit: None,
            async_prefill_forward: true,
            downstream_wire_condition: WireCondition::new(0.0, None)?,
            downstream_connect_timeout_secs: 5,
            native_mtp_enabled: false,
            last_stage_decode_batch: None,
            stage_frames: observed.then(|| observer.clone()),
        };
        let handler = Arc::new(handler);
        let task = thread::spawn(move || {
            let serving = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            serving.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                let signal = async move {
                    let _ = shutdown_signal.await;
                };
                tokio::pin!(signal);
                handler
                    .accept(
                        listener,
                        signal,
                        &stage_shutdown,
                        &StickyCancel::new(),
                        &mut None,
                        &mut None,
                    )
                    .await
                    .unwrap();
            });
        });
        Ok(Self {
            endpoint,
            _observer: observer,
            reports,
            shutdown: Some(shutdown),
            task: Some(task),
        })
    }

    fn report(&mut self) -> StageFrameReport {
        next_report(&mut self.reports)
    }

    /// Returns once the worker's connections have let go of their attempts.
    fn join(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            let _ = task.join();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.join();
    }
}

/// Stage 0's end of a lane, driven by hand.
struct Coordinator {
    config: StageConfig,
    /// Holds the report channel open when the lane itself is unobserved.
    _observer: StageFrameObserver,
    lane: FrameStream,
    reports: Receiver<StageFrameReport>,
}

impl Coordinator {
    fn connect(next: &Worker, stage_count: u32, observed: bool) -> Result<Self> {
        let config = stage_config(0, Some(next));
        let (observer, reports) =
            StageFrameObserver::channel("coordinator", stage_count, REPORT_CAPACITY);
        let frames = observed.then(|| ConnectionFrames::new(&observer, &config));
        let mut socket = TcpStream::connect(&next.endpoint)?;
        socket.set_read_timeout(Some(REPORT_TIMEOUT))?;
        recv_ready(&mut socket)?;
        Ok(Self {
            config,
            _observer: observer,
            lane: FrameStream::new(socket, FramePeer::Downstream, frames.as_ref()),
            reports,
        })
    }

    fn exchange(&mut self, message: &StageWireMessage) -> Result<()> {
        self.lane.write_message(message)?;
        assert_eq!(self.lane.read_reply()?.kind, WireReplyKind::Ack);
        Ok(())
    }

    fn report(&mut self) -> StageFrameReport {
        next_report(&mut self.reports)
    }
}

fn next_report(reports: &mut Receiver<StageFrameReport>) -> StageFrameReport {
    let deadline = Instant::now() + REPORT_TIMEOUT;
    loop {
        if let Ok(report) = reports.try_recv() {
            return report;
        }
        assert!(Instant::now() < deadline, "no stage frame report arrived");
        thread::sleep(Duration::from_millis(2));
    }
}

fn stage_config(stage_index: u32, next: Option<&Worker>) -> StageConfig {
    StageConfig {
        run_id: "run-1".into(),
        stage_id: format!("stage-{stage_index}"),
        stage_index,
        layer_start: stage_index,
        layer_end: stage_index + 1,
        ctx_size: 512,
        lane_count: 2,
        bind_addr: "127.0.0.1:0".into(),
        downstream: next.map(|next| PeerConfig {
            persistent_lane_marker: false,
            stage_id: format!("stage-{}", stage_index + 1),
            stage_index: stage_index + 1,
            endpoint: next.endpoint.clone(),
        }),
        ..StageConfig::default()
    }
}

fn message(kind: WireMessageKind) -> StageWireMessage {
    let mut message = StageWireMessage::stop_with_identity(REQUEST, SESSION);
    message.kind = kind;
    message.state = StageStateHeader::new(kind);
    message
}

fn verify_window(window_id: i32) -> StageWireMessage {
    let mut window = message(WireMessageKind::VerifyWindow);
    window.state.seq_id = window_id;
    window.token_count = 2;
    window.tokens = vec![1, 2];
    window
}

/// A discard of windows 1 to 9, which the final stage then answers unexecuted.
fn discard_windows() -> StageWireMessage {
    let mut discard = message(WireMessageKind::DiscardStaleWindows);
    discard.tokens = vec![1, 9];
    discard.token_count = 2;
    discard
}

fn assert_hop_agrees(upstream: &StageFrameReport, downstream: &StageFrameReport) -> HopFrames {
    let sent = upstream
        .downstream
        .expect("the upstream end reports the hop");
    let received = downstream
        .upstream
        .expect("the downstream end reports the hop");
    assert_eq!(sent, received);
    assert_eq!(upstream.attempt, downstream.attempt);
    assert_eq!(upstream.attempt_number, downstream.attempt_number);
    assert_eq!(upstream.tokens, downstream.tokens);
    sent
}

#[test]
fn every_hop_of_a_three_stage_chain_agrees_in_each_attempt() -> Result<()> {
    let mut last = Worker::start(2, 3, None, true)?;
    let mut middle = Worker::start(1, 3, Some(&last), true)?;
    let mut first = Coordinator::connect(&middle, 3, true)?;

    // A missed prefix restore stops the stages and goes on under the same ids.
    first.exchange(&message(WireMessageKind::Stop))?;
    // `configure_generation` crosses the middle stage, and so does a discard,
    // which takes the async writer and gets no reply.
    first.exchange(&message(WireMessageKind::ConfigureGeneration))?;
    first.lane.write_message(&discard_windows())?;
    first
        .lane
        .frames()
        .unwrap()
        .set_outcome(StageOutcome::Completed);
    first.exchange(&message(WireMessageKind::Stop))?;
    first.lane.frames().unwrap().release();

    let mut digests = Vec::new();
    for (number, forwarded, replied, outcome) in
        [(1, 1, 1, None), (2, 3, 2, Some(StageOutcome::Completed))]
    {
        let reports = [first.report(), middle.report(), last.report()];
        for (index, report) in reports.iter().enumerate() {
            assert_eq!(report.stage_index as usize, index);
            assert_eq!(report.attempt_number, number);
            assert_eq!(report.end, AttemptEnd::Stopped);
            assert!(!report.overlapped);
        }
        assert_eq!(reports[0].outcome, outcome);
        assert_eq!(reports[1].outcome, None);
        for hop in [
            assert_hop_agrees(&reports[0], &reports[1]),
            assert_hop_agrees(&reports[1], &reports[2]),
        ] {
            assert_eq!(hop.forward.frames, forwarded);
            assert_eq!(hop.replies.frames, replied);
            digests.extend([hop.forward.digest, hop.replies.digest]);
        }
        assert_eq!((reports[0].upstream, reports[2].downstream), (None, None));
        assert_eq!(reports[1].direct_return, None);
    }
    digests.sort_unstable();
    digests.dedup();
    assert_eq!(digests.len(), 8, "no two lanes or attempts share a digest");
    Ok(())
}

#[test]
fn a_reply_sent_after_the_request_stopped_waiting_is_counted_at_both_ends() -> Result<()> {
    let mut last = Worker::start(1, 2, None, true)?;
    let mut first = Coordinator::connect(&last, 2, true)?;
    let hub = Arc::new(PredictionReturnHub::default());
    let returned = hub.register(REQUEST, SESSION)?;
    returned.observe_frames(first.lane.frames().unwrap());
    returned.attach_opened_stream(open_downstream_prediction_return_stream(
        &first.config,
        REQUEST,
        SESSION,
    )?);

    first.exchange(&message(WireMessageKind::ConfigureGeneration))?;
    first.lane.write_message(&discard_windows())?;
    first.lane.write_message(&verify_window(1))?;
    returned
        .recv_expected_timeout(WireReplyKind::PredictedTokens, REPORT_TIMEOUT)?
        .context("the first window's reply")?;
    let frames = Arc::clone(first.lane.frames().unwrap());
    frames.set_outcome(StageOutcome::Completed);
    drop(returned);
    first.lane.write_message(&verify_window(2))?;
    first.exchange(&message(WireMessageKind::Stop))?;
    frames.release();

    let (sent, received) = (last.report(), first.report());
    assert_hop_agrees(&received, &sent);
    assert_eq!(sent.direct_return, received.direct_return);
    assert_eq!(sent.direct_return.unwrap().frames, 2);
    for report in [&sent, &received] {
        assert_eq!(report.return_mode, Some(ReturnMode::Direct));
        assert_eq!(
            report.tokens,
            StageFrameTokens {
                prefill: 0,
                decode: 4
            }
        );
    }
    Ok(())
}

#[test]
fn a_failed_request_closes_its_return_stream_and_withholds_the_digest() -> Result<()> {
    let mut last = Worker::start(1, 2, None, true)?;
    let mut first = Coordinator::connect(&last, 2, true)?;
    let hub = Arc::new(PredictionReturnHub::default());
    let returned = hub.register(REQUEST, SESSION)?;
    returned.observe_frames(first.lane.frames().unwrap());
    returned.attach_opened_stream(open_downstream_prediction_return_stream(
        &first.config,
        REQUEST,
        SESSION,
    )?);
    first.exchange(&message(WireMessageKind::ConfigureGeneration))?;
    first
        .lane
        .frames()
        .unwrap()
        .set_outcome(StageOutcome::Cancelled);
    let started = Instant::now();
    drop(returned);
    let Coordinator {
        lane, mut reports, ..
    } = first;
    drop(lane);

    let received = next_report(&mut reports);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "an abandoned stream must not be drained"
    );
    assert_eq!(received.outcome, Some(StageOutcome::Cancelled));
    assert_eq!(received.end, AttemptEnd::Disconnected);
    assert_eq!(received.direct_return, None);
    assert_eq!(last.report().end, AttemptEnd::Disconnected);
    Ok(())
}

#[test]
fn an_unobserved_chain_serves_and_reports_nothing() -> Result<()> {
    let mut last = Worker::start(1, 2, None, false)?;
    let mut first = Coordinator::connect(&last, 2, false)?;
    first.exchange(&message(WireMessageKind::ConfigureGeneration))?;
    first.exchange(&message(WireMessageKind::Stop))?;

    // An attempt reports when the last user of its connection lets go.
    let Coordinator {
        lane,
        mut reports,
        _observer,
        ..
    } = first;
    drop(lane);
    last.join();
    assert_eq!(reports.try_recv(), Err(TryRecvError::Empty));
    assert_eq!(last.reports.try_recv(), Err(TryRecvError::Empty));
    Ok(())
}
