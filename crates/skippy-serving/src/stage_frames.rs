//! Digests of the frames that cross each hop of a split, for an embedding host.
//!
//! When a [`StageFrameObserver`] is configured, every stage folds the exact
//! bytes of each frame it writes or reads into one running digest per lane,
//! and reports them once per attempt. The two ends of a hop that saw the same
//! frames in the same order report the same digest and count. Without an
//! observer nothing is hashed.
//!
//! A matching pair shows that both ends saw the same bytes. It does not show
//! that a stage computed its layers correctly. Compare digests only for
//! attempts stage 0 reports as completed: an aborted attempt can leave frames
//! written by one end and never read by the other.

use std::num::NonZeroUsize;
use std::sync::{
    Arc, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicU64, Ordering},
};

use sha2::{Digest, Sha256};
use skippy_protocol::{
    StageConfig,
    binary::{StageWireMessage, WireMessageKind, WireReplyKind},
};
use tokio::sync::mpsc;

use crate::{stage_coordinator::StageOutcome, stage_session::StageAttempt};

/// The fields of a stage message that its frame accounting reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MessageHeader {
    pub(crate) kind: WireMessageKind,
    pub(crate) token_count: i32,
    pub(crate) request_id: u64,
    pub(crate) session_id: u64,
}

impl From<&StageWireMessage> for MessageHeader {
    fn from(message: &StageWireMessage) -> Self {
        Self {
            kind: message.kind,
            token_count: message.token_count,
            request_id: message.request_id,
            session_id: message.session_id,
        }
    }
}

/// Domain tag that starts every lane digest.
pub const STAGE_FRAME_DOMAIN: &str = "skippy-stage-frames/v1";

pub(crate) type FrameDigest = [u8; 32];

/// Where a stage sends its [`StageFrameReport`]s, and the split-wide identity
/// its digests are bound to. Reports are handed over without waiting: one that
/// finds the channel full is dropped and counted.
#[derive(Clone, Debug)]
pub struct StageFrameObserver {
    coordinator_node_id: Arc<str>,
    stage_count: u32,
    reports: mpsc::Sender<StageFrameReport>,
    dropped: Arc<AtomicU64>,
}

impl StageFrameObserver {
    /// `coordinator_node_id` and `stage_count` must be the same on every stage
    /// of the split, or the digests of a hop's two ends cannot match. The
    /// channel holds `capacity` reports.
    #[must_use]
    pub fn channel(
        coordinator_node_id: impl Into<Arc<str>>,
        stage_count: u32,
        capacity: NonZeroUsize,
    ) -> (Self, mpsc::Receiver<StageFrameReport>) {
        let (reports, receiver) = mpsc::channel(capacity.get());
        let observer = Self {
            coordinator_node_id: coordinator_node_id.into(),
            stage_count,
            reports,
            dropped: Arc::default(),
        };
        (observer, receiver)
    }

    /// Reports lost because the channel was full or its receiver was gone.
    pub fn dropped_reports(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// The frames one stage saw during one attempt of a request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageFrameReport {
    pub run_id: String,
    pub stage_index: u32,
    pub stage_count: u32,
    pub attempt: StageAttempt,
    /// Counts from 1 the attempts that ran on one lane under the same wire
    /// ids. A request starts another attempt when its prefix restore misses;
    /// the last one stage 0 reports is the one that answered the request.
    pub attempt_number: u32,
    /// The HTTP request's id, known at stage 0 only.
    pub frontend_request_id: Option<[u8; 16]>,
    /// The hop to the previous stage. `None` at stage 0.
    pub upstream: Option<HopFrames>,
    /// The hop to the next stage. `None` at the final stage.
    pub downstream: Option<HopFrames>,
    /// Predictions sent straight from the final stage to stage 0, reported by
    /// those two stages. `None` elsewhere. The message that opens the return
    /// connection is not counted. Also `None` if stage 0 stopped reading
    /// before the return connection ended.
    pub direct_return: Option<LaneFrames>,
    /// Frames of two requests overlapped on one lane. Replies carry no
    /// request id, so none of them can be attributed and every digest is
    /// withheld.
    pub overlapped: bool,
    /// How predictions travelled, as far as this stage saw any.
    pub return_mode: Option<ReturnMode>,
    pub tokens: StageFrameTokens,
    pub end: AttemptEnd,
    /// The request's outcome. Only stage 0 knows it, and only for the attempt
    /// that ended the request: the wire does not carry it.
    pub outcome: Option<StageOutcome>,
}

/// Both directions of one hop.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HopFrames {
    pub forward: LaneFrames,
    pub replies: LaneFrames,
}

/// The running digest over one lane's frames, and how many there were.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaneFrames {
    pub frames: u64,
    pub digest: [u8; 32],
}

/// Token counts declared by the forward frames. Prefill counts tokens received,
/// not tokens computed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StageFrameTokens {
    pub prefill: u64,
    pub decode: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReturnMode {
    /// From the final stage straight to stage 0.
    Direct,
    /// Back through every stage.
    Relayed,
}

/// How an attempt ended on the wire. Neither says whether the request
/// succeeded: a request cancelled during prefill also stops its stages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttemptEnd {
    /// A `Stop` was sent and acknowledged.
    Stopped,
    /// The connection ended without one.
    Disconnected,
}

/// One direction of frames, as seen from the stage that counts them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FrameLane {
    UpstreamForward,
    UpstreamReplies,
    DownstreamForward,
    DownstreamReplies,
    DirectReturn,
}

impl FrameLane {
    const COUNT: usize = 5;
    const ALL: [Self; Self::COUNT] = [
        Self::UpstreamForward,
        Self::UpstreamReplies,
        Self::DownstreamForward,
        Self::DownstreamReplies,
        Self::DirectReturn,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::UpstreamForward | Self::DownstreamForward => "forward",
            Self::UpstreamReplies | Self::DownstreamReplies => "reply",
            Self::DirectReturn => "direct_return",
        }
    }

    /// A hop is named by its upstream stage, the return lane by the final one.
    fn hop_index(self, stage_index: u32, stage_count: u32) -> u32 {
        match self {
            Self::UpstreamForward | Self::UpstreamReplies => stage_index.saturating_sub(1),
            Self::DownstreamForward | Self::DownstreamReplies => stage_index,
            Self::DirectReturn => stage_count.saturating_sub(1),
        }
    }
}

fn hash_field(hasher: &mut Sha256, bytes: &[u8]) {
    let length = u32::try_from(bytes.len()).expect("a frame digest field fits in 4 GiB");
    hasher.update(length.to_be_bytes());
    hasher.update(bytes);
}

impl LaneFrames {
    /// The digest before any frame. The empty field holds a place for a
    /// per-request salt.
    fn start(
        coordinator_node_id: &str,
        run_id: &str,
        request_id: u64,
        hop_index: u32,
        lane: &str,
    ) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(STAGE_FRAME_DOMAIN.as_bytes());
        hash_field(&mut hasher, b"");
        hash_field(&mut hasher, coordinator_node_id.as_bytes());
        hash_field(&mut hasher, run_id.as_bytes());
        hasher.update(request_id.to_be_bytes());
        hasher.update(hop_index.to_be_bytes());
        hash_field(&mut hasher, lane.as_bytes());
        Self {
            frames: 0,
            digest: hasher.finalize().into(),
        }
    }

    fn push(&mut self, frame: &FrameDigest) {
        let mut hasher = Sha256::new();
        hasher.update(self.digest);
        hasher.update(frame);
        self.digest = hasher.finalize().into();
        self.frames += 1;
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Debug)]
struct AttemptState {
    lanes: [LaneFrames; FrameLane::COUNT],
    relayed_prediction: bool,
    overlapped: bool,
    direct_return_cut: bool,
    tokens: StageFrameTokens,
    end: AttemptEnd,
    outcome: Option<StageOutcome>,
}

/// One attempt's digests. Everything still reading or writing the attempt's
/// frames shares it, and it reports itself when the last of them lets go.
#[derive(Debug)]
pub(crate) struct AttemptFrames {
    observer: StageFrameObserver,
    stage: ObservedStage,
    attempt: StageAttempt,
    attempt_number: u32,
    frontend_request_id: Option<[u8; 16]>,
    state: Mutex<AttemptState>,
}

impl AttemptFrames {
    pub(crate) fn push_direct_return(&self, frame: &FrameDigest) {
        lock(&self.state).lanes[FrameLane::DirectReturn as usize].push(frame);
    }

    /// Whether the request is known to have ended without an answer, so that
    /// waiting for the rest of its frames would serve no comparison.
    pub(crate) fn is_abandoned(&self) -> bool {
        matches!(
            lock(&self.state).outcome,
            Some(StageOutcome::Cancelled | StageOutcome::Failed)
        )
    }

    /// Withholds the direct-return digest: this end stopped reading before
    /// the connection ended, so it may have missed frames the other end sent.
    pub(crate) fn cut_direct_return(&self) {
        lock(&self.state).direct_return_cut = true;
    }

    fn push_message(&self, lane: FrameLane, message: MessageHeader, frame: &FrameDigest) {
        let mut state = lock(&self.state);
        state.lanes[lane as usize].push(frame);
        // A middle stage both receives and forwards each message.
        if lane == FrameLane::DownstreamForward && self.stage.index != 0 {
            return;
        }
        let tokens = u64::try_from(message.token_count).unwrap_or(0);
        if message.kind.is_prefill() {
            state.tokens.prefill += tokens;
        } else if message.kind.requires_predicted_reply() {
            state.tokens.decode += tokens;
        }
    }

    fn push_reply(&self, lane: FrameLane, kind: WireReplyKind, frame: &FrameDigest) {
        let mut state = lock(&self.state);
        state.lanes[lane as usize].push(frame);
        if lane != FrameLane::DirectReturn
            && matches!(
                kind,
                WireReplyKind::PredictedToken | WireReplyKind::PredictedTokens
            )
        {
            state.relayed_prediction = true;
        }
    }

    fn report(&self) -> StageFrameReport {
        let state = lock(&self.state);
        let lane = |lane: FrameLane| state.lanes[lane as usize];
        let hop = |forward, replies| HopFrames {
            forward: lane(forward),
            replies: lane(replies),
        };
        let ObservedStage {
            ref run_id, index, ..
        } = self.stage;
        let stage_count = self.observer.stage_count;
        let is_final = index + 1 == stage_count;
        let shown = !state.overlapped;
        let direct_return = lane(FrameLane::DirectReturn);
        StageFrameReport {
            run_id: run_id.to_string(),
            stage_index: index,
            stage_count,
            attempt: self.attempt,
            attempt_number: self.attempt_number,
            frontend_request_id: self.frontend_request_id,
            upstream: (shown && index != 0)
                .then(|| hop(FrameLane::UpstreamForward, FrameLane::UpstreamReplies)),
            downstream: (shown && !is_final)
                .then(|| hop(FrameLane::DownstreamForward, FrameLane::DownstreamReplies)),
            direct_return: (shown && !state.direct_return_cut && (index == 0 || is_final))
                .then_some(direct_return),
            overlapped: state.overlapped,
            return_mode: if direct_return.frames > 0 {
                Some(ReturnMode::Direct)
            } else {
                state.relayed_prediction.then_some(ReturnMode::Relayed)
            },
            tokens: state.tokens,
            end: state.end,
            outcome: state.outcome,
        }
    }
}

impl Drop for AttemptFrames {
    fn drop(&mut self) {
        if self.observer.reports.try_send(self.report()).is_err() {
            self.observer.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Debug)]
struct ObservedStage {
    run_id: Arc<str>,
    index: u32,
}

#[derive(Debug, Default)]
struct ConnectionState {
    current: Option<Arc<AttemptFrames>>,
    /// The latest attempt opened here and its number.
    latest: Option<(StageAttempt, u32)>,
    /// A `Stop` went downstream and its acknowledgement has not arrived.
    stopping: bool,
    frontend_request_id: Option<[u8; 16]>,
}

/// The attempts that follow each other on one stage connection: at stage 0 a
/// pooled lane, at a later stage an upstream connection with the downstream
/// one it owns. Only one attempt runs on it at a time.
#[derive(Debug)]
pub(crate) struct ConnectionFrames {
    observer: StageFrameObserver,
    stage: ObservedStage,
    state: Mutex<ConnectionState>,
}

impl ConnectionFrames {
    pub(crate) fn new(observer: &StageFrameObserver, config: &StageConfig) -> Arc<Self> {
        Arc::new(Self {
            observer: observer.clone(),
            stage: ObservedStage {
                run_id: config.run_id.as_str().into(),
                index: config.stage_index,
            },
            state: Mutex::default(),
        })
    }

    /// Names the HTTP request whose attempts the lane carries next.
    pub(crate) fn set_frontend_request(&self, frontend_request_id: Option<[u8; 16]>) {
        lock(&self.state).frontend_request_id = frontend_request_id;
    }

    /// The running attempt of `attempt`'s ids, opened if none is running.
    fn attempt(&self, attempt: StageAttempt) -> Arc<AttemptFrames> {
        let mut state = lock(&self.state);
        let mut overlapped = false;
        if let Some(current) = &state.current {
            let mut running = lock(&current.state);
            if running.end != AttemptEnd::Stopped {
                if current.attempt == attempt {
                    drop(running);
                    return Arc::clone(current);
                }
                running.overlapped = true;
                overlapped = true;
            }
        }
        let attempt_number = match state.latest {
            Some((latest, number)) if latest == attempt => number + 1,
            _ => 1,
        };
        let frames = Arc::new(self.open(
            attempt,
            attempt_number,
            state.frontend_request_id,
            overlapped,
        ));
        state.latest = Some((attempt, attempt_number));
        state.stopping = false;
        state.current = Some(Arc::clone(&frames));
        frames
    }

    fn open(
        &self,
        attempt: StageAttempt,
        attempt_number: u32,
        frontend_request_id: Option<[u8; 16]>,
        overlapped: bool,
    ) -> AttemptFrames {
        let lanes = FrameLane::ALL.map(|lane| {
            LaneFrames::start(
                &self.observer.coordinator_node_id,
                &self.stage.run_id,
                attempt.request_id,
                lane.hop_index(self.stage.index, self.observer.stage_count),
                lane.name(),
            )
        });
        AttemptFrames {
            observer: self.observer.clone(),
            stage: self.stage.clone(),
            attempt,
            attempt_number,
            frontend_request_id,
            state: Mutex::new(AttemptState {
                lanes,
                relayed_prediction: false,
                overlapped,
                direct_return_cut: false,
                tokens: StageFrameTokens::default(),
                end: AttemptEnd::Disconnected,
                outcome: None,
            }),
        }
    }

    /// The attempt a return connection for `attempt`'s ids belongs to. Stage 0
    /// may open that connection before its first frame. One that arrives after
    /// the attempt stopped belongs to nothing.
    pub(crate) fn return_attempt(&self, attempt: StageAttempt) -> Option<Arc<AttemptFrames>> {
        {
            let state = lock(&self.state);
            if state.latest.is_some_and(|(latest, _)| latest == attempt) {
                return state
                    .current
                    .as_ref()
                    .filter(|current| lock(&current.state).end != AttemptEnd::Stopped)
                    .cloned();
            }
        }
        Some(self.attempt(attempt))
    }

    /// The attempt `message` belongs to. Taken before the message is written,
    /// so that a reply racing back on another connection finds it.
    pub(crate) fn message_attempt(&self, message: impl Into<MessageHeader>) -> Arc<AttemptFrames> {
        let message = message.into();
        self.attempt(StageAttempt {
            request_id: message.request_id,
            session_id: message.session_id,
        })
    }

    pub(crate) fn received(&self, message: &StageWireMessage, frame: &FrameDigest) {
        let message = MessageHeader::from(message);
        self.message_attempt(message)
            .push_message(FrameLane::UpstreamForward, message, frame);
    }

    pub(crate) fn sent(
        &self,
        attempt: &AttemptFrames,
        message: impl Into<MessageHeader>,
        frame: &FrameDigest,
    ) {
        let message = message.into();
        attempt.push_message(FrameLane::DownstreamForward, message, frame);
        if message.kind == WireMessageKind::Stop {
            lock(&self.state).stopping = true;
        }
    }

    /// Folds a reply into the running attempt: it carries no request id, so it
    /// belongs to whichever attempt holds the connection.
    pub(crate) fn reply(&self, lane: FrameLane, kind: WireReplyKind, frame: &FrameDigest) {
        let mut state = lock(&self.state);
        let Some(current) = state.current.clone() else {
            return;
        };
        current.push_reply(lane, kind, frame);
        if lane == FrameLane::DownstreamReplies && state.stopping && kind == WireReplyKind::Ack {
            state.stopping = false;
            lock(&current.state).end = AttemptEnd::Stopped;
        }
    }

    /// Records how the request ended. Stage 0 calls this before its last
    /// `Stop`, or before it drops the lane.
    pub(crate) fn set_outcome(&self, outcome: StageOutcome) {
        if let Some(current) = &lock(&self.state).current {
            lock(&current.state).outcome = Some(outcome);
        }
    }

    /// Ends the running attempt after its `Stop` was acknowledged upstream.
    pub(crate) fn finish_stopped(&self) {
        if let Some(current) = lock(&self.state).current.take() {
            lock(&current.state).end = AttemptEnd::Stopped;
        }
    }

    /// Lets go of the running attempt as a lane goes back to its pool.
    pub(crate) fn release(&self) {
        let released = lock(&self.state).current.take();
        drop(released);
    }
}

#[cfg(test)]
mod tests;
