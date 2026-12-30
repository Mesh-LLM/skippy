#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt,
    future::{Future, pending},
    io,
    net::{IpAddr, SocketAddr, TcpListener, TcpStream},
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
        mpsc::RecvTimeoutError,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};
use skippy_protocol::{
    StageConfig, StageTopology,
    binary::{
        MAX_STAGE_PREDICTED_TOKENS, READY_MAGIC, STAGE_REPLY_STATS_WIRE_BYTES,
        STAGE_WIRE_FIXED_HEADER_BYTES, StageReply, StageStateHeader, StageWireMessage,
        WireMessageKind, WireReplyKind, read_stage_message, recv_ready, recv_reply,
        send_reply_message, write_stage_message,
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener as TokioTcpListener, TcpStream as TokioTcpStream},
    sync::{mpsc as tokio_mpsc, oneshot},
    task::JoinSet,
};

use crate::frontend::LaneSlot;

use super::{
    ShutdownWatch, StickyCancel,
    socket::{connect_downstream_socket, downstream_source_ip, resolve_downstream_endpoint},
    stage_drive::{ActiveDrive, DrainDrive, RetryBackoff},
    stage_execution::{
        CLIENT_READY_HELLO_OPT_IN_PEEK, client_ready_hello_enabled,
        send_client_ready_hello_if_enabled,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UpstreamReturnTarget {
    DirectToFinal,
    ReverseOnly,
}

impl UpstreamReturnTarget {
    #[must_use]
    pub(crate) fn resolve(config: &StageConfig, topology: Option<&StageTopology>) -> Self {
        let Some(downstream) = config.downstream.as_ref() else {
            return Self::ReverseOnly;
        };
        let Some(topology) = topology else {
            return Self::DirectToFinal;
        };
        let max_stage_index = topology.stages.iter().map(|stage| stage.stage_index).max();
        if max_stage_index.is_some_and(|max| downstream.stage_index < max) {
            Self::ReverseOnly
        } else {
            Self::DirectToFinal
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct RequestId(u64);

impl RequestId {
    #[must_use]
    pub(crate) const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct WireSessionId(u64);

impl WireSessionId {
    #[must_use]
    pub(crate) const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct SlotGeneration(NonZeroU64);

impl SlotGeneration {
    const INITIAL: Self = Self(NonZeroU64::MIN);

    #[must_use]
    fn advance(self) -> Self {
        Self(NonZeroU64::new(self.0.get().wrapping_add(1)).unwrap_or(NonZeroU64::MIN))
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct SinkWaiterId(NonZeroU64);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct PredictionReturnKey {
    request_id: RequestId,
    session_id: WireSessionId,
}

impl PredictionReturnKey {
    #[must_use]
    pub(crate) const fn new(request_id: RequestId, session_id: WireSessionId) -> Self {
        Self {
            request_id,
            session_id,
        }
    }

    #[must_use]
    pub(crate) const fn from_message(message: &StageWireMessage) -> Self {
        Self::new(
            RequestId::new(message.request_id),
            WireSessionId::new(message.session_id),
        )
    }

    #[must_use]
    pub(crate) const fn request_id(self) -> RequestId {
        self.request_id
    }

    #[must_use]
    pub(crate) const fn session_id(self) -> WireSessionId {
        self.session_id
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub(crate) enum SpeculativeStreamAttachment {
    Attached,
    Inactive,
}

#[derive(Debug)]
enum ReturnStreamError {
    ClosedBeforeNextReply,
    FrameRead(io::Error),
}

impl fmt::Display for ReturnStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClosedBeforeNextReply => f.write_str(
                "direct prediction return closed before the next reply: unexpected end of file",
            ),
            Self::FrameRead(error) => write!(f, "read direct prediction return: {error}"),
        }
    }
}

impl std::error::Error for ReturnStreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ClosedBeforeNextReply => None,
            Self::FrameRead(error) => Some(error),
        }
    }
}

enum ReturnEvent {
    Reply(Box<StageReply>),
    Error(ReturnStreamError),
    Disconnected,
}

#[derive(Clone)]
struct ReplySender(mpsc::Sender<ReturnEvent>);

impl ReplySender {
    #[must_use]
    fn deliver_reply(&self, reply: Box<StageReply>) -> StreamControl {
        if self.0.send(ReturnEvent::Reply(reply)).is_ok() {
            StreamControl::Continue
        } else {
            StreamControl::Stop
        }
    }

    fn deliver_error(&self, error: ReturnStreamError) {
        let _ = self.0.send(ReturnEvent::Error(error));
    }

    fn notify_disconnect(&self) {
        let _ = self.0.send(ReturnEvent::Disconnected);
    }
}

struct SinkStreamSender(mpsc::SyncSender<TcpStream>);

impl SinkStreamSender {
    #[must_use = "undelivered stream must be handled or rejected"]
    fn send(self, stream: TcpStream) -> std::result::Result<(), TcpStream> {
        self.0.send(stream).map_err(|error| error.0)
    }
}

struct AttachedStreamRequest {
    stream: TcpStream,
    reply_tx: ReplySender,
    waiter_cancel: ShutdownWatch,
    guard_cancel: ShutdownWatch,
    done: ReaderCompletion,
}

struct ReaderCompletion(mpsc::Sender<()>);

impl Drop for ReaderCompletion {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

struct ReturnReaderGuard {
    cancel: StickyCancel,
    done_rx: mpsc::Receiver<()>,
}

impl Drop for ReturnReaderGuard {
    fn drop(&mut self) {
        self.cancel.cancel();
        let _ = self.done_rx.recv();
    }
}

struct HubSlot {
    generation: SlotGeneration,
    reply_tx: ReplySender,
    cancel: Arc<StickyCancel>,
}

enum HubEvent {
    Register {
        key: PredictionReturnKey,
        lane_slot: Option<LaneSlot>,
        reply_tx: ReplySender,
        cancel: Arc<StickyCancel>,
        ack_tx: mpsc::SyncSender<Result<(usize, SlotGeneration)>>,
    },
    Unregister {
        slot_index: usize,
        generation: SlotGeneration,
    },
    AttachSpeculative(AttachedStreamRequest),
    ResolveInboundOpen {
        key: PredictionReturnKey,
        reply_tx: oneshot::Sender<Result<(ReplySender, ShutdownWatch)>>,
    },
    ServeReverseConnection {
        key: PredictionReturnKey,
        stream: TcpStream,
        done_tx: mpsc::SyncSender<Result<()>>,
    },
    #[cfg(test)]
    AcceptRawConnection {
        stream: TcpStream,
        open_timeout: Duration,
        done_tx: mpsc::SyncSender<Result<()>>,
    },
    #[cfg(test)]
    QueryHighWater {
        reply_tx: mpsc::SyncSender<usize>,
    },
    Shutdown,
}

pub struct PredictionReturnHub {
    reactor_tx: tokio_mpsc::UnboundedSender<HubEvent>,
    shutdown: Arc<StickyCancel>,
}

// Return sinks normally wait only until the matching generation reaches the
// final stage. Bound unmatched opens so they cannot retain sockets indefinitely
// without limit; a rejected preferred sink uses the existing reverse fallback.
const MAX_PENDING_PREDICTION_RETURN_SINKS: usize = 64;
const MAX_SINK_WAITERS: usize = 64;
const SINK_RENDEZVOUS_SLOTS: NonZeroUsize =
    NonZeroUsize::new(MAX_PENDING_PREDICTION_RETURN_SINKS + MAX_SINK_WAITERS).unwrap();
const PREDICTION_RETURN_OPEN_TIMEOUT: Duration = Duration::from_secs(5);
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);
const MAX_PREDICTION_RETURN_CONNECTIONS: NonZeroUsize = NonZeroUsize::new(1024).unwrap();
const REPLY_FIXED_HEADER_BYTES: usize = 12;
const REPLY_DRAFT_FOLLOWS_BIT: i32 = 1 << 8;
const MAX_REPLY_READOUT_SCORES: usize = 256;

#[must_use]
fn is_peer_disconnect(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::ConnectionReset
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::NotConnected
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::UnexpectedEof
    )
}

struct PendingOpenPermit(Arc<AtomicUsize>);

impl PendingOpenPermit {
    #[must_use]
    fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for PendingOpenPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct PendingReturnSink {
    stream: TcpStream,
    _permit: PendingOpenPermit,
}

impl PendingReturnSink {
    #[must_use = "constructed pending sink owns the nonblocking stream"]
    fn new(stream: TcpStream, permit: PendingOpenPermit) -> io::Result<Self> {
        stream.set_nonblocking(true)?;
        Ok(Self {
            stream,
            _permit: permit,
        })
    }

    #[must_use = "restored stream must be delivered to its consumer"]
    fn into_stream(self) -> io::Result<TcpStream> {
        let Self { stream, _permit: _ } = self;
        stream.set_nonblocking(false)?;
        Ok(stream)
    }

    #[must_use]
    fn is_peer_alive(&self) -> bool {
        let mut byte = [0_u8; 1];
        loop {
            match self.stream.peek(&mut byte) {
                Ok(0) => return false,
                Ok(_) => return true,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => return true,
                Err(error) if is_peer_disconnect(&error) => return false,
                Err(_) => return false,
            }
        }
    }
}

enum SinkEntry {
    Opened(PendingReturnSink),
    Waiting {
        waiter_id: SinkWaiterId,
        reply_tx: SinkStreamSender,
    },
}

enum SinkCommand {
    Open {
        key: PredictionReturnKey,
        stream: TcpStream,
        permit: PendingOpenPermit,
        ack_tx: mpsc::SyncSender<Result<()>>,
    },
    TryTake {
        key: PredictionReturnKey,
        reply_tx: mpsc::SyncSender<Option<TcpStream>>,
    },
    Take {
        key: PredictionReturnKey,
        waiter_id: SinkWaiterId,
        reply_tx: SinkStreamSender,
    },
    CancelWait {
        key: PredictionReturnKey,
        waiter_id: SinkWaiterId,
    },
    ReleaseSession {
        session_id: WireSessionId,
    },
}

#[derive(Clone)]
pub(crate) struct PredictionReturnSinks {
    cmd_tx: tokio_mpsc::UnboundedSender<SinkCommand>,
    next_waiter_id: Arc<AtomicU64>,
    pending_opened: Arc<AtomicUsize>,
}

pub(crate) struct SinkRendezvousDrive {
    cmd_rx: tokio_mpsc::UnboundedReceiver<SinkCommand>,
    entries: Box<[Option<(PredictionReturnKey, SinkEntry)>]>,
    opened_count: usize,
    max_opened: usize,
}

impl SinkRendezvousDrive {
    #[must_use]
    fn new(
        cmd_rx: tokio_mpsc::UnboundedReceiver<SinkCommand>,
        max_opened: usize,
        slot_count: NonZeroUsize,
    ) -> Self {
        let entries = (0..slot_count.get())
            .map(|_| None)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            cmd_rx,
            entries,
            opened_count: 0,
            max_opened,
        }
    }

    async fn step(&mut self) {
        match self.cmd_rx.recv().await {
            Some(command) => self.handle_command(command),
            None => pending::<()>().await,
        }
    }

    fn handle_command(&mut self, command: SinkCommand) {
        match command {
            SinkCommand::Open {
                key,
                stream,
                permit,
                ack_tx,
            } => {
                let result = self.handle_open(key, stream, permit);
                let _ = ack_tx.send(result);
            }
            SinkCommand::TryTake { key, reply_tx } => {
                let _ = reply_tx.send(self.handle_try_take(key));
            }
            SinkCommand::Take {
                key,
                waiter_id,
                reply_tx,
            } => self.handle_take(key, waiter_id, reply_tx),
            SinkCommand::CancelWait { key, waiter_id } => self.handle_cancel_wait(key, waiter_id),
            SinkCommand::ReleaseSession { session_id } => self.handle_release_session(session_id),
        }
    }

    #[must_use]
    fn find_key_index(&self, key: PredictionReturnKey) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| entry.as_ref().is_some_and(|(existing, _)| *existing == key))
    }

    fn record_opened_removed(&mut self) {
        self.opened_count -= 1;
    }

    fn prune_dead_opened(&mut self) {
        let mut pruned = 0_usize;
        for slot in &mut self.entries {
            let dead = matches!(
                slot,
                Some((_, SinkEntry::Opened(sink))) if !sink.is_peer_alive()
            );
            if dead {
                *slot = None;
                pruned += 1;
            }
        }
        self.opened_count -= pruned;
    }

    fn handle_open(
        &mut self,
        key: PredictionReturnKey,
        stream: TcpStream,
        permit: PendingOpenPermit,
    ) -> Result<()> {
        if let Some(index) = self.find_key_index(key) {
            let (_, existing) = self.entries[index].take().expect("occupied sink slot");
            match existing {
                SinkEntry::Waiting { reply_tx, .. } => {
                    drop(permit);
                    if reply_tx.send(stream).is_err() {
                        bail!("prediction return waiter timed out");
                    }
                    return Ok(());
                }
                SinkEntry::Opened(_) => {
                    self.record_opened_removed();
                    let sink = PendingReturnSink::new(stream, permit)
                        .context("set pending prediction return sink nonblocking")?;
                    self.entries[index] = Some((key, SinkEntry::Opened(sink)));
                    self.opened_count += 1;
                    return Ok(());
                }
            }
        }

        if self.opened_count >= self.max_opened
            || (self.opened_count > 0 && !self.entries.iter().any(Option::is_none))
        {
            self.prune_dead_opened();
        }
        if self.opened_count >= self.max_opened {
            bail!("too many pending prediction return sinks");
        }
        let Some(free_slot) = self.entries.iter_mut().find(|slot| slot.is_none()) else {
            bail!("too many pending prediction return sinks");
        };
        let sink = PendingReturnSink::new(stream, permit)
            .context("set pending prediction return sink nonblocking")?;
        *free_slot = Some((key, SinkEntry::Opened(sink)));
        self.opened_count += 1;
        Ok(())
    }

    #[must_use]
    fn handle_try_take(&mut self, key: PredictionReturnKey) -> Option<TcpStream> {
        let index = self.find_key_index(key)?;
        if !matches!(self.entries[index], Some((_, SinkEntry::Opened(_)))) {
            return None;
        }
        let Some((_, SinkEntry::Opened(sink))) = self.entries[index].take() else {
            return None;
        };
        self.record_opened_removed();
        if sink.is_peer_alive() {
            sink.into_stream().ok()
        } else {
            None
        }
    }

    fn handle_take(
        &mut self,
        key: PredictionReturnKey,
        waiter_id: SinkWaiterId,
        reply_tx: SinkStreamSender,
    ) {
        if let Some(index) = self.find_key_index(key) {
            let (_, existing) = self.entries[index].take().expect("occupied sink slot");
            if let SinkEntry::Opened(sink) = existing {
                self.record_opened_removed();
                if sink.is_peer_alive()
                    && let Ok(stream) = sink.into_stream()
                {
                    let _ = reply_tx.send(stream);
                    return;
                }
            }
            self.entries[index] = Some((
                key,
                SinkEntry::Waiting {
                    waiter_id,
                    reply_tx,
                },
            ));
            return;
        }

        if self.opened_count > 0 && !self.entries.iter().any(Option::is_none) {
            self.prune_dead_opened();
        }
        if let Some(free_slot) = self.entries.iter_mut().find(|slot| slot.is_none()) {
            *free_slot = Some((
                key,
                SinkEntry::Waiting {
                    waiter_id,
                    reply_tx,
                },
            ));
        }
    }

    fn handle_cancel_wait(&mut self, key: PredictionReturnKey, waiter_id: SinkWaiterId) {
        let Some(index) = self.find_key_index(key) else {
            return;
        };
        if matches!(
            self.entries[index],
            Some((_, SinkEntry::Waiting { waiter_id: id, .. })) if id == waiter_id
        ) {
            self.entries[index] = None;
        }
    }

    fn handle_release_session(&mut self, session_id: WireSessionId) {
        let mut released_opened = 0_usize;
        for slot in &mut self.entries {
            if !slot
                .as_ref()
                .is_some_and(|(key, _)| key.session_id() == session_id)
            {
                continue;
            }
            match slot.take() {
                Some((_, SinkEntry::Opened(_))) => released_opened += 1,
                Some((_, SinkEntry::Waiting { .. })) | None => {}
            }
        }
        self.opened_count -= released_opened;
    }
}

impl ActiveDrive for SinkRendezvousDrive {
    type Draining = Self;

    fn step_active(&mut self) -> impl Future<Output = ()> + Send {
        self.step()
    }

    fn into_draining(self) -> Self::Draining {
        self
    }
}

impl DrainDrive for SinkRendezvousDrive {
    fn step_draining(&mut self) -> impl Future<Output = ()> + Send {
        self.step()
    }

    async fn stop(self) {
        drop(self);
    }
}

#[cfg(test)]
pub(in crate::binary_transport) struct SinkRendezvousTestGuard {
    shutdown: StickyCancel,
    thread: Option<JoinHandle<()>>,
}

#[cfg(test)]
impl Drop for SinkRendezvousTestGuard {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) struct FinalStageReturnChannels<'a> {
    pending_sinks: &'a PredictionReturnSinks,
    primary: Option<(PredictionReturnKey, TcpStream)>,
    overflow: BTreeMap<PredictionReturnKey, TcpStream>,
}

impl<'a> FinalStageReturnChannels<'a> {
    #[must_use]
    pub(crate) const fn new(pending_sinks: &'a PredictionReturnSinks) -> Self {
        Self {
            pending_sinks,
            primary: None,
            overflow: BTreeMap::new(),
        }
    }

    #[must_use]
    pub(crate) const fn pending_sinks(&self) -> &'a PredictionReturnSinks {
        self.pending_sinks
    }

    #[must_use]
    pub(crate) fn contains(&self, key: PredictionReturnKey) -> bool {
        self.primary.as_ref().is_some_and(|(k, _)| *k == key)
            || (!self.overflow.is_empty() && self.overflow.contains_key(&key))
    }

    #[must_use]
    pub(crate) fn get_mut(&mut self, key: PredictionReturnKey) -> Option<&mut TcpStream> {
        match self.primary.as_mut() {
            Some((primary_key, stream)) if *primary_key == key => Some(stream),
            _ => self.overflow.get_mut(&key),
        }
    }

    pub(crate) fn insert(&mut self, key: PredictionReturnKey, stream: TcpStream) {
        if self.primary.as_ref().is_some_and(|(k, _)| *k == key) || self.primary.is_none() {
            self.primary = Some((key, stream));
        } else {
            self.overflow.insert(key, stream);
        }
    }

    pub(crate) fn release_session(&mut self, session_id: WireSessionId) {
        self.overflow
            .retain(|key, _| key.session_id() != session_id);
        if self
            .primary
            .as_ref()
            .is_some_and(|(key, _)| key.session_id() == session_id)
        {
            self.primary = self.overflow.pop_first();
        }
        self.pending_sinks.remove_session(session_id);
    }
}

pub(crate) enum StageReturnEgress<'a> {
    Intermediate,
    FinalStage(FinalStageReturnChannels<'a>),
}

impl<'a> StageReturnEgress<'a> {
    #[must_use]
    pub(crate) fn for_stage(
        config: &StageConfig,
        prediction_return_sinks: Option<&'a PredictionReturnSinks>,
    ) -> Self {
        if config.downstream.is_some() {
            return Self::Intermediate;
        }
        match prediction_return_sinks {
            Some(pending_sinks) => Self::FinalStage(FinalStageReturnChannels::new(pending_sinks)),
            None => Self::Intermediate,
        }
    }

    #[must_use]
    pub(crate) fn get_mut(&mut self, key: PredictionReturnKey) -> Option<&mut TcpStream> {
        match self {
            Self::Intermediate => None,
            Self::FinalStage(channels) => channels.get_mut(key),
        }
    }

    pub(crate) fn release_session(&mut self, session_id: WireSessionId) {
        if let Self::FinalStage(channels) = self {
            channels.release_session(session_id);
        }
    }
}

impl Drop for PredictionReturnHub {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub struct PredictionReturnListener {
    thread: Option<JoinHandle<()>>,
    hub: Arc<PredictionReturnHub>,
}

impl PredictionReturnListener {
    pub fn start(bind_addr: SocketAddr) -> Result<Self> {
        Self::start_with_connection_limit(bind_addr, MAX_PREDICTION_RETURN_CONNECTIONS)
    }

    pub(crate) fn start_unlistening() -> Result<Self> {
        Self::spawn_with_listener(None, MAX_PREDICTION_RETURN_CONNECTIONS)
    }

    fn start_with_connection_limit(
        bind_addr: SocketAddr,
        connection_limit: NonZeroUsize,
    ) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("bind direct prediction return listener {bind_addr}"))?;
        listener
            .set_nonblocking(true)
            .context("set direct prediction return listener nonblocking")?;
        Self::spawn_with_listener(Some((listener, connection_limit)), connection_limit)
    }

    fn spawn_with_listener(
        listener: Option<(TcpListener, NonZeroUsize)>,
        slot_capacity: NonZeroUsize,
    ) -> Result<Self> {
        let shutdown = Arc::new(StickyCancel::new());
        let (reactor_tx, event_rx) = tokio_mpsc::unbounded_channel();
        let weak_tx = reactor_tx.downgrade();
        let shutdown_watch = shutdown.subscribe();
        let thread = spawn_reactor_thread(
            listener,
            slot_capacity,
            Arc::clone(&shutdown),
            shutdown_watch,
            event_rx,
            weak_tx,
        )?;
        let hub = Arc::new(PredictionReturnHub {
            reactor_tx,
            shutdown,
        });
        Ok(Self {
            thread: Some(thread),
            hub,
        })
    }

    #[must_use]
    pub fn hub(&self) -> Arc<PredictionReturnHub> {
        Arc::clone(&self.hub)
    }
}

fn spawn_reactor_thread(
    listener: Option<(TcpListener, NonZeroUsize)>,
    slot_capacity: NonZeroUsize,
    shutdown_trigger: Arc<StickyCancel>,
    shutdown: ShutdownWatch,
    event_rx: tokio_mpsc::UnboundedReceiver<HubEvent>,
    self_tx: tokio_mpsc::WeakUnboundedSender<HubEvent>,
) -> Result<JoinHandle<()>> {
    let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
    let thread = thread::Builder::new()
        .name("prediction-return-reactor".to_string())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_io()
                .enable_time()
                .build()
                .context("build direct prediction return Tokio runtime")
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                    return;
                }
            };
            runtime.block_on(async move {
                let tokio_listener = match listener {
                    Some((std_listener, limit)) => match TokioTcpListener::from_std(std_listener)
                        .context("adopt direct prediction return listener into Tokio")
                    {
                        Ok(tokio_listener) => Some((tokio_listener, limit)),
                        Err(error) => {
                            let _ = ready_tx.send(Err(error));
                            return;
                        }
                    },
                    None => None,
                };
                let mut drive = HubDrive::new(
                    tokio_listener,
                    slot_capacity,
                    event_rx,
                    self_tx,
                    shutdown_trigger,
                    shutdown,
                );
                let _ = ready_tx.send(Ok(()));
                while !drive.is_stopping() {
                    drive.step_active().await;
                }
                DrainDrive::stop(drive.into_draining()).await;
            });
        })
        .context("spawn direct prediction return reactor thread")?;
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(thread),
        Ok(Err(error)) => {
            let _ = thread.join();
            Err(error)
        }
        Err(_) => {
            let _ = thread.join();
            bail!("direct prediction return reactor exited during startup")
        }
    }
}

async fn accept_next(
    listener: Option<&(TokioTcpListener, NonZeroUsize)>,
) -> io::Result<TokioTcpStream> {
    match listener {
        Some((listener, _)) => listener.accept().await.map(|(stream, _)| stream),
        None => pending().await,
    }
}

pub(in crate::binary_transport) struct HubDrive {
    listener: Option<(TokioTcpListener, NonZeroUsize)>,
    accept_backoff: RetryBackoff,
    active_connections: Arc<AtomicUsize>,
    core: HubDriveCore,
}

pub(in crate::binary_transport) struct HubDrainDrive {
    core: HubDriveCore,
}

struct HubDriveCore {
    keys: Box<[Option<PredictionReturnKey>]>,
    slots: Box<[Option<HubSlot>]>,
    high_water: usize,
    next_generation: SlotGeneration,
    event_rx: tokio_mpsc::UnboundedReceiver<HubEvent>,
    self_tx: tokio_mpsc::WeakUnboundedSender<HubEvent>,
    shutdown_trigger: Arc<StickyCancel>,
    shutdown: ShutdownWatch,
    tasks: JoinSet<()>,
}

impl HubDriveCore {
    #[must_use]
    fn new(
        slot_capacity: NonZeroUsize,
        event_rx: tokio_mpsc::UnboundedReceiver<HubEvent>,
        self_tx: tokio_mpsc::WeakUnboundedSender<HubEvent>,
        shutdown_trigger: Arc<StickyCancel>,
        shutdown: ShutdownWatch,
    ) -> Self {
        let capacity = slot_capacity.get();
        let keys = (0..capacity)
            .map(|_| None)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let slots = (0..capacity)
            .map(|_| None)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            keys,
            slots,
            high_water: 0,
            next_generation: SlotGeneration::INITIAL,
            event_rx,
            self_tx,
            shutdown_trigger,
            shutdown,
            tasks: JoinSet::new(),
        }
    }

    fn trim_high_water(&mut self) {
        while self.high_water > 0 && self.keys[self.high_water - 1].is_none() {
            self.high_water -= 1;
        }
    }

    fn handle_event(&mut self, event: HubEvent) -> StreamControl {
        match event {
            HubEvent::Register {
                key,
                lane_slot,
                reply_tx,
                cancel,
                ack_tx,
            } => {
                self.handle_register(key, lane_slot, reply_tx, cancel, ack_tx);
                StreamControl::Continue
            }
            HubEvent::Unregister {
                slot_index,
                generation,
            } => {
                self.handle_unregister(slot_index, generation);
                StreamControl::Continue
            }
            HubEvent::AttachSpeculative(attached) => {
                spawn_attached_stream(&mut self.tasks, attached, self.shutdown.clone());
                StreamControl::Continue
            }
            HubEvent::ResolveInboundOpen { key, reply_tx } => {
                let _ = reply_tx.send(self.lookup_waiter(key));
                StreamControl::Continue
            }
            HubEvent::ServeReverseConnection {
                key,
                stream,
                done_tx,
            } => {
                self.spawn_reverse_connection(key, stream, done_tx);
                StreamControl::Continue
            }
            #[cfg(test)]
            HubEvent::AcceptRawConnection {
                stream,
                open_timeout,
                done_tx,
            } => {
                self.spawn_raw_connection_for_test(stream, open_timeout, done_tx);
                StreamControl::Continue
            }
            #[cfg(test)]
            HubEvent::QueryHighWater { reply_tx } => {
                let _ = reply_tx.send(self.high_water);
                StreamControl::Continue
            }
            HubEvent::Shutdown => StreamControl::Stop,
        }
    }

    fn handle_register(
        &mut self,
        key: PredictionReturnKey,
        lane_slot: Option<LaneSlot>,
        reply_tx: ReplySender,
        cancel: Arc<StickyCancel>,
        ack_tx: mpsc::SyncSender<Result<(usize, SlotGeneration)>>,
    ) {
        if self.shutdown.is_requested() {
            let _ = ack_tx.send(Err(anyhow!("prediction return hub is shut down")));
            return;
        }
        let existing_index = self.keys[..self.high_water]
            .iter()
            .position(|entry| *entry == Some(key));

        let usable_slot = lane_slot.map(LaneSlot::index).filter(|&slot_index| {
            self.keys
                .get(slot_index)
                .is_some_and(|entry| entry.is_none_or(|existing| existing == key))
        });

        let target_index = if let Some(slot_index) = usable_slot {
            if let Some(prev_index) = existing_index.filter(|&index| index != slot_index) {
                self.keys[prev_index] = None;
                if let Some(prev) = self.slots[prev_index].take() {
                    prev.cancel.cancel();
                    prev.reply_tx.notify_disconnect();
                }
            }
            Some(slot_index)
        } else {
            existing_index.or_else(|| self.keys.iter().position(Option::is_none))
        };

        let Some(slot_index) = target_index else {
            let _ = ack_tx.send(Err(anyhow!("prediction return hub slot capacity exceeded")));
            return;
        };

        if let Some(previous) = self.slots[slot_index].take() {
            debug_assert_eq!(self.keys[slot_index], Some(key));
            previous.cancel.cancel();
            previous.reply_tx.notify_disconnect();
        }
        let generation = self.next_generation;
        self.next_generation = generation.advance();
        self.keys[slot_index] = Some(key);
        self.slots[slot_index] = Some(HubSlot {
            generation,
            reply_tx,
            cancel,
        });
        self.high_water = self.high_water.max(slot_index + 1);
        self.trim_high_water();
        let _ = ack_tx.send(Ok((slot_index, generation)));
    }

    fn handle_unregister(&mut self, slot_index: usize, generation: SlotGeneration) {
        if let Some(slot_ref) = self.slots.get_mut(slot_index)
            && slot_ref
                .as_ref()
                .is_some_and(|existing| existing.generation == generation)
            && let Some(removed) = slot_ref.take()
        {
            self.keys[slot_index] = None;
            removed.cancel.cancel();
            self.trim_high_water();
        }
    }

    fn lookup_waiter(&self, key: PredictionReturnKey) -> Result<(ReplySender, ShutdownWatch)> {
        if self.shutdown.is_requested() {
            bail!("prediction return hub is shut down");
        }
        let slot_index = self.keys[..self.high_water]
            .iter()
            .position(|entry| *entry == Some(key))
            .ok_or_else(|| {
                anyhow!(
                    "no prediction return waiter for request {}",
                    key.request_id()
                )
            })?;
        let slot = self.slots[slot_index]
            .as_ref()
            .expect("occupied key index must match occupied slot");
        Ok((slot.reply_tx.clone(), slot.cancel.subscribe()))
    }

    fn spawn_reverse_connection(
        &mut self,
        key: PredictionReturnKey,
        stream: TcpStream,
        done_tx: mpsc::SyncSender<Result<()>>,
    ) {
        let (reply_tx, waiter_cancel) = match self.lookup_waiter(key) {
            Ok(waiter) => waiter,
            Err(error) => {
                let _ = done_tx.send(Err(error));
                return;
            }
        };
        if let Err(error) = stream
            .set_nonblocking(true)
            .context("set direct prediction return stream nonblocking")
        {
            let _ = done_tx.send(Err(error));
            return;
        }
        let _ = stream.set_nodelay(true);
        let stream = match TokioTcpStream::from_std(stream)
            .context("adopt direct prediction return stream into Tokio")
        {
            Ok(stream) => stream,
            Err(error) => {
                let _ = done_tx.send(Err(error));
                return;
            }
        };
        let hub_shutdown = self.shutdown.clone();
        self.tasks.spawn(async move {
            let mut cancel = CancelSet {
                hub_shutdown,
                waiter_cancel,
                scope: ReaderCancelScope::AcceptedConnection,
            };
            let result = ActiveReturnStream::new(stream)
                .run(&reply_tx, &mut cancel)
                .await;
            let _ = done_tx.send(result);
        });
    }

    #[cfg(test)]
    fn spawn_raw_connection_for_test(
        &mut self,
        stream: TcpStream,
        open_timeout: Duration,
        done_tx: mpsc::SyncSender<Result<()>>,
    ) {
        if let Err(error) = stream
            .set_nonblocking(true)
            .context("set direct prediction return stream nonblocking")
        {
            let _ = done_tx.send(Err(error));
            return;
        }
        let _ = stream.set_nodelay(true);
        let stream = match TokioTcpStream::from_std(stream)
            .context("adopt direct prediction return stream into Tokio")
        {
            Ok(stream) => stream,
            Err(error) => {
                let _ = done_tx.send(Err(error));
                return;
            }
        };
        let self_tx = self.self_tx.clone();
        let task_shutdown = self.shutdown.clone();
        self.tasks.spawn(async move {
            let result = handle_prediction_return_connection_async(
                self_tx,
                task_shutdown,
                stream,
                open_timeout,
            )
            .await;
            let _ = done_tx.send(result);
        });
    }

    async fn stop(self) {
        let Self {
            mut keys,
            mut slots,
            high_water,
            next_generation: _,
            event_rx,
            self_tx: _,
            shutdown_trigger,
            shutdown: _,
            mut tasks,
        } = self;
        shutdown_trigger.cancel();
        drop(event_rx);
        for index in 0..high_water {
            keys[index] = None;
            if let Some(occupied) = slots[index].take() {
                occupied.cancel.cancel();
                occupied.reply_tx.notify_disconnect();
            }
        }
        while tasks.join_next().await.is_some() {}
    }
}

impl HubDrive {
    #[must_use]
    fn new(
        listener: Option<(TokioTcpListener, NonZeroUsize)>,
        slot_capacity: NonZeroUsize,
        event_rx: tokio_mpsc::UnboundedReceiver<HubEvent>,
        self_tx: tokio_mpsc::WeakUnboundedSender<HubEvent>,
        shutdown_trigger: Arc<StickyCancel>,
        shutdown: ShutdownWatch,
    ) -> Self {
        Self {
            listener,
            accept_backoff: RetryBackoff::new(),
            active_connections: Arc::new(AtomicUsize::new(0)),
            core: HubDriveCore::new(slot_capacity, event_rx, self_tx, shutdown_trigger, shutdown),
        }
    }

    #[must_use]
    fn is_stopping(&self) -> bool {
        self.core.shutdown.is_requested()
    }

    fn handle_accept_result(&mut self, accepted: io::Result<TokioTcpStream>) {
        match accepted {
            Ok(stream) => self.spawn_accepted_connection(stream),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => {
                tracing::warn!("direct prediction return listener accept failed: {error}");
                self.accept_backoff.arm(ACCEPT_ERROR_BACKOFF);
            }
        }
    }

    fn spawn_accepted_connection(&mut self, stream: TokioTcpStream) {
        let Some((_, connection_limit)) = self.listener.as_ref() else {
            return;
        };
        let Some(slot) = ConnectionSlot::claim(&self.active_connections, *connection_limit) else {
            return;
        };
        let _ = stream.set_nodelay(true);
        let self_tx = self.core.self_tx.clone();
        let task_shutdown = self.core.shutdown.clone();
        self.core.tasks.spawn(async move {
            let _slot = slot;
            if let Err(error) = handle_prediction_return_connection_async(
                self_tx,
                task_shutdown,
                stream,
                PREDICTION_RETURN_OPEN_TIMEOUT,
            )
            .await
            {
                tracing::warn!("direct prediction return connection failed: {error:#}");
            }
        });
    }
}

impl ActiveDrive for HubDrive {
    type Draining = HubDrainDrive;

    async fn step_active(&mut self) {
        if self.core.shutdown.is_requested() {
            return;
        }
        let mut shutdown_watch = self.core.shutdown.clone();
        let has_listener = self.listener.is_some();
        let listener = self.listener.as_ref();
        let accept_backoff = &mut self.accept_backoff;
        let accepted_outcome = tokio::select! {
            biased;
            () = shutdown_watch.wait() => None,
            Some(_) = self.core.tasks.join_next(), if !self.core.tasks.is_empty() => None,
            event = self.core.event_rx.recv() => {
                match event {
                    Some(event) => {
                        if matches!(self.core.handle_event(event), StreamControl::Stop) {
                            self.core.shutdown_trigger.cancel();
                        }
                    }
                    None => {
                        self.core.shutdown_trigger.cancel();
                    }
                }
                None
            }
            accepted = accept_backoff.poll_or_wait(|| accept_next(listener)), if has_listener => {
                accepted
            }
        };
        if let Some(accepted) = accepted_outcome {
            self.handle_accept_result(accepted);
        }
    }

    fn into_draining(self) -> Self::Draining {
        drop(self.listener);
        HubDrainDrive { core: self.core }
    }
}

impl DrainDrive for HubDrainDrive {
    async fn step_draining(&mut self) {
        if self.core.shutdown.is_requested() {
            return;
        }
        let mut shutdown_watch = self.core.shutdown.clone();
        tokio::select! {
            biased;
            () = shutdown_watch.wait() => {}
            Some(_) = self.core.tasks.join_next(), if !self.core.tasks.is_empty() => {}
            event = self.core.event_rx.recv() => {
                match event {
                    Some(event) => {
                        if matches!(self.core.handle_event(event), StreamControl::Stop) {
                            self.core.shutdown_trigger.cancel();
                        }
                    }
                    None => {
                        self.core.shutdown_trigger.cancel();
                    }
                }
            }
        }
    }

    async fn stop(self) {
        self.core.stop().await;
    }
}

fn spawn_attached_stream(
    tasks: &mut JoinSet<()>,
    attached: AttachedStreamRequest,
    hub_shutdown: ShutdownWatch,
) {
    if attached.guard_cancel.is_requested()
        || attached.waiter_cancel.is_requested()
        || hub_shutdown.is_requested()
    {
        return;
    }
    let AttachedStreamRequest {
        stream,
        reply_tx,
        waiter_cancel,
        guard_cancel,
        done,
    } = attached;
    if let Err(error) = stream.set_nonblocking(true) {
        tracing::warn!("direct prediction return reader failed: set nonblocking: {error}");
        return;
    }
    let _ = stream.set_nodelay(true);
    let stream = match TokioTcpStream::from_std(stream) {
        Ok(stream) => stream,
        Err(error) => {
            tracing::warn!("direct prediction return reader failed: adopt Tokio stream: {error}");
            return;
        }
    };
    tasks.spawn(async move {
        let _done = done;
        let mut cancel = CancelSet {
            hub_shutdown,
            waiter_cancel,
            scope: ReaderCancelScope::SpeculativeGuard(guard_cancel),
        };
        if let Err(error) = serve_speculative_return_stream(stream, &reply_tx, &mut cancel).await {
            tracing::warn!("direct prediction return reader failed: {error:#}");
        }
    });
}

/// One of the listener's connection slots, released when dropped.
struct ConnectionSlot(Arc<AtomicUsize>);

impl ConnectionSlot {
    #[must_use]
    fn claim(active: &Arc<AtomicUsize>, limit: NonZeroUsize) -> Option<Self> {
        let limit = limit.get();
        active
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < limit).then_some(count + 1)
            })
            .ok()
            .map(|_| Self(Arc::clone(active)))
    }
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for PredictionReturnListener {
    fn drop(&mut self) {
        self.hub.shutdown();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

enum ReaderCancelScope {
    AcceptedConnection,
    SpeculativeGuard(ShutdownWatch),
}

struct CancelSet {
    hub_shutdown: ShutdownWatch,
    waiter_cancel: ShutdownWatch,
    scope: ReaderCancelScope,
}

impl CancelSet {
    #[must_use]
    fn is_cancelled(&self) -> bool {
        self.hub_shutdown.is_requested()
            || self.waiter_cancel.is_requested()
            || match &self.scope {
                ReaderCancelScope::AcceptedConnection => false,
                ReaderCancelScope::SpeculativeGuard(guard_cancel) => guard_cancel.is_requested(),
            }
    }

    async fn cancelled(&mut self) {
        if self.is_cancelled() {
            return;
        }
        match &mut self.scope {
            ReaderCancelScope::SpeculativeGuard(guard_cancel) => {
                tokio::select! {
                    () = self.hub_shutdown.wait() => {}
                    () = self.waiter_cancel.wait() => {}
                    () = guard_cancel.wait() => {}
                }
            }
            ReaderCancelScope::AcceptedConnection => {
                tokio::select! {
                    () = self.hub_shutdown.wait() => {}
                    () = self.waiter_cancel.wait() => {}
                }
            }
        }
    }
}

async fn consume_optional_client_ready_hello_async(stream: &mut TokioTcpStream) -> Result<()> {
    if !client_ready_hello_enabled() {
        return Ok(());
    }
    let mut bytes = [0_u8; 4];
    match tokio::time::timeout(CLIENT_READY_HELLO_OPT_IN_PEEK, stream.peek(&mut bytes)).await {
        Ok(Ok(4)) if i32::from_le_bytes(bytes) == READY_MAGIC => {
            let mut consumed = [0_u8; 4];
            stream
                .read_exact(&mut consumed)
                .await
                .context("consume client ready hello")?;
            if i32::from_le_bytes(consumed) != READY_MAGIC {
                bail!("stage ready magic mismatch");
            }
            tracing::debug!("binary consumed client ready hello");
        }
        Ok(Ok(_)) | Err(_) => {}
        Ok(Err(error)) => return Err(error).context("peek optional client ready hello"),
    }
    Ok(())
}

async fn send_ready_async(stream: &mut TokioTcpStream) -> io::Result<()> {
    stream.write_all(&READY_MAGIC.to_le_bytes()).await
}

async fn read_prediction_return_open_async(
    stream: &mut TokioTcpStream,
) -> Result<StageWireMessage> {
    let mut header = [0_u8; STAGE_WIRE_FIXED_HEADER_BYTES];
    match stream.read_exact(&mut header).await {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            bail!("direct prediction return closed before its open message");
        }
        Err(error) => return Err(error).context("read direct prediction return open header"),
    }
    parse_prediction_return_open_header(header)
}

fn parse_prediction_return_open_header(
    header: [u8; STAGE_WIRE_FIXED_HEADER_BYTES],
) -> Result<StageWireMessage> {
    let read_i32 = |offset: usize| {
        let mut bytes = [0_u8; 4];
        bytes.copy_from_slice(&header[offset..offset + 4]);
        i32::from_le_bytes(bytes)
    };

    let kind = WireMessageKind::try_from(read_i32(0))
        .context("parse direct prediction return open kind")?;
    if kind != WireMessageKind::PredictionReturnOpen {
        bail!("expected prediction return open message");
    }

    // Prediction-return opens are fixed routing headers. Reject fields that
    // would make the generic decoder read or allocate a variable-length body.
    if [4, 8, 12, 16]
        .into_iter()
        .any(|offset| read_i32(offset) != 0)
    {
        bail!("noncanonical prediction return open message");
    }

    let open = read_stage_message(io::Cursor::new(header), 0)
        .context("parse direct prediction return open")?;
    if open.state != StageStateHeader::new(kind) {
        bail!("noncanonical prediction return open message");
    }
    Ok(open)
}

async fn handle_prediction_return_connection_async(
    reactor_tx: tokio_mpsc::WeakUnboundedSender<HubEvent>,
    mut shutdown: ShutdownWatch,
    mut stream: TokioTcpStream,
    open_timeout: Duration,
) -> Result<()> {
    let open = tokio::select! {
        biased;
        () = shutdown.wait() => return Ok(()),
        result = tokio::time::timeout(open_timeout, async {
            consume_optional_client_ready_hello_async(&mut stream)
                .await
                .context("consume optional direct prediction return client ready hello")?;
            send_ready_async(&mut stream)
                .await
                .context("send direct prediction return ready")?;
            read_prediction_return_open_async(&mut stream).await
        }) => match result {
            Ok(open) => open?,
            Err(_) => bail!("direct prediction return open did not arrive in time"),
        }
    };
    let Some(reactor_tx) = reactor_tx.upgrade() else {
        return Ok(());
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    let key = PredictionReturnKey::from_message(&open);
    if reactor_tx
        .send(HubEvent::ResolveInboundOpen { key, reply_tx })
        .is_err()
    {
        return Ok(());
    }
    drop(reactor_tx);
    let (reply_tx, waiter_cancel) = match reply_rx.await {
        Ok(result) => result?,
        Err(_) => return Ok(()),
    };
    let mut cancel = CancelSet {
        hub_shutdown: shutdown,
        waiter_cancel,
        scope: ReaderCancelScope::AcceptedConnection,
    };
    ActiveReturnStream::new(stream)
        .run(&reply_tx, &mut cancel)
        .await
}

#[cfg(test)]
fn handle_prediction_return_connection(
    hub: Arc<PredictionReturnHub>,
    stream: TcpStream,
) -> Result<()> {
    handle_prediction_return_connection_within(hub, stream, PREDICTION_RETURN_OPEN_TIMEOUT)
}

#[cfg(test)]
fn handle_prediction_return_connection_within(
    hub: Arc<PredictionReturnHub>,
    stream: TcpStream,
    open_timeout: Duration,
) -> Result<()> {
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    hub.reactor_tx
        .send(HubEvent::AcceptRawConnection {
            stream,
            open_timeout,
            done_tx,
        })
        .map_err(|_| anyhow!("prediction return hub is shut down"))?;
    match done_rx.recv() {
        Ok(result) => result,
        Err(_) if hub.is_shutdown() => Ok(()),
        Err(_) => bail!("prediction return reactor exited before completing connection"),
    }
}

impl PredictionReturnHub {
    #[must_use]
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.is_cancelled()
    }

    #[must_use]
    fn subscribe_shutdown(&self) -> ShutdownWatch {
        self.shutdown.subscribe()
    }

    pub fn shutdown(&self) {
        self.shutdown.cancel();
        let _ = self.reactor_tx.send(HubEvent::Shutdown);
    }

    #[cfg(test)]
    pub(crate) fn register(&self, key: PredictionReturnKey) -> Result<PredictionReturnReceiver> {
        self.register_with_slot(key, None)
    }

    #[cfg(test)]
    pub(crate) fn register_for_lane(
        &self,
        key: PredictionReturnKey,
        lane_slot: LaneSlot,
    ) -> Result<PredictionReturnReceiver> {
        self.register_with_slot(key, Some(lane_slot))
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn high_water_for_test(&self) -> usize {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.reactor_tx
            .send(HubEvent::QueryHighWater { reply_tx })
            .expect("hub reactor must accept high-water query");
        reply_rx
            .recv()
            .expect("hub reactor must answer high-water query")
    }

    pub(crate) fn register_with_slot(
        &self,
        key: PredictionReturnKey,
        lane_slot: Option<LaneSlot>,
    ) -> Result<PredictionReturnReceiver> {
        if self.is_shutdown() {
            bail!("prediction return hub is shut down");
        }
        let (sender, receiver) = mpsc::channel();
        let reply_tx = ReplySender(sender);
        let cancel = Arc::new(StickyCancel::new());
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        self.reactor_tx
            .send(HubEvent::Register {
                key,
                lane_slot,
                reply_tx: reply_tx.clone(),
                cancel: Arc::clone(&cancel),
                ack_tx,
            })
            .map_err(|_| anyhow!("prediction return hub is shut down"))?;
        let (slot_index, generation) = ack_rx
            .recv()
            .map_err(|_| anyhow!("prediction return hub is shut down"))??;
        Ok(PredictionReturnReceiver {
            reply_tx,
            receiver,
            cancel,
            attached_reader: None,
            hub_reactor_tx: self.reactor_tx.clone(),
            hub_shutdown: self.subscribe_shutdown(),
            slot_index,
            generation,
        })
    }

    pub(crate) fn handle_return_connection(
        &self,
        open: StageWireMessage,
        stream: TcpStream,
    ) -> Result<()> {
        if open.kind != WireMessageKind::PredictionReturnOpen {
            bail!("expected prediction return open message");
        }
        if self.is_shutdown() {
            bail!("prediction return hub is shut down");
        }
        let key = PredictionReturnKey::from_message(&open);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        self.reactor_tx
            .send(HubEvent::ServeReverseConnection {
                key,
                stream,
                done_tx,
            })
            .map_err(|_| anyhow!("prediction return hub is shut down"))?;
        match done_rx.recv() {
            Ok(result) => result,
            Err(_) if self.is_shutdown() => Ok(()),
            Err(_) => bail!("prediction return reactor exited before completing connection"),
        }
    }
}

async fn read_exact_append(
    stream: &mut TokioTcpStream,
    buf: &mut Vec<u8>,
    count: usize,
) -> io::Result<()> {
    let start = buf.len();
    let new_len = start
        .checked_add(count)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "reply frame length overflow"))?;
    buf.resize(new_len, 0);
    stream.read_exact(&mut buf[start..]).await?;
    Ok(())
}

#[must_use]
fn read_le_i32(slice: &[u8]) -> i32 {
    let mut bytes = [0_u8; 4];
    bytes.copy_from_slice(slice);
    i32::from_le_bytes(bytes)
}

fn checked_reply_count(
    value: i32,
    max: usize,
    negative_message: &'static str,
    too_large_message: &'static str,
) -> io::Result<usize> {
    let count = usize::try_from(value)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, negative_message))?;
    if count > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            too_large_message,
        ));
    }
    Ok(count)
}

struct InFlightReplyHeader {
    header: [u8; REPLY_FIXED_HEADER_BYTES],
    read: NonZeroUsize,
}

enum FrameStart {
    Started(InFlightReplyHeader),
    ClosedBeforeFrame,
    Cancelled,
}

enum FinishedFrame {
    Reply(Box<StageReply>),
    Cancelled,
}

enum StreamControl {
    Continue,
    Stop,
}

async fn read_reply_frame_after_first_read(
    stream: &mut TokioTcpStream,
    in_flight: InFlightReplyHeader,
    frame: &mut Vec<u8>,
) -> io::Result<StageReply> {
    let mut header = in_flight.header;
    let first_read = in_flight.read.get();
    if first_read < header.len() {
        stream.read_exact(&mut header[first_read..]).await?;
    }
    let kind = WireReplyKind::try_from(read_le_i32(&header[0..4]))?;
    if kind == WireReplyKind::Receipts {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "a receipts reply is read by recv_receipts_reply",
        ));
    }
    let predicted_count = checked_reply_count(
        read_le_i32(&header[8..12]),
        MAX_STAGE_PREDICTED_TOKENS,
        "negative predicted token count",
        "predicted token count exceeds maximum",
    )?;
    let fixed_tail = predicted_count
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(8))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "reply tail length overflow"))?;
    let expected_cap = header
        .len()
        .checked_add(fixed_tail)
        .and_then(|bytes| bytes.checked_add(STAGE_REPLY_STATS_WIRE_BYTES))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "reply frame size overflow"))?;
    frame.clear();
    if frame.capacity() < expected_cap {
        frame.reserve(expected_cap - frame.capacity());
    }
    frame.extend_from_slice(&header);
    read_exact_append(stream, frame, fixed_tail).await?;

    let draft_marker = read_le_i32(&frame[frame.len() - 4..]) & !REPLY_DRAFT_FOLLOWS_BIT;
    match draft_marker {
        0 => {}
        1 | 2 => {
            read_exact_append(stream, frame, 4).await?;
            let draft_tokens = checked_reply_count(
                read_le_i32(&frame[frame.len() - 4..]),
                MAX_STAGE_PREDICTED_TOKENS,
                "negative native MTP draft token count",
                "native MTP draft token count exceeds maximum",
            )?;
            let draft_tail = draft_tokens
                .checked_mul(4)
                .and_then(|bytes| bytes.checked_add(8))
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "draft tail length overflow")
                })?;
            read_exact_append(stream, frame, draft_tail).await?;
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown native MTP draft reply marker",
            ));
        }
    }

    read_exact_append(stream, frame, STAGE_REPLY_STATS_WIRE_BYTES).await?;

    if kind == WireReplyKind::TokenScores {
        read_exact_append(stream, frame, 4).await?;
        let mut count_bytes = [0_u8; 4];
        count_bytes.copy_from_slice(&frame[frame.len() - 4..]);
        let score_count = u32::from_le_bytes(count_bytes) as usize;
        if score_count > MAX_REPLY_READOUT_SCORES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid readout count",
            ));
        }
        let score_bytes = score_count.checked_mul(4).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "readout score length overflow")
        })?;
        read_exact_append(stream, frame, score_bytes).await?;
    }

    let mut cursor = io::Cursor::new(frame.as_slice());
    let reply = recv_reply(&mut cursor)?;
    debug_assert_eq!(cursor.position() as usize, frame.len());
    Ok(reply)
}

async fn await_frame_start(
    stream: &mut TokioTcpStream,
    cancel: &mut CancelSet,
) -> io::Result<FrameStart> {
    let mut header = [0_u8; REPLY_FIXED_HEADER_BYTES];
    tokio::select! {
        biased;
        () = cancel.cancelled() => Ok(FrameStart::Cancelled),
        result = stream.read(&mut header) => match result {
            Ok(0) => Ok(FrameStart::ClosedBeforeFrame),
            Ok(read) => {
                let read = NonZeroUsize::new(read).expect("non-zero first read");
                Ok(FrameStart::Started(InFlightReplyHeader { header, read }))
            }
            Err(_) if cancel.is_cancelled() => Ok(FrameStart::Cancelled),
            Err(error) if is_peer_disconnect(&error) => Ok(FrameStart::ClosedBeforeFrame),
            Err(error) => Err(error),
        },
    }
}

async fn serve_speculative_return_stream(
    stream: TokioTcpStream,
    reply_tx: &ReplySender,
    cancel: &mut CancelSet,
) -> Result<()> {
    if let Some((active, first_frame)) = SpeculativeReturnStream::new(stream)
        .await_first_frame(reply_tx, cancel)
        .await?
    {
        active
            .run_from_first_frame(first_frame, reply_tx, cancel)
            .await?;
    }
    Ok(())
}

/// Upstream-opened return stream prior to the first byte of its first reply.
/// A peer close before byte 0 means the downstream stage declined the
/// speculative sink (for example, an intermediate stage or a full sink table),
/// so exiting silently leaves the channel unpoisoned for the reverse fallback.
struct SpeculativeReturnStream {
    stream: TokioTcpStream,
}

impl SpeculativeReturnStream {
    #[must_use]
    fn new(stream: TokioTcpStream) -> Self {
        Self { stream }
    }

    async fn await_first_frame(
        mut self,
        reply_tx: &ReplySender,
        cancel: &mut CancelSet,
    ) -> Result<Option<(ActiveReturnStream, InFlightReplyHeader)>> {
        match await_frame_start(&mut self.stream, cancel).await {
            Ok(FrameStart::Started(in_flight)) => {
                Ok(Some((ActiveReturnStream::new(self.stream), in_flight)))
            }
            Ok(FrameStart::ClosedBeforeFrame | FrameStart::Cancelled) => Ok(None),
            Err(error) => {
                let message = error.to_string();
                reply_tx.deliver_error(ReturnStreamError::FrameRead(error));
                bail!("read speculative prediction return: {message}")
            }
        }
    }
}

/// Reverse-connected return stream, or a speculative stream once the first
/// reply byte has arrived. Once active, any EOF or disconnect fails the waiter.
struct ActiveReturnStream {
    stream: TokioTcpStream,
    frame_buf: Vec<u8>,
}

impl ActiveReturnStream {
    #[must_use]
    fn new(stream: TokioTcpStream) -> Self {
        Self {
            stream,
            frame_buf: Vec::with_capacity(
                REPLY_FIXED_HEADER_BYTES + 12 + STAGE_REPLY_STATS_WIRE_BYTES,
            ),
        }
    }

    async fn finish_frame(
        &mut self,
        in_flight: InFlightReplyHeader,
        cancel: &mut CancelSet,
    ) -> io::Result<FinishedFrame> {
        tokio::select! {
            biased;
            () = cancel.cancelled() => Ok(FinishedFrame::Cancelled),
            result = read_reply_frame_after_first_read(
                &mut self.stream,
                in_flight,
                &mut self.frame_buf,
            ) => match result {
                Ok(reply) => Ok(FinishedFrame::Reply(Box::new(reply))),
                Err(_) if cancel.is_cancelled() => Ok(FinishedFrame::Cancelled),
                Err(error) => Err(error),
            },
        }
    }

    async fn deliver_frame(
        &mut self,
        in_flight: InFlightReplyHeader,
        reply_tx: &ReplySender,
        cancel: &mut CancelSet,
    ) -> Result<StreamControl> {
        match self.finish_frame(in_flight, cancel).await {
            Ok(FinishedFrame::Reply(reply)) => Ok(reply_tx.deliver_reply(reply)),
            Ok(FinishedFrame::Cancelled) => Ok(StreamControl::Stop),
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                reply_tx.deliver_error(ReturnStreamError::ClosedBeforeNextReply);
                Ok(StreamControl::Stop)
            }
            Err(error) => {
                let message = error.to_string();
                reply_tx.deliver_error(ReturnStreamError::FrameRead(error));
                bail!("read direct prediction return: {message}")
            }
        }
    }

    async fn run_from_first_frame(
        mut self,
        first_frame: InFlightReplyHeader,
        reply_tx: &ReplySender,
        cancel: &mut CancelSet,
    ) -> Result<()> {
        match self.deliver_frame(first_frame, reply_tx, cancel).await? {
            StreamControl::Continue => self.run(reply_tx, cancel).await,
            StreamControl::Stop => Ok(()),
        }
    }

    async fn run(mut self, reply_tx: &ReplySender, cancel: &mut CancelSet) -> Result<()> {
        loop {
            match await_frame_start(&mut self.stream, cancel).await {
                Ok(FrameStart::Started(in_flight)) => {
                    if matches!(
                        self.deliver_frame(in_flight, reply_tx, cancel).await?,
                        StreamControl::Stop
                    ) {
                        return Ok(());
                    }
                }
                Ok(FrameStart::Cancelled) => return Ok(()),
                Ok(FrameStart::ClosedBeforeFrame) => {
                    reply_tx.deliver_error(ReturnStreamError::ClosedBeforeNextReply);
                    return Ok(());
                }
                Err(error) => {
                    let message = error.to_string();
                    reply_tx.deliver_error(ReturnStreamError::FrameRead(error));
                    bail!("read direct prediction return: {message}");
                }
            }
        }
    }
}

pub(crate) struct PredictionReturnReceiver {
    reply_tx: ReplySender,
    receiver: mpsc::Receiver<ReturnEvent>,
    cancel: Arc<StickyCancel>,
    attached_reader: Option<ReturnReaderGuard>,
    hub_reactor_tx: tokio_mpsc::UnboundedSender<HubEvent>,
    hub_shutdown: ShutdownWatch,
    slot_index: usize,
    generation: SlotGeneration,
}

impl PredictionReturnReceiver {
    #[must_use = "attachment outcome selects upstream-opened vs reverse-fallback return path"]
    pub(crate) fn attach_opened_stream(
        &mut self,
        stream: TcpStream,
    ) -> SpeculativeStreamAttachment {
        if self.hub_shutdown.is_requested() || self.cancel.is_cancelled() {
            return SpeculativeStreamAttachment::Inactive;
        }
        let guard_sticky = StickyCancel::new();
        let guard_cancel = guard_sticky.subscribe();
        let (done_tx, done_rx) = mpsc::channel();
        let request = AttachedStreamRequest {
            stream,
            reply_tx: self.reply_tx.clone(),
            waiter_cancel: self.cancel.subscribe(),
            guard_cancel,
            done: ReaderCompletion(done_tx),
        };
        if self
            .hub_reactor_tx
            .send(HubEvent::AttachSpeculative(request))
            .is_err()
        {
            return SpeculativeStreamAttachment::Inactive;
        }
        self.attached_reader = Some(ReturnReaderGuard {
            cancel: guard_sticky,
            done_rx,
        });
        SpeculativeStreamAttachment::Attached
    }

    fn recv_timeout(&self, timeout: Duration) -> Result<Option<StageReply>> {
        if self.hub_shutdown.is_requested() {
            return match self.receiver.try_recv() {
                Ok(ReturnEvent::Reply(reply)) => Ok(Some(*reply)),
                Ok(ReturnEvent::Error(error)) => Err(anyhow::Error::new(error)),
                Ok(ReturnEvent::Disconnected)
                | Err(mpsc::TryRecvError::Empty | mpsc::TryRecvError::Disconnected) => {
                    Err(anyhow!("prediction return channel disconnected"))
                }
            };
        }
        match self.receiver.recv_timeout(timeout) {
            Ok(ReturnEvent::Reply(reply)) => Ok(Some(*reply)),
            Ok(ReturnEvent::Error(error)) => Err(anyhow::Error::new(error)),
            Ok(ReturnEvent::Disconnected) | Err(RecvTimeoutError::Disconnected) => {
                Err(anyhow!("prediction return channel disconnected"))
            }
            Err(RecvTimeoutError::Timeout) => {
                if self.hub_shutdown.is_requested() {
                    Err(anyhow!("prediction return channel disconnected"))
                } else {
                    Ok(None)
                }
            }
        }
    }

    pub(crate) fn recv_expected_timeout(
        &self,
        expected: WireReplyKind,
        timeout: Duration,
    ) -> Result<Option<StageReply>> {
        let Some(reply) = self.recv_timeout(timeout)? else {
            return Ok(None);
        };
        validate_expected_reply(reply, std::slice::from_ref(&expected)).map(Some)
    }

    /// Event-driven bounded wait: blocks on the return channel and wakes the
    /// moment a reply is delivered. Returns `None` on timeout.
    pub(crate) fn recv_one_of_timeout(
        &self,
        expected: &[WireReplyKind],
        timeout: Duration,
    ) -> Result<Option<StageReply>> {
        let Some(reply) = self.recv_timeout(timeout)? else {
            return Ok(None);
        };
        validate_expected_reply(reply, expected).map(Some)
    }
}

fn validate_expected_reply(reply: StageReply, expected: &[WireReplyKind]) -> Result<StageReply> {
    if !expected.contains(&reply.kind) {
        bail!(
            "expected one of {expected:?} from direct prediction return, got {:?}",
            reply.kind
        );
    }
    Ok(reply)
}

impl Drop for PredictionReturnReceiver {
    fn drop(&mut self) {
        self.cancel.cancel();
        let _ = self.hub_reactor_tx.send(HubEvent::Unregister {
            slot_index: self.slot_index,
            generation: self.generation,
        });
        drop(self.attached_reader.take());
    }
}

impl PredictionReturnSinks {
    #[must_use]
    pub(crate) fn channel() -> (Self, SinkRendezvousDrive) {
        Self::channel_with_capacity(MAX_PENDING_PREDICTION_RETURN_SINKS, SINK_RENDEZVOUS_SLOTS)
    }

    #[must_use]
    fn channel_with_capacity(
        max_opened: usize,
        slot_count: NonZeroUsize,
    ) -> (Self, SinkRendezvousDrive) {
        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel();
        let pending_opened = Arc::new(AtomicUsize::new(0));
        let sinks = Self {
            cmd_tx,
            next_waiter_id: Arc::new(AtomicU64::new(1)),
            pending_opened: Arc::clone(&pending_opened),
        };
        let drive = SinkRendezvousDrive::new(cmd_rx, max_opened, slot_count);
        (sinks, drive)
    }

    #[must_use]
    fn next_waiter_id(&self) -> SinkWaiterId {
        loop {
            let raw = self.next_waiter_id.fetch_add(1, Ordering::Relaxed);
            if let Some(id) = NonZeroU64::new(raw) {
                return SinkWaiterId(id);
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(in crate::binary_transport) fn channel_for_test() -> (Self, SinkRendezvousTestGuard) {
        let (sinks, mut drive) = Self::channel();
        let shutdown = StickyCancel::new();
        let mut shutdown_watch = shutdown.subscribe();
        let thread = thread::Builder::new()
            .name("sink-rendezvous-test".to_string())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("build sink test runtime");
                runtime.block_on(async move {
                    loop {
                        tokio::select! {
                            biased;
                            () = shutdown_watch.wait() => break,
                            () = drive.step_active() => {}
                        }
                    }
                    DrainDrive::stop(drive).await;
                });
            })
            .expect("spawn sink test driver");
        (
            sinks,
            SinkRendezvousTestGuard {
                shutdown,
                thread: Some(thread),
            },
        )
    }

    pub(crate) fn insert_opened_sink(
        &self,
        open: StageWireMessage,
        stream: TcpStream,
    ) -> Result<()> {
        if open.kind != WireMessageKind::PredictionReturnOpen {
            bail!("expected prediction return open message");
        }
        let key = PredictionReturnKey::from_message(&open);
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        let permit = PendingOpenPermit::acquire(&self.pending_opened);
        if self
            .cmd_tx
            .send(SinkCommand::Open {
                key,
                stream,
                permit,
                ack_tx,
            })
            .is_err()
        {
            bail!("prediction return sinks shut down");
        }
        ack_rx
            .recv()
            .map_err(|_| anyhow!("prediction return sinks shut down"))?
    }

    pub(crate) fn take_wait(
        &self,
        key: PredictionReturnKey,
        timeout: Duration,
    ) -> Result<Option<TcpStream>> {
        if timeout.is_zero() {
            if self.pending_opened.load(Ordering::Acquire) == 0 {
                return Ok(None);
            }
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if self
                .cmd_tx
                .send(SinkCommand::TryTake { key, reply_tx })
                .is_err()
            {
                return Ok(None);
            }
            return Ok(reply_rx.recv().ok().flatten());
        }
        let waiter_id = self.next_waiter_id();
        let (tx, rx) = mpsc::sync_channel(1);
        if self
            .cmd_tx
            .send(SinkCommand::Take {
                key,
                waiter_id,
                reply_tx: SinkStreamSender(tx),
            })
            .is_err()
        {
            return Ok(None);
        }
        match rx.recv_timeout(timeout) {
            Ok(stream) => Ok(Some(stream)),
            Err(RecvTimeoutError::Disconnected) => Ok(None),
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.cmd_tx.send(SinkCommand::CancelWait { key, waiter_id });
                Ok(rx.try_recv().ok())
            }
        }
    }

    pub(crate) fn remove_session(&self, session_id: WireSessionId) {
        let _ = self.cmd_tx.send(SinkCommand::ReleaseSession { session_id });
    }
}

/// Read timeout for the return-sink ready handshake. `recv_ready` is a blocking
/// `read_exact`; without this a stalled downstream connection hangs the open
/// forever, which mid-generation blocks the request from ever falling back to
/// the upstream reply. Cleared afterwards so the sink's normal reads stay
/// blocking.
///
/// Budget sizing (20s): over a WAN mesh the return sink connects to a LOCAL
/// bridge alias, but the remote `ready` byte only arrives after the bridge
/// COLD-establishes a fresh stage QUIC connection (up to ~10s) and the remote
/// inbound handler then dials its local binary server. A 5s budget timed out
/// during that cold setup (observed EAGAIN on a healthy ~26ms WAN split), even
/// though the pooled forward lanes — which get a 20s initial connect budget and
/// are then reused — succeeded on the same bridge. Matching the forward-lane
/// budget lets the cold return path complete instead of failing to the slower
/// upstream-reply fallback.
///
/// This is a *single bounded deadline*, not a retry budget: the sink is opened
/// on the generation hot path, and `connect_downstream_socket` already bounds
/// the connect itself, so wrapping this in an outer retry only compounds the
/// worst-case stall.
const RETURN_SINK_READY_READ_TIMEOUT: Duration = Duration::from_secs(20);

/// Connect to `return_addr`, complete the ready handshake, and send the
/// prediction-return open message. Single bounded attempt — on failure the
/// caller falls back to the upstream reply path.
fn open_return_sink_once(
    return_addr: SocketAddr,
    source_ip: Option<IpAddr>,
    key: PredictionReturnKey,
    not_ready_context: &'static str,
) -> Result<TcpStream> {
    let mut stream = connect_downstream_socket(return_addr, source_ip, Duration::from_secs(2))
        .map_err(|error| anyhow!(error))?;
    stream.set_nodelay(true).ok();
    send_client_ready_hello_if_enabled(&mut stream)
        .context("send prediction return client ready hello")?;
    stream
        .set_read_timeout(Some(RETURN_SINK_READY_READ_TIMEOUT))
        .context("set prediction return ready read timeout")?;
    let ready = recv_ready(&mut stream).context(not_ready_context);
    stream
        .set_read_timeout(None)
        .context("clear prediction return ready read timeout")?;
    ready?;
    write_stage_message(&mut stream, &prediction_return_open_message(key))
        .context("open prediction return stream")?;
    Ok(stream)
}

pub(crate) fn open_prediction_return_stream(
    config: &StageConfig,
    topology: Option<&StageTopology>,
    key: PredictionReturnKey,
    _timeout_secs: u64,
) -> Result<TcpStream> {
    let endpoint = driver_stage_endpoint(config, topology)?;
    let source_ip = downstream_source_ip(config)?;
    let return_addr = resolve_downstream_endpoint(endpoint, source_ip)?;
    open_return_sink_once(
        return_addr,
        source_ip,
        key,
        "prediction return sink did not become ready",
    )
    .with_context(|| format!("connect direct prediction return sink at {endpoint}"))
}

pub(crate) fn open_downstream_prediction_return_stream(
    config: &StageConfig,
    key: PredictionReturnKey,
) -> Result<TcpStream> {
    let downstream = config
        .downstream
        .as_ref()
        .ok_or_else(|| anyhow!("direct prediction return requires downstream stage"))?;
    let endpoint = strip_tcp_prefix(&downstream.endpoint);
    let source_ip = downstream_source_ip(config)?;
    let return_addr = resolve_downstream_endpoint(endpoint, source_ip)?;
    open_return_sink_once(
        return_addr,
        source_ip,
        key,
        "downstream prediction return sink did not become ready",
    )
    .with_context(|| format!("connect downstream prediction return sink at {endpoint}"))
}

pub(crate) fn send_direct_prediction_return(
    stream: &mut TcpStream,
    reply: StageReply,
) -> Result<()> {
    send_reply_message(stream, &reply).context("send direct prediction return")
}

fn driver_stage_endpoint<'a>(
    config: &'a StageConfig,
    topology: Option<&'a StageTopology>,
) -> Result<&'a str> {
    if let Some(topology) = topology {
        return driver_stage_endpoint_from_topology(topology);
    }
    if let Some(upstream) = config
        .upstream
        .as_ref()
        .filter(|upstream| upstream.stage_index == 0)
    {
        return Ok(strip_tcp_prefix(&upstream.endpoint));
    }
    Err(anyhow!("direct prediction return requires topology"))
}

fn driver_stage_endpoint_from_topology(topology: &StageTopology) -> Result<&str> {
    topology
        .stages
        .iter()
        .find(|stage| stage.stage_index == 0)
        .map(|stage| strip_tcp_prefix(&stage.endpoint))
        .ok_or_else(|| anyhow!("topology does not contain driver-facing stage 0"))
}

#[must_use]
fn strip_tcp_prefix(endpoint: &str) -> &str {
    endpoint.strip_prefix("tcp://").unwrap_or(endpoint)
}

#[must_use]
fn prediction_return_open_message(key: PredictionReturnKey) -> StageWireMessage {
    StageWireMessage {
        kind: WireMessageKind::PredictionReturnOpen,
        pos_start: 0,
        token_count: 0,
        state: StageStateHeader::new(WireMessageKind::PredictionReturnOpen),
        request_id: key.request_id().get(),
        session_id: key.session_id().get(),
        sampling: None,
        chat_sampling_metadata: None,
        tokens: Vec::new(),
        positions: Vec::new(),
        activation: Vec::new(),
        readout_tokens: Vec::new(),
        raw_bytes: Vec::new(),
        trace_context: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::binary::{
        recv_ready, recv_reply, send_reply_ack_with_stats, send_reply_predicted_with_stats,
        state_flags,
    };
    use std::io::{Read, Write};
    use std::net::Shutdown;
    use std::time::Instant;

    fn test_hub() -> (PredictionReturnListener, Arc<PredictionReturnHub>) {
        let listener = PredictionReturnListener::start_unlistening().unwrap();
        let hub = listener.hub();
        (listener, hub)
    }

    fn test_key(request_id: u64, session_id: u64) -> PredictionReturnKey {
        PredictionReturnKey::new(RequestId::new(request_id), WireSessionId::new(session_id))
    }

    #[test]
    fn handle_return_connection_delivers_reply_to_registered_waiter() {
        let key = test_key(17, 23);
        let (_hub_guard, hub) = test_hub();
        let receiver = hub.register(key).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(key);
        let handle = {
            let hub = Arc::clone(&hub);
            thread::spawn(move || hub.handle_return_connection(open, server))
        };

        send_reply_predicted_with_stats(&mut client, 42, Default::default()).unwrap();

        let reply = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .unwrap()
            .expect("prediction return reply");
        assert_eq!(reply.predicted, 42);
        drop(client);
        handle.join().unwrap().unwrap();
    }

    #[test]
    fn register_for_lane_places_within_hint_bound_and_releases_on_drop() {
        let (_hub_guard, hub) = test_hub();
        let key_a = test_key(10, 20);
        let key_b = test_key(11, 21);

        let receiver_a = hub.register_for_lane(key_a, LaneSlot::for_test(3)).unwrap();
        assert_eq!(receiver_a.slot_index, 3);
        drop(receiver_a);

        let receiver_b = hub.register_for_lane(key_b, LaneSlot::for_test(3)).unwrap();
        assert_eq!(receiver_b.slot_index, 3);

        let (mut client, reader) = open_return_stream(&hub, key_b);
        send_reply_predicted_with_stats(&mut client, 99, Default::default()).unwrap();
        let reply = receiver_b
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .unwrap()
            .unwrap();
        assert_eq!(reply.predicted, 99);
        drop(client);
        reader.join().unwrap().unwrap();
    }

    #[test]
    fn register_for_lane_preserves_occupied_hint_slot_and_disconnects_replaced_same_key() {
        let (_hub_guard, hub) = test_hub();
        let key_1 = test_key(31, 41);
        let key_2 = test_key(32, 42);

        let receiver_1 = hub.register_for_lane(key_1, LaneSlot::for_test(2)).unwrap();
        assert_eq!(receiver_1.slot_index, 2);

        let receiver_2 = hub.register_for_lane(key_2, LaneSlot::for_test(2)).unwrap();
        assert_ne!(receiver_2.slot_index, 2);

        let (mut client_1, reader_1) = open_return_stream(&hub, key_1);
        let (mut client_2, reader_2) = open_return_stream(&hub, key_2);
        send_reply_predicted_with_stats(&mut client_1, 71, Default::default()).unwrap();
        send_reply_predicted_with_stats(&mut client_2, 72, Default::default()).unwrap();

        let reply_1 = receiver_1
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .unwrap()
            .unwrap();
        let reply_2 = receiver_2
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .unwrap()
            .unwrap();
        assert_eq!(reply_1.predicted, 71);
        assert_eq!(reply_2.predicted, 72);

        let replacement_1 = hub.register_for_lane(key_1, LaneSlot::for_test(2)).unwrap();
        assert_eq!(replacement_1.slot_index, 2);
        let started = Instant::now();
        let replaced_err = receiver_1
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(5))
            .expect_err("replaced same-key receiver must wake disconnected immediately");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            replaced_err.to_string().contains("disconnected"),
            "unexpected error: {replaced_err:#}"
        );

        drop(client_1);
        drop(client_2);
        drop(replacement_1);
        drop(receiver_2);
        let _ = reader_1.join().unwrap();
        reader_2.join().unwrap().unwrap();
    }

    #[test]
    fn prediction_return_open_rejects_metadata_before_reading_its_body() {
        let (_hub_guard, hub) = test_hub();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        let handle = thread::spawn(move || {
            let _ = result_tx.send(handle_prediction_return_connection(hub, server));
        });

        recv_ready(&mut client).unwrap();

        let mut header = Vec::new();
        write_stage_message(&mut header, &prediction_return_open_message(test_key(1, 2))).unwrap();
        assert_eq!(header.len(), STAGE_WIRE_FIXED_HEADER_BYTES);
        let state_flags_offset = 5 * 4 + 3 * 4;
        header[state_flags_offset..state_flags_offset + 4]
            .copy_from_slice(&state_flags::CHAT_SAMPLING_METADATA.to_le_bytes());
        client.write_all(&header).unwrap();
        client.flush().unwrap();

        let result = result_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("return open must be rejected before its metadata body is read");
        assert!(result.is_err());
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn idle_prediction_return_connection_fails_after_the_open_deadline() {
        let (_hub_guard, hub) = test_hub();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        let handle = thread::spawn(move || {
            let _ = result_tx.send(handle_prediction_return_connection_within(
                hub,
                server,
                Duration::from_millis(200),
            ));
        });
        recv_ready(&mut client).unwrap();

        let result = result_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("an idle return connection must time out");
        assert!(result.is_err());
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn trickled_prediction_return_open_fails_at_the_absolute_deadline() {
        let (_hub_guard, hub) = test_hub();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        let handle = thread::spawn(move || {
            let _ = result_tx.send(handle_prediction_return_connection_within(
                hub,
                server,
                Duration::from_millis(300),
            ));
        });
        recv_ready(&mut client).unwrap();
        let mut header = Vec::new();
        write_stage_message(&mut header, &prediction_return_open_message(test_key(1, 2))).unwrap();
        let writer = thread::spawn(move || {
            for byte in header {
                if client.write_all(&[byte]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
            client
        });

        let result = result_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("a trickled return open must fail at its deadline");
        assert!(result.is_err());
        drop(writer.join().unwrap());
        handle.join().unwrap();
    }

    #[test]
    fn stalled_return_stream_is_released_when_its_waiter_ends() {
        let (_hub_guard, hub) = test_hub();
        let key = test_key(31, 37);
        let receiver = hub.register(key).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(key);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let handle = {
            let hub = Arc::clone(&hub);
            thread::spawn(move || {
                let _ = done_tx.send(hub.handle_return_connection(open, server));
            })
        };
        thread::sleep(Duration::from_millis(100));

        drop(receiver);
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("ending the waiter must release its stalled return stream")
            .expect("the reader exits cleanly once its stream is closed");
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn prediction_return_listener_refuses_connections_past_its_limit() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let listener =
            PredictionReturnListener::start_with_connection_limit(addr, NonZeroUsize::MIN).unwrap();

        let mut held = TcpStream::connect(addr).unwrap();
        recv_ready(&mut held).unwrap();

        let mut refused = TcpStream::connect(addr).unwrap();
        refused
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut byte = [0_u8; 1];
        match refused.read(&mut byte) {
            Ok(0) => {}
            other => panic!(
                "a connection past the limit must be closed without a ready reply, got {other:?}"
            ),
        }
        drop(held);
        drop(listener);
    }

    #[test]
    fn blocking_prediction_return_receive_times_out_without_polling() {
        let (_hub_guard, hub) = test_hub();
        let receiver = hub.register(test_key(53, 59)).unwrap();
        let started = Instant::now();

        assert!(
            receiver
                .recv_expected_timeout(WireReplyKind::PredictedTokens, Duration::from_millis(10))
                .unwrap()
                .is_none()
        );
        assert!(started.elapsed() >= Duration::from_millis(8));
    }

    #[test]
    fn closed_prediction_return_wakes_waiter_with_error() {
        let key = test_key(61, 67);
        let (_hub_guard, hub) = test_hub();
        let receiver = hub.register(key).unwrap();
        let listener = TcpListener::bind("localhost:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(key);
        let handle = {
            let hub = Arc::clone(&hub);
            thread::spawn(move || hub.handle_return_connection(open, server))
        };

        drop(client);

        let error = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .expect_err("closed prediction return must wake the waiter");
        assert!(error.to_string().contains("closed before the next reply"));
        handle.join().unwrap().unwrap();
    }

    fn open_return_stream(
        hub: &Arc<PredictionReturnHub>,
        key: PredictionReturnKey,
    ) -> (TcpStream, JoinHandle<Result<()>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(key);
        let hub = Arc::clone(hub);
        let reader = thread::spawn(move || hub.handle_return_connection(open, server));
        (client, reader)
    }

    // A missed prefix restore drops its scoped attempt and registers a fresh
    // attempt under the same ids and lane slot.
    #[test]
    fn scoped_restore_attempt_drop_isolates_closed_return_stream_from_retry() {
        let key = test_key(71, 73);
        let (_hub_guard, hub) = test_hub();

        {
            let restore_attempt = hub.register_for_lane(key, LaneSlot::for_test(2)).unwrap();
            let (mut attempt, attempt_reader) = open_return_stream(&hub, key);
            send_reply_ack_with_stats(&mut attempt, Default::default()).unwrap();
            let miss = restore_attempt
                .recv_one_of_timeout(
                    &[WireReplyKind::PredictedToken, WireReplyKind::Ack],
                    Duration::from_secs(5),
                )
                .unwrap()
                .expect("the miss reply");
            assert_eq!(miss.kind, WireReplyKind::Ack);
            drop(attempt);
            attempt_reader.join().unwrap().unwrap();
        }

        let retry_receiver = hub.register_for_lane(key, LaneSlot::for_test(2)).unwrap();
        let (mut retry, retry_reader) = open_return_stream(&hub, key);
        send_reply_predicted_with_stats(&mut retry, 42, Default::default()).unwrap();
        let reply = retry_receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(5))
            .expect("the retry's reply, not the end of the restore's stream")
            .expect("a reply within the timeout");
        assert_eq!(reply.predicted, 42);
        drop(retry);
        retry_reader.join().unwrap().unwrap();
    }

    #[test]
    fn direct_prediction_return_preserves_typed_native_mtp_draft() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();

        let reply = StageReply {
            kind: WireReplyKind::PredictedToken,
            predicted: 42,
            predicted_tokens: vec![42],
            log_probabilities: Vec::new(),
            native_mtp_draft: Some(skippy_protocol::binary::StageNativeMtpDraft {
                token_ids: vec![43],
                proposal_compute_us: 123,
                follows_correction: false,
            }),
            window: skippy_protocol::binary::StageReplyWindow {
                window_id: 7,
                draft_follows: false,
            },
            stats: Default::default(),
        };
        send_direct_prediction_return(&mut server, reply).unwrap();

        let received = recv_reply(&mut client).unwrap();
        assert_eq!(received.kind, WireReplyKind::PredictedToken);
        assert_eq!(received.predicted, 42);
        assert_eq!(received.predicted_tokens, vec![42]);
        assert_eq!(
            received.native_mtp_draft,
            Some(skippy_protocol::binary::StageNativeMtpDraft {
                token_ids: vec![43],
                proposal_compute_us: 123,
                follows_correction: false,
            })
        );
        assert_eq!(received.window.window_id, 7);
    }

    #[test]
    fn prediction_return_sinks_rendezvous_both_orders_without_polling_delay() {
        let (sinks, _drive_guard) = PredictionReturnSinks::channel_for_test();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // Order 1: Open arrives before Take.
        let key_open_first = test_key(31, 37);
        let client_1 = TcpStream::connect(addr).unwrap();
        let (server_1, _) = listener.accept().unwrap();
        sinks
            .insert_opened_sink(prediction_return_open_message(key_open_first), server_1)
            .unwrap();
        let started = Instant::now();
        let stream_1 = sinks
            .take_wait(key_open_first, Duration::from_secs(1))
            .unwrap()
            .expect("opened prediction return sink");
        assert!(started.elapsed() < Duration::from_millis(50));
        assert_eq!(
            stream_1.peer_addr().unwrap(),
            client_1.local_addr().unwrap()
        );

        // Order 2: Take parks before Open arrives; Open wakes Take immediately.
        let key_take_first = test_key(41, 47);
        let client_2 = TcpStream::connect(addr).unwrap();
        let (server_2, _) = listener.accept().unwrap();
        let waiter_sinks = sinks.clone();
        let waiter = thread::spawn(move || {
            let started = Instant::now();
            let stream = waiter_sinks
                .take_wait(key_take_first, Duration::from_secs(2))
                .unwrap()
                .expect("waiting take must receive arriving open");
            (stream, started.elapsed())
        });
        thread::sleep(Duration::from_millis(15));
        let open_started = Instant::now();
        sinks
            .insert_opened_sink(prediction_return_open_message(key_take_first), server_2)
            .unwrap();
        let (stream_2, total_wait) = waiter.join().unwrap();
        assert!(
            open_started.elapsed() < Duration::from_millis(50),
            "Take -> Open wakeup took {:?} after Open",
            open_started.elapsed()
        );
        assert!(total_wait < Duration::from_millis(200));
        assert_eq!(
            stream_2.peer_addr().unwrap(),
            client_2.local_addr().unwrap()
        );
    }

    #[tokio::test]
    async fn sink_rendezvous_drive_stop_wakes_parked_waiters_immediately() {
        let (sinks, mut drive) = PredictionReturnSinks::channel();
        let key = test_key(501, 502);
        let waiter = thread::spawn(move || {
            let started = Instant::now();
            let outcome = sinks.take_wait(key, Duration::from_millis(250)).unwrap();
            (outcome, started.elapsed())
        });

        drive.step_active().await;
        let draining = drive.into_draining();
        DrainDrive::stop(draining).await;

        let (outcome, elapsed) = waiter.join().unwrap();
        assert!(outcome.is_none());
        assert!(
            elapsed < Duration::from_millis(100),
            "DrainDrive::stop must wake parked take_wait without stalling 250ms, took {elapsed:?}"
        );
    }

    #[test]
    fn prediction_return_sinks_enforce_limit_for_live_peers_and_reap_closed_peers() {
        let (sinks, _drive_guard) = PredictionReturnSinks::channel_for_test();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut live_clients = Vec::with_capacity(MAX_PENDING_PREDICTION_RETURN_SINKS);

        for request_id in 0..MAX_PENDING_PREDICTION_RETURN_SINKS as u64 {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            sinks
                .insert_opened_sink(
                    prediction_return_open_message(test_key(request_id, request_id + 1)),
                    server,
                )
                .unwrap();
            live_clients.push(client);
        }

        let extra_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let error = sinks
            .insert_opened_sink(
                prediction_return_open_message(test_key(u64::MAX, u64::MAX)),
                server,
            )
            .expect_err("64 live pending sinks must still hit the cap");
        assert!(error.to_string().contains("too many pending"));
        drop(extra_client);

        let half = MAX_PENDING_PREDICTION_RETURN_SINKS / 2;
        for client in live_clients.drain(..half) {
            let _ = client.shutdown(Shutdown::Both);
            drop(client);
        }
        let mixed_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        sinks
            .insert_opened_sink(prediction_return_open_message(test_key(1000, 1000)), server)
            .expect("reaping closed peers must admit a new sink");
        assert!(
            sinks
                .take_wait(
                    test_key(half as u64, half as u64 + 1),
                    Duration::from_millis(1),
                )
                .unwrap()
                .is_some(),
            "live pending sinks must survive sweeping closed peers"
        );
        drop(mixed_client);

        for client in live_clients.drain(..) {
            let _ = client.shutdown(Shutdown::Both);
            drop(client);
        }
        let (sinks, _drive_guard_2) = PredictionReturnSinks::channel_for_test();
        for request_id in 0..MAX_PENDING_PREDICTION_RETURN_SINKS as u64 {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            sinks
                .insert_opened_sink(
                    prediction_return_open_message(test_key(request_id, request_id + 1)),
                    server,
                )
                .unwrap();
            let _ = client.shutdown(Shutdown::Both);
            drop(client);
        }
        let sixty_fifth = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        sinks
            .insert_opened_sink(prediction_return_open_message(test_key(9999, 9999)), server)
            .expect("64 peer-closed sinks must be reaped when the 65th opens");
        assert!(
            sinks
                .take_wait(test_key(9999, 9999), Duration::from_millis(1))
                .unwrap()
                .is_some()
        );
        drop(sixty_fifth);
    }

    #[test]
    fn prediction_return_sinks_remove_session_drops_only_matching_session() {
        let (sinks, _drive_guard) = PredictionReturnSinks::channel_for_test();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client_a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server_a, _) = listener.accept().unwrap();
        let client_b = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server_b, _) = listener.accept().unwrap();

        let key_a = test_key(41, 43);
        let key_b = test_key(42, 44);
        sinks
            .insert_opened_sink(prediction_return_open_message(key_a), server_a)
            .unwrap();
        sinks
            .insert_opened_sink(prediction_return_open_message(key_b), server_b)
            .unwrap();
        sinks.remove_session(WireSessionId::new(43));

        assert!(
            sinks
                .take_wait(key_a, Duration::from_millis(1))
                .unwrap()
                .is_none()
        );
        assert!(
            sinks
                .take_wait(key_b, Duration::from_millis(1))
                .unwrap()
                .is_some()
        );
        drop((client_a, client_b));
    }

    #[test]
    fn speculative_stream_closed_before_first_reply_allows_reverse_fallback() {
        let (_hub_guard, hub) = test_hub();
        let key = test_key(51, 53);
        let mut receiver = hub.register(key).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let speculative_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (speculative_server, _) = listener.accept().unwrap();
        assert_eq!(
            receiver.attach_opened_stream(speculative_client),
            SpeculativeStreamAttachment::Attached
        );

        let _ = speculative_server.shutdown(Shutdown::Both);
        drop(speculative_server);

        assert!(
            receiver
                .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_millis(50))
                .expect("closing an unused speculative stream must not poison the receiver")
                .is_none()
        );

        let mut reverse_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (reverse_server, _) = listener.accept().unwrap();
        let reverse_hub = Arc::clone(&hub);
        let reverse_reader = thread::spawn(move || {
            reverse_hub
                .handle_return_connection(prediction_return_open_message(key), reverse_server)
                .unwrap();
        });

        let expected = StageReply {
            kind: WireReplyKind::PredictedToken,
            predicted: 77,
            predicted_tokens: vec![77],
            log_probabilities: Vec::new(),
            native_mtp_draft: None,
            window: Default::default(),
            stats: Default::default(),
        };
        send_direct_prediction_return(&mut reverse_client, expected.clone()).unwrap();

        let received = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .unwrap()
            .expect("reverse-connected fallback must deliver reply cleanly");
        assert_eq!(received.predicted, expected.predicted);

        drop(receiver);
        drop(reverse_client);
        reverse_reader.join().unwrap();
    }

    #[test]
    fn speculative_stream_closed_after_first_reply_reports_eof_error() {
        let (_hub_guard, hub) = test_hub();
        let key = test_key(61, 63);
        let mut receiver = hub.register(key).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let speculative_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut speculative_server, _) = listener.accept().unwrap();
        assert_eq!(
            receiver.attach_opened_stream(speculative_client),
            SpeculativeStreamAttachment::Attached
        );

        send_direct_prediction_return(
            &mut speculative_server,
            StageReply {
                kind: WireReplyKind::PredictedToken,
                predicted: 88,
                predicted_tokens: vec![88],
                log_probabilities: Vec::new(),
                native_mtp_draft: None,
                window: Default::default(),
                stats: Default::default(),
            },
        )
        .unwrap();

        let first = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .unwrap()
            .expect("first reply must arrive and activate the stream");
        assert_eq!(first.predicted, 88);

        let _ = speculative_server.shutdown(Shutdown::Both);
        drop(speculative_server);

        let error = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .expect_err("EOF after first reply must fail the waiter");
        assert!(error.to_string().contains("closed"));
    }

    #[test]
    fn hub_shutdown_wakes_waiters_and_rejects_new_operations() {
        let (_hub_guard, hub) = test_hub();
        let key = test_key(81, 83);
        let mut receiver = hub.register(key).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(key);
        let (done_tx, done_rx) = mpsc::channel();
        let reader = {
            let hub = Arc::clone(&hub);
            thread::spawn(move || {
                let _ = done_tx.send(hub.handle_return_connection(open, server));
            })
        };
        thread::sleep(Duration::from_millis(50));

        hub.shutdown();
        assert!(hub.is_shutdown());
        done_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("hub shutdown must wake blocked return reader")
            .expect("shutdown exits reader cleanly");
        reader.join().unwrap();

        let err = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .expect_err("hub shutdown must disconnect blocked waiters");
        assert!(err.to_string().contains("disconnected"));
        assert!(hub.register(test_key(84, 85)).is_err());

        let extra_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (extra_server, _) = listener.accept().unwrap();
        assert!(
            hub.handle_return_connection(
                prediction_return_open_message(test_key(84, 85)),
                extra_server,
            )
            .is_err()
        );
        assert_eq!(
            receiver.attach_opened_stream(extra_client),
            SpeculativeStreamAttachment::Inactive
        );
        drop(client);
    }

    #[test]
    fn dropping_listener_cancels_idle_connections_promptly() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let listener = PredictionReturnListener::start(addr).unwrap();
        let hub = listener.hub();
        let key = test_key(91, 93);
        let _receiver = hub.register(key).unwrap();

        let mut pre_open_peer = TcpStream::connect(addr).unwrap();
        recv_ready(&mut pre_open_peer).unwrap();

        let mut active_peer = TcpStream::connect(addr).unwrap();
        recv_ready(&mut active_peer).unwrap();
        write_stage_message(&mut active_peer, &prediction_return_open_message(key)).unwrap();
        active_peer.flush().unwrap();
        thread::sleep(Duration::from_millis(50));

        let started = Instant::now();
        drop(listener);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "dropping listener with idle peers must not block"
        );

        for peer in [&mut pre_open_peer, &mut active_peer] {
            peer.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
            let mut byte = [0_u8; 1];
            assert_eq!(peer.read(&mut byte).unwrap(), 0);
        }
    }

    #[test]
    fn dropping_receiver_reaps_attached_speculative_reader() {
        let (_hub_guard, hub) = test_hub();
        let mut receiver = hub.register(test_key(101, 103)).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        assert_eq!(
            receiver.attach_opened_stream(client),
            SpeculativeStreamAttachment::Attached
        );
        thread::sleep(Duration::from_millis(50));

        let started = Instant::now();
        drop(receiver);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "dropping receiver must reap attached reader promptly"
        );

        server
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let mut byte = [0_u8; 1];
        assert_eq!(
            server.read(&mut byte).unwrap(),
            0,
            "reaped reader must close its socket"
        );
    }

    #[test]
    fn upstream_return_target_resolves_by_topology_and_downstream() {
        let stage_peer = |stage_index: u32| skippy_protocol::PeerConfig {
            stage_id: format!("stage-{stage_index}"),
            stage_index,
            endpoint: format!("tcp://127.0.0.1:{}", 9000 + stage_index),
            persistent_lane_marker: false,
        };
        let topology_for = |count: u32| StageTopology {
            topology_id: format!("topo-{count}"),
            model_id: "test-model".to_string(),
            stages: (0..count)
                .map(|stage_index| skippy_protocol::StageTopologyEntry {
                    stage_id: format!("stage-{stage_index}"),
                    stage_index,
                    host: None,
                    endpoint: format!("tcp://127.0.0.1:{}", 9000 + stage_index),
                    layer_start: stage_index * 4,
                    layer_end: (stage_index + 1) * 4,
                    load_mode: skippy_protocol::LoadMode::RuntimeSlice,
                })
                .collect(),
        };

        let cases = [
            (
                "unsplit without topology",
                StageConfig {
                    downstream: None,
                    ..StageConfig::default()
                },
                None,
                UpstreamReturnTarget::ReverseOnly,
            ),
            (
                "unsplit with topology",
                StageConfig {
                    downstream: None,
                    ..StageConfig::default()
                },
                Some(topology_for(1)),
                UpstreamReturnTarget::ReverseOnly,
            ),
            (
                "2-stage with topology",
                StageConfig {
                    downstream: Some(stage_peer(1)),
                    ..StageConfig::default()
                },
                Some(topology_for(2)),
                UpstreamReturnTarget::DirectToFinal,
            ),
            (
                "3-stage with topology",
                StageConfig {
                    downstream: Some(stage_peer(1)),
                    ..StageConfig::default()
                },
                Some(topology_for(3)),
                UpstreamReturnTarget::ReverseOnly,
            ),
            (
                "2-stage without topology",
                StageConfig {
                    downstream: Some(stage_peer(1)),
                    ..StageConfig::default()
                },
                None,
                UpstreamReturnTarget::DirectToFinal,
            ),
        ];

        for (label, config, topology, expected) in cases {
            assert_eq!(
                UpstreamReturnTarget::resolve(&config, topology.as_ref()),
                expected,
                "{label}"
            );
        }
    }

    #[test]
    fn shutdown_with_zero_subscribers_stays_cancelled_and_never_hangs_concurrent_attach() {
        let (_idle_guard, idle_hub) = test_hub();
        idle_hub.shutdown();
        assert!(idle_hub.is_shutdown());
        let late_watch = idle_hub.subscribe_shutdown();
        assert!(
            late_watch.is_requested(),
            "shutdown with zero subscribers must remain observable for later subscribers"
        );
        let (late_tx, late_rx) = tokio_mpsc::unbounded_channel();
        let late_reactor = spawn_reactor_thread(
            None,
            NonZeroUsize::new(8).unwrap(),
            Arc::clone(&idle_hub.shutdown),
            late_watch,
            late_rx,
            late_tx.downgrade(),
        )
        .unwrap();
        let (late_done_tx, late_done_rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let _ = late_reactor.join();
            let _ = late_done_tx.send(());
        });
        late_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("reactor subscribed after zero-subscriber shutdown must exit immediately");

        for _ in 0..8 {
            let (_hub_guard, hub) = test_hub();
            let mut receiver = hub.register(test_key(111, 113)).unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (_server, _) = listener.accept().unwrap();

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let shutdown_hub = Arc::clone(&hub);
            let shutdown_barrier = Arc::clone(&barrier);
            let (done_tx, done_rx) = mpsc::sync_channel(1);
            let shutdown_thread = thread::spawn(move || {
                shutdown_barrier.wait();
                shutdown_hub.shutdown();
                let _ = done_tx.send(());
            });

            barrier.wait();
            let _ = receiver.attach_opened_stream(client);
            drop(receiver);

            done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("concurrent shutdown while attaching reactor must not hang");
            shutdown_thread.join().unwrap();
            assert!(hub.subscribe_shutdown().is_requested());
        }
    }

    #[test]
    fn speculative_stream_truncated_first_reply_fails_immediately() {
        let (_hub_guard, hub) = test_hub();
        let mut receiver = hub.register(test_key(121, 123)).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        assert_eq!(
            receiver.attach_opened_stream(client),
            SpeculativeStreamAttachment::Attached
        );

        server.write_all(&[1_u8, 0, 0, 0]).unwrap();
        server.flush().unwrap();
        let _ = server.shutdown(Shutdown::Both);
        drop(server);

        let started = Instant::now();
        let error = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(5))
            .expect_err("truncated first reply on a speculative stream must fail the waiter");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "truncated first reply must fail immediately, took {:?}",
            started.elapsed()
        );
        assert!(
            error.to_string().contains("closed before the next reply"),
            "unexpected error: {error:#}"
        );
    }

    #[test]
    fn malformed_reply_frame_reports_typed_frame_read_error() {
        let (_hub_guard, hub) = test_hub();
        let key = test_key(131, 137);
        let receiver = hub.register(key).unwrap();
        let (mut client, reader) = open_return_stream(&hub, key);

        let mut invalid_header = [0_u8; REPLY_FIXED_HEADER_BYTES];
        invalid_header[0..4].copy_from_slice(&i32::MAX.to_le_bytes());
        client.write_all(&invalid_header).unwrap();
        client.flush().unwrap();

        let error = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .expect_err("malformed reply header must fail the waiter");
        assert!(
            error.to_string().contains("read direct prediction return:"),
            "unexpected error: {error:#}"
        );
        drop(client);
        assert!(reader.join().unwrap().is_err());
    }

    #[test]
    fn zero_timeout_take_wait_skips_reactor_when_empty_and_tracks_pending_opened() {
        let (unpolled_sinks, unpolled_drive) = PredictionReturnSinks::channel();
        assert!(
            unpolled_sinks
                .take_wait(test_key(1, 2), Duration::ZERO)
                .unwrap()
                .is_none(),
            "zero-timeout lookup with zero pending opens must return without polling cmd_rx"
        );
        drop(unpolled_drive);

        let (sinks, _drive_guard) = PredictionReturnSinks::channel_for_test();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let pair = || {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            (client, server)
        };

        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 0);

        let key_1 = test_key(10, 100);
        let (c1_a, s1_a) = pair();
        let (c1_b, s1_b) = pair();
        sinks
            .insert_opened_sink(prediction_return_open_message(key_1), s1_a)
            .unwrap();
        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 1);
        sinks
            .insert_opened_sink(prediction_return_open_message(key_1), s1_b)
            .unwrap();
        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 1);
        drop(c1_a);
        assert!(sinks.take_wait(key_1, Duration::ZERO).unwrap().is_some());
        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 0);
        drop(c1_b);

        let key_2 = test_key(20, 200);
        let (c2, s2) = pair();
        sinks
            .insert_opened_sink(prediction_return_open_message(key_2), s2)
            .unwrap();
        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 1);
        sinks.remove_session(WireSessionId::new(200));
        assert!(
            sinks
                .take_wait(key_2, Duration::from_millis(5))
                .unwrap()
                .is_none()
        );
        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 0);
        drop(c2);

        let key_wait = test_key(30, 300);
        let waiter_sinks = sinks.clone();
        let waiter = thread::spawn(move || {
            waiter_sinks
                .take_wait(key_wait, Duration::from_secs(1))
                .unwrap()
                .expect("arriving open must satisfy parked waiter")
        });
        thread::sleep(Duration::from_millis(15));
        let (c3, s3) = pair();
        sinks
            .insert_opened_sink(prediction_return_open_message(key_wait), s3)
            .unwrap();
        let _delivered = waiter.join().unwrap();
        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 0);
        drop(c3);
    }

    #[test]
    fn final_stage_return_channels_promote_overflow_into_primary_and_egress_excludes_intermediate()
    {
        let (sinks, _drive_guard) = PredictionReturnSinks::channel_for_test();
        let intermediate_config = StageConfig {
            stage_index: 1,
            downstream: Some(skippy_protocol::PeerConfig {
                stage_id: "stage-2".to_string(),
                stage_index: 2,
                endpoint: "127.0.0.1:9002".to_string(),
                persistent_lane_marker: false,
            }),
            ..StageConfig::default()
        };
        assert!(matches!(
            StageReturnEgress::for_stage(&intermediate_config, Some(&sinks)),
            StageReturnEgress::Intermediate
        ));
        assert!(matches!(
            StageReturnEgress::for_stage(&StageConfig::default(), None),
            StageReturnEgress::Intermediate
        ));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let pair = || {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            (client, server)
        };
        let (_c1, s1) = pair();
        let (_c2, s2) = pair();
        let key_1 = test_key(1, 10);
        let key_2 = test_key(2, 20);

        let mut channels = FinalStageReturnChannels::new(&sinks);
        channels.insert(key_1, s1);
        assert!(channels.overflow.is_empty());
        assert!(channels.contains(key_1));

        channels.insert(key_2, s2);
        assert_eq!(channels.overflow.len(), 1);
        assert!(channels.get_mut(key_1).is_some());
        assert!(channels.get_mut(key_2).is_some());

        channels.release_session(WireSessionId::new(10));
        assert!(!channels.contains(key_1));
        assert!(channels.contains(key_2));
        assert!(channels.overflow.is_empty());
        assert!(channels.get_mut(key_2).is_some());
    }

    #[test]
    fn open_against_timed_out_waiter_returns_error_and_release_session_wakes_waiter() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();

        let (sinks, mut drive) = PredictionReturnSinks::channel();
        let key_timed_out = test_key(41, 100);
        let (dead_tx, dead_rx) = mpsc::sync_channel(1);
        drop(dead_rx);
        drive.handle_take(
            key_timed_out,
            sinks.next_waiter_id(),
            SinkStreamSender(dead_tx),
        );
        let permit = PendingOpenPermit::acquire(&sinks.pending_opened);
        let err = drive
            .handle_open(key_timed_out, server, permit)
            .expect_err("open against a timed-out waiter must fail rather than silently drop");
        assert!(err.to_string().contains("waiter timed out"), "{err:#}");
        assert_eq!(sinks.pending_opened.load(Ordering::Acquire), 0);
        drop(client);

        let key_waiting = test_key(42, 200);
        let (wait_tx, wait_rx) = mpsc::sync_channel(1);
        drive.handle_take(
            key_waiting,
            sinks.next_waiter_id(),
            SinkStreamSender(wait_tx),
        );
        drive.handle_release_session(WireSessionId::new(200));
        assert!(
            matches!(wait_rx.try_recv(), Err(mpsc::TryRecvError::Disconnected)),
            "release_session must wake Waiting entries for the torn-down session"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn hub_drive_accept_backoff_keeps_event_processing_unblocked() {
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let (event_tx, event_rx) = tokio_mpsc::unbounded_channel();
        let shutdown_trigger = Arc::new(StickyCancel::new());
        let shutdown = shutdown_trigger.subscribe();
        let mut drive = HubDrive::new(
            Some((listener, NonZeroUsize::new(4).unwrap())),
            NonZeroUsize::new(8).unwrap(),
            event_rx,
            event_tx.downgrade(),
            Arc::clone(&shutdown_trigger),
            shutdown,
        );

        drive.handle_accept_result(Err(io::Error::other("simulated too many open files")));
        assert!(drive.accept_backoff.is_armed());

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        event_tx
            .send(HubEvent::QueryHighWater { reply_tx })
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), drive.step_active())
            .await
            .expect("event_rx must remain responsive while accept_backoff is armed");
        assert_eq!(reply_rx.recv().unwrap(), 0);
        assert!(drive.accept_backoff.is_armed());

        shutdown_trigger.cancel();
        drive.into_draining().stop().await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn hub_drive_steps_return_immediately_when_shutdown_is_already_requested() {
        let shutdown_trigger = Arc::new(StickyCancel::new());
        let shutdown = shutdown_trigger.subscribe();
        let (event_tx, event_rx) = tokio_mpsc::unbounded_channel();
        let mut drive = HubDrive::new(
            None,
            NonZeroUsize::new(8).unwrap(),
            event_rx,
            event_tx.downgrade(),
            Arc::clone(&shutdown_trigger),
            shutdown,
        );
        assert!(!drive.is_stopping());

        shutdown_trigger.cancel();
        assert!(drive.is_stopping());

        tokio::time::timeout(Duration::from_secs(1), drive.step_active())
            .await
            .expect("step_active must return immediately once shutdown is requested");

        let mut draining = drive.into_draining();
        tokio::time::timeout(Duration::from_secs(1), draining.step_draining())
            .await
            .expect("step_draining must return immediately once shutdown is requested");
        draining.stop().await;
    }
}
