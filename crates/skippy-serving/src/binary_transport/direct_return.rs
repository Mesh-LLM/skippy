use std::{
    collections::{BTreeMap, HashMap},
    io,
    net::{IpAddr, SocketAddr, TcpListener, TcpStream},
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicUsize, Ordering},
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
        write_stage_message,
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener as TokioTcpListener, TcpStream as TokioTcpStream},
    sync::mpsc as tokio_mpsc,
    task::JoinSet,
};

use super::frame_stream::{DigestingIo, FramePeer, FrameStream};
use super::socket::{connect_downstream_socket, downstream_source_ip, resolve_downstream_endpoint};
use super::stage_execution::{
    CLIENT_READY_HELLO_OPT_IN_PEEK, client_ready_hello_enabled, send_client_ready_hello_if_enabled,
};
use super::{ShutdownWatch, StickyCancel};
use crate::{
    stage_frames::{AttemptFrames, ConnectionFrames},
    stage_session::StageAttempt,
};

mod observed;
use observed::ObservedReturn;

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
pub(crate) struct PredictionReturnKey {
    request_id: u64,
    session_id: u64,
}

impl PredictionReturnKey {
    #[must_use]
    pub(crate) fn new(request_id: u64, session_id: u64) -> Self {
        Self {
            request_id,
            session_id,
        }
    }

    #[must_use]
    pub(crate) fn session_id(self) -> u64 {
        self.session_id
    }
}

type ReturnSender = mpsc::Sender<Result<StageReply, String>>;

struct WaiterSlot {
    sender: ReturnSender,
    cancel: StickyCancel,
    /// The lane whose attempts the returned frames belong to.
    frames: Option<Arc<ConnectionFrames>>,
}

/// What a new reader takes from its waiter.
struct PreparedReader {
    sender: ReturnSender,
    waiter_cancel: ShutdownWatch,
    observed: Option<ObservedReturn>,
}

struct AttachedStreamRequest {
    stream: TcpStream,
    sender: ReturnSender,
    waiter_cancel: ShutdownWatch,
    guard_cancel: ShutdownWatch,
    observed: Option<ObservedReturn>,
    done: ReaderCompletion,
}

struct ReaderCompletion(Option<mpsc::Sender<()>>);

impl Drop for ReaderCompletion {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

struct ReturnReaderGuard {
    cancel: StickyCancel,
    done_rx: mpsc::Receiver<()>,
    attempt: Option<Arc<AttemptFrames>>,
}

impl Drop for ReturnReaderGuard {
    fn drop(&mut self) {
        self.cancel.cancel();
        // An observed reader of an answered request reads on for the frames
        // still on their way, which the request does not wait for.
        if self
            .attempt
            .as_ref()
            .is_none_or(|attempt| attempt.is_abandoned())
        {
            let _ = self.done_rx.recv();
        }
    }
}

enum HubReactorState {
    Idle,
    External(tokio_mpsc::UnboundedSender<AttachedStreamRequest>),
    Owned {
        attach_tx: tokio_mpsc::UnboundedSender<AttachedStreamRequest>,
        thread: JoinHandle<()>,
    },
    Closed,
}

pub struct PredictionReturnHub {
    waiters: Mutex<HashMap<PredictionReturnKey, WaiterSlot>>,
    shutdown: StickyCancel,
    reactor: Mutex<HubReactorState>,
}

// Return sinks normally wait only until the matching generation reaches the
// final stage. Bound unmatched opens so they cannot retain sockets indefinitely
// without limit; a rejected preferred sink uses the existing reverse fallback.
const MAX_PENDING_PREDICTION_RETURN_SINKS: usize = 64;
const PREDICTION_RETURN_OPEN_TIMEOUT: Duration = Duration::from_secs(5);
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);
const MAX_PREDICTION_RETURN_CONNECTIONS: usize = 1024;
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

struct PendingReturnSink(TcpStream);

impl PendingReturnSink {
    #[must_use]
    fn new(stream: TcpStream) -> Self {
        Self(stream)
    }

    #[must_use]
    fn into_stream(self) -> TcpStream {
        self.0
    }

    #[must_use]
    fn is_peer_alive(&self) -> bool {
        if self.0.set_nonblocking(true).is_err() {
            return false;
        }
        let mut byte = [0_u8; 1];
        let alive = loop {
            match self.0.peek(&mut byte) {
                Ok(0) => break false,
                Ok(_) => break true,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break true,
                Err(error) if is_peer_disconnect(&error) => break false,
                Err(_) => break false,
            }
        };
        let _ = self.0.set_nonblocking(false);
        alive
    }
}

#[derive(Default)]
pub(crate) struct PredictionReturnSinks {
    streams: Mutex<HashMap<PredictionReturnKey, PendingReturnSink>>,
}

pub(crate) struct SessionReturnChannels<'a> {
    claimed: BTreeMap<PredictionReturnKey, FrameStream>,
    frames: Option<Arc<ConnectionFrames>>,
    pending_sinks: Option<&'a PredictionReturnSinks>,
}

impl<'a> SessionReturnChannels<'a> {
    #[must_use]
    pub(crate) fn new(
        pending_sinks: Option<&'a PredictionReturnSinks>,
        frames: Option<&Arc<ConnectionFrames>>,
    ) -> Self {
        Self {
            claimed: BTreeMap::new(),
            frames: frames.cloned(),
            pending_sinks,
        }
    }

    #[must_use]
    pub(crate) fn contains(&self, key: PredictionReturnKey) -> bool {
        self.claimed.contains_key(&key)
    }

    #[must_use]
    pub(crate) fn get_mut(&mut self, key: PredictionReturnKey) -> Option<&mut FrameStream> {
        self.claimed.get_mut(&key)
    }

    pub(crate) fn wrap(&self, stream: TcpStream) -> FrameStream {
        FrameStream::new(stream, FramePeer::DirectReturn, self.frames.as_ref())
    }

    pub(crate) fn insert(&mut self, key: PredictionReturnKey, stream: TcpStream) {
        let stream = self.wrap(stream);
        self.claimed.insert(key, stream);
    }

    #[must_use]
    pub(crate) fn pending_sinks(&self) -> Option<&'a PredictionReturnSinks> {
        self.pending_sinks
    }

    pub(crate) fn release_session(&mut self, session_id: u64) {
        self.claimed.retain(|key, _| key.session_id() != session_id);
        if let Some(pending_sinks) = self.pending_sinks {
            pending_sinks.remove_session(session_id);
        }
    }
}

impl Default for PredictionReturnHub {
    fn default() -> Self {
        Self {
            waiters: Mutex::new(HashMap::new()),
            shutdown: StickyCancel::new(),
            reactor: Mutex::new(HubReactorState::Idle),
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

    fn start_with_connection_limit(bind_addr: SocketAddr, connection_limit: usize) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("bind direct prediction return listener {bind_addr}"))?;
        listener
            .set_nonblocking(true)
            .context("set direct prediction return listener nonblocking")?;
        let hub = Arc::new(PredictionReturnHub::default());
        let (attach_tx, attach_rx) = tokio_mpsc::unbounded_channel();
        {
            let mut reactor = hub.reactor.lock().unwrap_or_else(PoisonError::into_inner);
            *reactor = HubReactorState::External(attach_tx);
        }
        let thread = spawn_reactor_thread(
            Some((listener, connection_limit)),
            Arc::downgrade(&hub),
            hub.subscribe_shutdown(),
            attach_rx,
        )?;
        Ok(Self {
            thread: Some(thread),
            hub,
        })
    }

    #[must_use]
    pub fn hub(&self) -> Arc<PredictionReturnHub> {
        self.hub.clone()
    }
}

fn spawn_reactor_thread(
    listener: Option<(TcpListener, usize)>,
    hub: Weak<PredictionReturnHub>,
    shutdown: ShutdownWatch,
    attach_rx: tokio_mpsc::UnboundedReceiver<AttachedStreamRequest>,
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
                let bound = match listener {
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
                let _ = ready_tx.send(Ok(()));
                run_reactor_loop(bound, hub, shutdown, attach_rx).await;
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

async fn accept_next(listener: Option<&TokioTcpListener>) -> io::Result<TokioTcpStream> {
    match listener {
        Some(listener) => listener.accept().await.map(|(stream, _)| stream),
        None => std::future::pending().await,
    }
}

async fn run_reactor_loop(
    bound: Option<(TokioTcpListener, usize)>,
    hub: Weak<PredictionReturnHub>,
    mut shutdown: ShutdownWatch,
    mut attach_rx: tokio_mpsc::UnboundedReceiver<AttachedStreamRequest>,
) {
    let (listener, connection_limit) = match bound {
        Some((listener, limit)) => (Some(listener), limit),
        None => (None, 0),
    };
    let active_connections = Arc::new(AtomicUsize::new(0));
    let mut tasks = JoinSet::new();

    loop {
        tokio::select! {
            biased;
            () = shutdown.wait() => break,
            Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
            Some(attached) = attach_rx.recv() => {
                spawn_attached_stream(&mut tasks, attached, shutdown.clone());
            }
            accepted = accept_next(listener.as_ref()), if listener.is_some() => {
                if matches!(
                    handle_accept_result(
                        accepted,
                        &mut tasks,
                        &active_connections,
                        connection_limit,
                        &hub,
                        &mut shutdown,
                    )
                    .await,
                    StreamControl::Stop
                ) {
                    break;
                }
            }
        }
    }

    drop(attach_rx);
    tasks.shutdown().await;
}

async fn handle_accept_result(
    accepted: io::Result<TokioTcpStream>,
    tasks: &mut JoinSet<()>,
    active_connections: &Arc<AtomicUsize>,
    connection_limit: usize,
    hub: &Weak<PredictionReturnHub>,
    shutdown: &mut ShutdownWatch,
) -> StreamControl {
    match accepted {
        Ok(stream) => {
            spawn_accepted_connection(
                tasks,
                stream,
                active_connections,
                connection_limit,
                hub,
                shutdown,
            );
            StreamControl::Continue
        }
        Err(error) if error.kind() == io::ErrorKind::Interrupted => StreamControl::Continue,
        Err(error) => {
            tracing::warn!("direct prediction return listener accept failed: {error}");
            wait_accept_error_backoff(shutdown).await
        }
    }
}

fn spawn_accepted_connection(
    tasks: &mut JoinSet<()>,
    stream: TokioTcpStream,
    active_connections: &Arc<AtomicUsize>,
    connection_limit: usize,
    hub: &Weak<PredictionReturnHub>,
    shutdown: &ShutdownWatch,
) {
    let Some(slot) = ConnectionSlot::claim(active_connections, connection_limit) else {
        return;
    };
    let _ = stream.set_nodelay(true);
    let hub = hub.clone();
    let task_shutdown = shutdown.clone();
    tasks.spawn(async move {
        let _slot = slot;
        if let Err(error) = handle_prediction_return_connection_async(
            hub,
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

async fn wait_accept_error_backoff(shutdown: &mut ShutdownWatch) -> StreamControl {
    tokio::select! {
        biased;
        () = shutdown.wait() => StreamControl::Stop,
        () = tokio::time::sleep(ACCEPT_ERROR_BACKOFF) => StreamControl::Continue,
    }
}

fn spawn_attached_stream(
    tasks: &mut JoinSet<()>,
    attached: AttachedStreamRequest,
    hub_shutdown: ShutdownWatch,
) {
    // An observed stream of a request that already ended is still drained.
    let ended = attached.guard_cancel.is_requested() || attached.waiter_cancel.is_requested();
    if (ended && attached.observed.is_none()) || hub_shutdown.is_requested() {
        return;
    }
    let AttachedStreamRequest {
        stream,
        sender,
        waiter_cancel,
        guard_cancel,
        observed,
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
            guard_cancel: Some(guard_cancel),
        };
        let served = match observed {
            Some(observed) => observed.serve(stream, &sender, &mut cancel, true).await,
            None => serve_speculative_return_stream(stream, &sender, &mut cancel).await,
        };
        if let Err(error) = served {
            tracing::warn!("direct prediction return reader failed: {error:#}");
        }
    });
}

/// One of the listener's connection slots, released when dropped.
struct ConnectionSlot(Arc<AtomicUsize>);

impl ConnectionSlot {
    fn claim(active: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        active
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < limit).then_some(count + 1)
            })
            .ok()
            .map(|_| Self(active.clone()))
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

struct CancelSet {
    hub_shutdown: ShutdownWatch,
    waiter_cancel: ShutdownWatch,
    guard_cancel: Option<ShutdownWatch>,
}

impl CancelSet {
    #[must_use]
    fn is_cancelled(&self) -> bool {
        self.hub_shutdown.is_requested()
            || self.waiter_cancel.is_requested()
            || self
                .guard_cancel
                .as_ref()
                .is_some_and(ShutdownWatch::is_requested)
    }

    async fn cancelled(&mut self) {
        if self.is_cancelled() {
            return;
        }
        match self.guard_cancel.as_mut() {
            Some(guard_cancel) => {
                tokio::select! {
                    () = self.hub_shutdown.wait() => {}
                    () = self.waiter_cancel.wait() => {}
                    () = guard_cancel.wait() => {}
                }
            }
            None => {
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
    hub: Weak<PredictionReturnHub>,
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
    let Some(hub) = hub.upgrade() else {
        return Ok(());
    };
    let PreparedReader {
        sender,
        waiter_cancel,
        observed,
    } = hub.prepare_active_waiter(&open)?;
    drop(hub);
    let mut cancel = CancelSet {
        hub_shutdown: shutdown,
        waiter_cancel,
        guard_cancel: None,
    };
    ActiveReturnStream::new(stream)
        .serve(observed, &sender, &mut cancel)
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
    stream
        .set_nonblocking(true)
        .context("set direct prediction return stream nonblocking")?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .context("build direct prediction return Tokio runtime")?;
    let shutdown_rx = hub.subscribe_shutdown();
    let weak_hub = Arc::downgrade(&hub);
    runtime.block_on(async move {
        let stream = TokioTcpStream::from_std(stream)
            .context("adopt direct prediction return stream into Tokio")?;
        handle_prediction_return_connection_async(weak_hub, shutdown_rx, stream, open_timeout).await
    })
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
        let drained = {
            let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut *waiters)
        };
        for (_, slot) in drained {
            slot.cancel.cancel();
        }
        let owned_thread = {
            let mut reactor = self.reactor.lock().unwrap_or_else(PoisonError::into_inner);
            match std::mem::replace(&mut *reactor, HubReactorState::Closed) {
                HubReactorState::Owned { thread, .. } => Some(thread),
                HubReactorState::Idle | HubReactorState::External(_) | HubReactorState::Closed => {
                    None
                }
            }
        };
        if let Some(thread) = owned_thread
            && thread.thread().id() != thread::current().id()
        {
            let _ = thread.join();
        }
    }

    pub(crate) fn register(
        self: &Arc<Self>,
        request_id: u64,
        session_id: u64,
    ) -> Result<PredictionReturnReceiver> {
        let key = PredictionReturnKey::new(request_id, session_id);
        let (sender, receiver) = mpsc::channel();
        let cancel = StickyCancel::new();
        let previous = {
            let mut waiters = self
                .waiters
                .lock()
                .map_err(|_| anyhow!("prediction return hub lock poisoned"))?;
            if self.is_shutdown() {
                bail!("prediction return hub is shut down");
            }
            waiters.insert(
                key,
                WaiterSlot {
                    sender,
                    cancel,
                    frames: None,
                },
            )
        };
        if let Some(previous) = previous {
            previous.cancel.cancel();
        }
        Ok(PredictionReturnReceiver {
            key,
            hub: self.clone(),
            receiver: Mutex::new(receiver),
            attached_readers: Mutex::new(Vec::new()),
        })
    }

    /// Gives the waiter of `key` a new channel and cancels streams read for
    /// the prior attempt so their close cannot fail the next attempt.
    fn restart_waiter(&self, key: PredictionReturnKey) -> ReturnChannel {
        let (sender, receiver) = mpsc::channel();
        let cancel = StickyCancel::new();
        let previous = {
            let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
            if self.is_shutdown() {
                None
            } else {
                let frames = waiters.get(&key).and_then(|slot| slot.frames.clone());
                waiters.insert(
                    key,
                    WaiterSlot {
                        sender,
                        cancel,
                        frames,
                    },
                )
            }
        };
        if let Some(previous) = previous {
            previous.cancel.cancel();
        }
        receiver
    }

    pub(crate) fn unregister(&self, key: PredictionReturnKey) {
        let removed = self
            .waiters
            .lock()
            .ok()
            .and_then(|mut waiters| waiters.remove(&key));
        if let Some(slot) = removed {
            slot.cancel.cancel();
        }
    }

    fn prepare_waiter(&self, key: PredictionReturnKey) -> Result<PreparedReader> {
        let (sender, cancel, frames) = {
            let waiters = self
                .waiters
                .lock()
                .map_err(|_| anyhow!("prediction return hub lock poisoned"))?;
            if self.is_shutdown() {
                bail!("prediction return hub is shut down");
            }
            let slot = waiters.get(&key).ok_or_else(|| {
                anyhow!("no prediction return waiter for request {}", key.request_id)
            })?;
            (
                slot.sender.clone(),
                slot.cancel.subscribe(),
                slot.frames.clone(),
            )
        };
        // The attempt that a return stream opened now belongs to.
        let observed = frames
            .and_then(|frames| {
                frames.return_attempt(StageAttempt {
                    request_id: key.request_id,
                    session_id: key.session_id,
                })
            })
            .map(ObservedReturn::new);
        Ok(PreparedReader {
            sender,
            waiter_cancel: cancel,
            observed,
        })
    }

    fn prepare_active_waiter(&self, open: &StageWireMessage) -> Result<PreparedReader> {
        if open.kind != WireMessageKind::PredictionReturnOpen {
            bail!("expected prediction return open message");
        }
        let key = PredictionReturnKey::new(open.request_id, open.session_id);
        self.prepare_waiter(key)
    }

    fn ensure_attach_tx(
        self: &Arc<Self>,
    ) -> Result<Option<tokio_mpsc::UnboundedSender<AttachedStreamRequest>>> {
        let mut reactor = self
            .reactor
            .lock()
            .map_err(|_| anyhow!("prediction return reactor lock poisoned"))?;
        match &*reactor {
            HubReactorState::External(tx) | HubReactorState::Owned { attach_tx: tx, .. } => {
                return Ok(Some(tx.clone()));
            }
            HubReactorState::Closed => return Ok(None),
            HubReactorState::Idle => {}
        }
        if self.is_shutdown() {
            *reactor = HubReactorState::Closed;
            return Ok(None);
        }
        let (attach_tx, attach_rx) = tokio_mpsc::unbounded_channel();
        let thread = spawn_reactor_thread(
            None,
            Arc::downgrade(self),
            self.subscribe_shutdown(),
            attach_rx,
        )?;
        let tx = attach_tx.clone();
        *reactor = HubReactorState::Owned { attach_tx, thread };
        Ok(Some(tx))
    }

    fn attach_speculative_stream(
        self: &Arc<Self>,
        key: PredictionReturnKey,
        stream: TcpStream,
    ) -> Result<Option<ReturnReaderGuard>> {
        let PreparedReader {
            sender,
            waiter_cancel,
            observed,
        } = self.prepare_waiter(key)?;
        let attempt = observed.as_ref().map(ObservedReturn::attempt);
        let Some(attach_tx) = self.ensure_attach_tx()? else {
            return Ok(None);
        };
        let cancel = StickyCancel::new();
        let guard_cancel = cancel.subscribe();
        let (done_tx, done_rx) = mpsc::channel();
        let request = AttachedStreamRequest {
            stream,
            sender,
            waiter_cancel,
            guard_cancel,
            observed,
            done: ReaderCompletion(Some(done_tx)),
        };
        if attach_tx.send(request).is_err() {
            return Ok(None);
        }
        Ok(Some(ReturnReaderGuard {
            cancel,
            done_rx,
            attempt,
        }))
    }

    pub(crate) fn handle_return_connection(
        &self,
        open: StageWireMessage,
        stream: TcpStream,
    ) -> Result<()> {
        let PreparedReader {
            sender,
            waiter_cancel,
            observed,
        } = self.prepare_active_waiter(&open)?;
        stream
            .set_nonblocking(true)
            .context("set direct prediction return stream nonblocking")?;
        let _ = stream.set_nodelay(true);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .context("build direct prediction return Tokio runtime")?;
        let mut cancel = CancelSet {
            hub_shutdown: self.subscribe_shutdown(),
            waiter_cancel,
            guard_cancel: None,
        };
        runtime.block_on(async move {
            let stream = TokioTcpStream::from_std(stream)
                .context("adopt direct prediction return stream into Tokio")?;
            ActiveReturnStream::new(stream)
                .serve(observed, &sender, &mut cancel)
                .await
        })
    }
}

async fn read_exact_append(
    stream: &mut TokioTcpStream,
    buf: &mut Vec<u8>,
    count: usize,
) -> io::Result<()> {
    let start = buf.len();
    buf.resize(start + count, 0);
    stream.read_exact(&mut buf[start..]).await?;
    Ok(())
}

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
    /// The connection broke between frames, so frames may have been lost.
    Disconnected,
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
    attempt: Option<&AttemptFrames>,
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
    let fixed_tail = predicted_count * 4 + 8;
    let mut frame = Vec::with_capacity(header.len() + fixed_tail + STAGE_REPLY_STATS_WIRE_BYTES);
    frame.extend_from_slice(&header);
    read_exact_append(stream, &mut frame, fixed_tail).await?;

    let draft_marker = read_le_i32(&frame[frame.len() - 4..]) & !REPLY_DRAFT_FOLLOWS_BIT;
    match draft_marker {
        0 => {}
        1 | 2 => {
            read_exact_append(stream, &mut frame, 4).await?;
            let draft_tokens = checked_reply_count(
                read_le_i32(&frame[frame.len() - 4..]),
                MAX_STAGE_PREDICTED_TOKENS,
                "negative native MTP draft token count",
                "native MTP draft token count exceeds maximum",
            )?;
            read_exact_append(stream, &mut frame, draft_tokens * 4 + 8).await?;
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown native MTP draft reply marker",
            ));
        }
    }

    read_exact_append(stream, &mut frame, STAGE_REPLY_STATS_WIRE_BYTES).await?;

    if kind == WireReplyKind::TokenScores {
        read_exact_append(stream, &mut frame, 4).await?;
        let mut count_bytes = [0_u8; 4];
        count_bytes.copy_from_slice(&frame[frame.len() - 4..]);
        let score_count = u32::from_le_bytes(count_bytes) as usize;
        if score_count > MAX_REPLY_READOUT_SCORES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid readout count",
            ));
        }
        read_exact_append(stream, &mut frame, score_count * 4).await?;
    }

    let mut cursor = io::Cursor::new(frame.as_slice());
    let reply = match attempt {
        Some(attempt) => {
            let mut reader = DigestingIo::new(&mut cursor);
            let reply = recv_reply(&mut reader)?;
            attempt.push_direct_return(&reader.finish());
            reply
        }
        None => recv_reply(&mut cursor)?,
    };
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
            Err(error) if is_peer_disconnect(&error) => Ok(FrameStart::Disconnected),
            Err(error) => Err(error),
        },
    }
}

async fn serve_speculative_return_stream(
    stream: TokioTcpStream,
    sender: &ReturnSender,
    cancel: &mut CancelSet,
) -> Result<()> {
    if let Some((active, first_frame)) = SpeculativeReturnStream::new(stream)
        .await_first_frame(sender, cancel)
        .await?
    {
        active
            .run_from_first_frame(first_frame, sender, cancel)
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
        sender: &ReturnSender,
        cancel: &mut CancelSet,
    ) -> Result<Option<(ActiveReturnStream, InFlightReplyHeader)>> {
        match await_frame_start(&mut self.stream, cancel).await {
            Ok(FrameStart::Started(in_flight)) => {
                Ok(Some((ActiveReturnStream::new(self.stream), in_flight)))
            }
            Ok(
                FrameStart::ClosedBeforeFrame | FrameStart::Disconnected | FrameStart::Cancelled,
            ) => Ok(None),
            Err(error) => {
                let _ = sender.send(Err(error.to_string()));
                Err(error).context("read speculative prediction return")
            }
        }
    }
}

/// Reverse-connected return stream, or a speculative stream once the first
/// reply byte has arrived. Once active, any EOF or disconnect fails the waiter.
struct ActiveReturnStream {
    stream: TokioTcpStream,
}

impl ActiveReturnStream {
    #[must_use]
    fn new(stream: TokioTcpStream) -> Self {
        Self { stream }
    }

    async fn finish_frame(
        &mut self,
        in_flight: InFlightReplyHeader,
        cancel: &mut CancelSet,
    ) -> io::Result<FinishedFrame> {
        tokio::select! {
            biased;
            () = cancel.cancelled() => Ok(FinishedFrame::Cancelled),
            result = read_reply_frame_after_first_read(&mut self.stream, in_flight, None) => match result {
                Ok(reply) => Ok(FinishedFrame::Reply(Box::new(reply))),
                Err(_) if cancel.is_cancelled() => Ok(FinishedFrame::Cancelled),
                Err(error) => Err(error),
            },
        }
    }

    async fn deliver_frame(
        &mut self,
        in_flight: InFlightReplyHeader,
        sender: &ReturnSender,
        cancel: &mut CancelSet,
    ) -> Result<StreamControl> {
        match self.finish_frame(in_flight, cancel).await {
            Ok(FinishedFrame::Reply(reply)) => {
                if sender.send(Ok(*reply)).is_ok() {
                    Ok(StreamControl::Continue)
                } else {
                    Ok(StreamControl::Stop)
                }
            }
            Ok(FinishedFrame::Cancelled) => Ok(StreamControl::Stop),
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                let _ = sender.send(Err(format!(
                    "direct prediction return closed before the next reply: {error}"
                )));
                Ok(StreamControl::Stop)
            }
            Err(error) => {
                let _ = sender.send(Err(error.to_string()));
                Err(error).context("read direct prediction return")
            }
        }
    }

    async fn serve(
        self,
        observed: Option<ObservedReturn>,
        sender: &ReturnSender,
        cancel: &mut CancelSet,
    ) -> Result<()> {
        match observed {
            Some(observed) => observed.serve(self.stream, sender, cancel, false).await,
            None => self.run(sender, cancel).await,
        }
    }

    async fn run_from_first_frame(
        mut self,
        first_frame: InFlightReplyHeader,
        sender: &ReturnSender,
        cancel: &mut CancelSet,
    ) -> Result<()> {
        match self.deliver_frame(first_frame, sender, cancel).await? {
            StreamControl::Continue => self.run(sender, cancel).await,
            StreamControl::Stop => Ok(()),
        }
    }

    async fn run(mut self, sender: &ReturnSender, cancel: &mut CancelSet) -> Result<()> {
        loop {
            match await_frame_start(&mut self.stream, cancel).await {
                Ok(FrameStart::Started(in_flight)) => {
                    if matches!(
                        self.deliver_frame(in_flight, sender, cancel).await?,
                        StreamControl::Stop
                    ) {
                        return Ok(());
                    }
                }
                Ok(FrameStart::Cancelled) => return Ok(()),
                Ok(FrameStart::ClosedBeforeFrame | FrameStart::Disconnected) => {
                    let _ = sender.send(Err(
                        "direct prediction return closed before the next reply: unexpected end of file"
                            .to_string(),
                    ));
                    return Ok(());
                }
                Err(error) => {
                    let _ = sender.send(Err(error.to_string()));
                    return Err(error).context("read direct prediction return");
                }
            }
        }
    }
}

pub(crate) struct PredictionReturnReceiver {
    key: PredictionReturnKey,
    hub: Arc<PredictionReturnHub>,
    /// Replaced by [`Self::restart`], which the request's own thread calls
    /// between its waits.
    receiver: Mutex<ReturnChannel>,
    attached_readers: Mutex<Vec<ReturnReaderGuard>>,
}

type ReturnChannel = mpsc::Receiver<Result<StageReply, String>>;

impl PredictionReturnReceiver {
    /// Counts the returned frames towards the attempts of the request's lane.
    pub(crate) fn observe_frames(&self, frames: &Arc<ConnectionFrames>) {
        if let Ok(mut waiters) = self.hub.waiters.lock()
            && let Some(slot) = waiters.get_mut(&self.key)
        {
            slot.frames = Some(Arc::clone(frames));
        }
    }

    /// Whether this stage opened a stream for the replies of the current attempt.
    pub(crate) fn opened(&self) -> bool {
        !self
            .attached_readers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    pub(crate) fn attach_opened_stream(&self, stream: TcpStream) -> bool {
        match self.hub.attach_speculative_stream(self.key, stream) {
            Ok(Some(guard)) => {
                self.attached_readers
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(guard);
                true
            }
            Ok(None) => false,
            Err(error) => {
                tracing::warn!("direct prediction return reader failed: {error:#}");
                false
            }
        }
    }

    /// Starts the request's replies over, after a stop ended an attempt that
    /// used the same request ids, such as a missed prefix restore. The stop
    /// closes the attempt's return streams, and the end of each stream is
    /// reported to the channel its reader took. Those ends belong to the
    /// attempt: the next attempt's replies arrive on a new channel, so the
    /// end of a stream the stop closed cannot fail them.
    pub(crate) fn restart(&self) {
        let receiver = self.hub.restart_waiter(self.key);
        *self.receiver.lock().unwrap_or_else(PoisonError::into_inner) = receiver;
        let old_readers = std::mem::take(
            &mut *self
                .attached_readers
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        drop(old_readers);
    }

    fn recv_timeout(&self, timeout: Duration) -> Result<Option<StageReply>> {
        let received = self
            .receiver
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .recv_timeout(timeout);
        match received {
            Ok(Ok(reply)) => Ok(Some(reply)),
            Ok(Err(error)) => Err(anyhow!(error)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => {
                Err(anyhow!("prediction return channel disconnected"))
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
        self.hub.unregister(self.key);
        let guards = std::mem::take(
            &mut *self
                .attached_readers
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        drop(guards);
    }
}

impl PredictionReturnSinks {
    pub(crate) fn insert_opened_sink(
        &self,
        open: StageWireMessage,
        stream: TcpStream,
    ) -> Result<()> {
        if open.kind != WireMessageKind::PredictionReturnOpen {
            bail!("expected prediction return open message");
        }
        let key = PredictionReturnKey::new(open.request_id, open.session_id);
        let mut streams = self
            .streams
            .lock()
            .map_err(|_| anyhow!("prediction return sinks lock poisoned"))?;
        streams.retain(|_, sink| sink.is_peer_alive());
        if !streams.contains_key(&key) && streams.len() >= MAX_PENDING_PREDICTION_RETURN_SINKS {
            bail!("too many pending prediction return sinks");
        }
        streams.insert(key, PendingReturnSink::new(stream));
        Ok(())
    }

    pub(crate) fn take_wait(
        &self,
        request_id: u64,
        session_id: u64,
        timeout: Duration,
    ) -> Result<Option<TcpStream>> {
        let key = PredictionReturnKey::new(request_id, session_id);
        let started = std::time::Instant::now();
        loop {
            if let Some(sink) = self
                .streams
                .lock()
                .map_err(|_| anyhow!("prediction return sinks lock poisoned"))?
                .remove(&key)
            {
                return Ok(Some(sink.into_stream()));
            }
            if started.elapsed() >= timeout {
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    pub(crate) fn remove_session(&self, session_id: u64) {
        if let Ok(mut streams) = self.streams.lock() {
            streams.retain(|key, _| key.session_id() != session_id);
        }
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
    request_id: u64,
    session_id: u64,
    not_ready_context: &'static str,
) -> Result<TcpStream> {
    let mut stream = connect_downstream_socket(return_addr, source_ip, Duration::from_secs(2))
        .map_err(|error| anyhow!(error))?;
    stream.set_nodelay(true).ok();
    send_client_ready_hello_if_enabled(&mut stream)
        .context("send prediction return client ready hello")?;
    // Bound the ready handshake read. `recv_ready` is a blocking `read_exact`;
    // without a timeout a stalled downstream connection hangs the return-sink
    // open forever, blocking generation from falling back to the upstream reply.
    // A single short deadline (no outer retry) fails fast to that fallback.
    // Both the set and the clear are propagated: if the set fails, `recv_ready`
    // would be unbounded (defeating the fix); if the clear fails, the handshake
    // timeout would leak into the sink's later reads.
    stream
        .set_read_timeout(Some(RETURN_SINK_READY_READ_TIMEOUT))
        .context("set prediction return ready read timeout")?;
    let ready = recv_ready(&mut stream).context(not_ready_context);
    stream
        .set_read_timeout(None)
        .context("clear prediction return ready read timeout")?;
    ready?;
    write_stage_message(
        &mut stream,
        &prediction_return_open_message(request_id, session_id),
    )
    .context("open prediction return stream")?;
    Ok(stream)
}

pub(crate) fn open_prediction_return_stream(
    config: &StageConfig,
    topology: Option<&StageTopology>,
    request_id: u64,
    session_id: u64,
    _timeout_secs: u64,
) -> Result<TcpStream> {
    let endpoint = driver_stage_endpoint(config, topology)?;
    let source_ip = downstream_source_ip(config)?;
    let return_addr = resolve_downstream_endpoint(endpoint, source_ip)?;
    open_return_sink_once(
        return_addr,
        source_ip,
        request_id,
        session_id,
        "prediction return sink did not become ready",
    )
    .with_context(|| format!("connect direct prediction return sink at {endpoint}"))
}

pub(crate) fn open_downstream_prediction_return_stream(
    config: &StageConfig,
    request_id: u64,
    session_id: u64,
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
        request_id,
        session_id,
        "downstream prediction return sink did not become ready",
    )
    .with_context(|| format!("connect downstream prediction return sink at {endpoint}"))
}

pub(crate) fn send_direct_prediction_return(
    stream: &mut FrameStream,
    reply: StageReply,
) -> Result<()> {
    stream
        .send_reply(&reply)
        .context("send direct prediction return")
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

fn strip_tcp_prefix(endpoint: &str) -> &str {
    endpoint.strip_prefix("tcp://").unwrap_or(endpoint)
}

/// Construct the opening request for a direct prediction-return connection.
fn prediction_return_open_message(request_id: u64, session_id: u64) -> StageWireMessage {
    StageWireMessage {
        kind: WireMessageKind::PredictionReturnOpen,
        pos_start: 0,
        token_count: 0,
        state: StageStateHeader::new(WireMessageKind::PredictionReturnOpen),
        request_id,
        session_id,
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

    #[test]
    fn handle_return_connection_delivers_reply_to_registered_waiter() {
        let request_id = 17;
        let session_id = 23;
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(request_id, session_id).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(request_id, session_id);
        let handle = {
            let hub = hub.clone();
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
    fn prediction_return_open_rejects_metadata_before_reading_its_body() {
        let hub = Arc::new(PredictionReturnHub::default());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        let handle = thread::spawn(move || {
            let _ = result_tx.send(handle_prediction_return_connection(hub, server));
        });

        recv_ready(&mut client).unwrap();

        let mut header = Vec::new();
        write_stage_message(&mut header, &prediction_return_open_message(1, 2)).unwrap();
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
        // A client that connects and never sends its open message must not
        // hold the connection's thread forever.
        let hub = Arc::new(PredictionReturnHub::default());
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
        // Each byte arrives well within a per-read timeout, but the whole open
        // takes far longer than the deadline allows.
        let hub = Arc::new(PredictionReturnHub::default());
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
        write_stage_message(&mut header, &prediction_return_open_message(1, 2)).unwrap();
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
        // A peer that opens its return stream and then never replies must not
        // keep the connection once the request it belongs to is over.
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(31, 37).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(31, 37);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let handle = {
            let hub = hub.clone();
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
        let listener = PredictionReturnListener::start_with_connection_limit(addr, 1).unwrap();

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
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(53, 59).unwrap();
        let started = std::time::Instant::now();

        assert!(
            receiver
                .recv_expected_timeout(WireReplyKind::PredictedTokens, Duration::from_millis(10),)
                .unwrap()
                .is_none()
        );
        assert!(started.elapsed() >= Duration::from_millis(8));
    }

    #[test]
    fn closed_prediction_return_wakes_waiter_with_error() {
        let request_id = 61;
        let session_id = 67;
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(request_id, session_id).unwrap();
        let listener = TcpListener::bind("localhost:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(request_id, session_id);
        let handle = {
            let hub = hub.clone();
            thread::spawn(move || hub.handle_return_connection(open, server))
        };

        drop(client);

        let error = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(1))
            .expect_err("closed prediction return must wake the waiter");
        assert!(error.to_string().contains("closed before the next reply"));
        handle.join().unwrap().unwrap();
    }

    /// Opens a return stream for `request_id`/`session_id` on `hub`, as the
    /// final stage does, and returns its peer end and reader.
    fn open_return_stream(
        hub: &Arc<PredictionReturnHub>,
        request_id: u64,
        session_id: u64,
    ) -> (TcpStream, JoinHandle<Result<()>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(request_id, session_id);
        let hub = hub.clone();
        let reader = thread::spawn(move || hub.handle_return_connection(open, server));
        (client, reader)
    }

    // A missed prefix restore ends with a stop that closes the final stage's
    // return stream; the request then prefills in full under the same ids.
    #[test]
    fn a_return_stream_closed_by_a_restore_cleanup_does_not_fail_the_retry() {
        let (request_id, session_id) = (71, 73);
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(request_id, session_id).unwrap();

        // the restore attempt: the final stage misses and says so
        let (mut attempt, attempt_reader) = open_return_stream(&hub, request_id, session_id);
        send_reply_ack_with_stats(&mut attempt, Default::default()).unwrap();
        let miss = receiver
            .recv_one_of_timeout(
                &[WireReplyKind::PredictedToken, WireReplyKind::Ack],
                Duration::from_secs(5),
            )
            .unwrap()
            .expect("the miss reply");
        assert_eq!(miss.kind, WireReplyKind::Ack);
        // the cleanup stop closes the stream before it is acknowledged
        drop(attempt);
        attempt_reader.join().unwrap().unwrap();
        receiver.restart();

        // the full prefill: the final stage opens a new stream
        let (mut retry, retry_reader) = open_return_stream(&hub, request_id, session_id);
        send_reply_predicted_with_stats(&mut retry, 42, Default::default()).unwrap();
        let reply = receiver
            .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_secs(5))
            .expect("the retry's reply, not the end of the restore's stream")
            .expect("a reply within the timeout");
        assert_eq!(reply.predicted, 42);
        drop(retry);
        retry_reader.join().unwrap().unwrap();
    }

    #[test]
    fn a_restart_forgets_the_return_stream_opened_for_the_attempt() {
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(79, 83).unwrap();
        assert!(!receiver.opened());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(receiver.attach_opened_stream(stream));
        assert!(receiver.opened());

        receiver.restart();
        assert!(!receiver.opened());
    }

    /// A return stream dropped before it is read may have missed frames.
    #[test]
    fn a_return_stream_never_read_withholds_the_digest() {
        let capacity = std::num::NonZeroUsize::new(1).unwrap();
        let (observer, mut reports) =
            crate::stage_frames::StageFrameObserver::channel("coordinator", 2, capacity);
        let frames = ConnectionFrames::new(&observer, &StageConfig::default());
        let hub = Arc::new(PredictionReturnHub::default());
        let returned = hub.register(11, 13).unwrap();
        returned.observe_frames(&frames);
        let reader = hub.prepare_waiter(returned.key).unwrap();
        assert!(reader.observed.is_some());

        drop(returned);
        drop(reader);
        frames.release();
        assert_eq!(reports.try_recv().unwrap().direct_return, None);
    }

    /// Direct-return transport preserves typed native MTP draft evidence.
    #[test]
    fn direct_prediction_return_preserves_typed_native_mtp_draft() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();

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
        send_direct_prediction_return(&mut FrameStream::unobserved(server), reply).unwrap();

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
    fn prediction_return_sinks_store_upstream_opened_streams() {
        let request_id = 31;
        let session_id = 37;
        let sinks = PredictionReturnSinks::default();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();

        sinks
            .insert_opened_sink(
                prediction_return_open_message(request_id, session_id),
                server,
            )
            .unwrap();

        let stream = sinks
            .take_wait(request_id, session_id, Duration::from_millis(1))
            .unwrap()
            .expect("registered prediction return sink");
        assert_eq!(stream.peer_addr().unwrap(), client.local_addr().unwrap());
    }

    #[test]
    fn prediction_return_sinks_enforce_limit_for_live_peers_and_reap_closed_peers() {
        let sinks = PredictionReturnSinks::default();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut live_clients = Vec::with_capacity(MAX_PENDING_PREDICTION_RETURN_SINKS);

        for request_id in 0..MAX_PENDING_PREDICTION_RETURN_SINKS as u64 {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            sinks
                .insert_opened_sink(
                    prediction_return_open_message(request_id, request_id + 1),
                    server,
                )
                .unwrap();
            live_clients.push(client);
        }

        let extra_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let error = sinks
            .insert_opened_sink(prediction_return_open_message(u64::MAX, u64::MAX), server)
            .expect_err("64 live pending sinks must still hit the cap");
        assert!(error.to_string().contains("too many pending"));
        assert_eq!(
            sinks.streams.lock().unwrap().len(),
            MAX_PENDING_PREDICTION_RETURN_SINKS
        );
        drop(extra_client);

        // Close half of the peers: mixed live + dead reaps only the closed half.
        let half = MAX_PENDING_PREDICTION_RETURN_SINKS / 2;
        for client in live_clients.drain(..half) {
            let _ = client.shutdown(Shutdown::Both);
            drop(client);
        }
        let mixed_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        sinks
            .insert_opened_sink(prediction_return_open_message(1000, 1000), server)
            .expect("reaping closed peers must admit a new sink");
        assert_eq!(
            sinks.streams.lock().unwrap().len(),
            MAX_PENDING_PREDICTION_RETURN_SINKS - half + 1
        );
        assert!(
            sinks
                .take_wait(half as u64, half as u64 + 1, Duration::from_millis(1))
                .unwrap()
                .is_some(),
            "live pending sinks must survive sweeping closed peers"
        );
        drop(mixed_client);

        // Close all remaining peers and verify 64 closed sinks are all reaped on the 65th open.
        for client in live_clients.drain(..) {
            let _ = client.shutdown(Shutdown::Both);
            drop(client);
        }
        let sinks = PredictionReturnSinks::default();
        for request_id in 0..MAX_PENDING_PREDICTION_RETURN_SINKS as u64 {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            sinks
                .insert_opened_sink(
                    prediction_return_open_message(request_id, request_id + 1),
                    server,
                )
                .unwrap();
            let _ = client.shutdown(Shutdown::Both);
            drop(client);
        }
        let sixty_fifth = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        sinks
            .insert_opened_sink(prediction_return_open_message(9999, 9999), server)
            .expect("64 peer-closed sinks must be reaped when the 65th opens");
        assert_eq!(sinks.streams.lock().unwrap().len(), 1);
        drop(sixty_fifth);
    }

    #[test]
    fn prediction_return_sinks_remove_session_drops_only_matching_session() {
        let sinks = PredictionReturnSinks::default();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client_a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server_a, _) = listener.accept().unwrap();
        let client_b = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server_b, _) = listener.accept().unwrap();

        sinks
            .insert_opened_sink(prediction_return_open_message(41, 43), server_a)
            .unwrap();
        sinks
            .insert_opened_sink(prediction_return_open_message(42, 44), server_b)
            .unwrap();
        sinks.remove_session(43);

        assert!(
            sinks
                .take_wait(41, 43, Duration::from_millis(1))
                .unwrap()
                .is_none()
        );
        assert!(
            sinks
                .take_wait(42, 44, Duration::from_millis(1))
                .unwrap()
                .is_some()
        );
        drop((client_a, client_b));
    }

    #[test]
    fn speculative_stream_closed_before_first_reply_allows_reverse_fallback() {
        let hub = Arc::new(PredictionReturnHub::default());
        let request_id = 51;
        let session_id = 53;
        let receiver = hub.register(request_id, session_id).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let speculative_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (speculative_server, _) = listener.accept().unwrap();
        receiver.attach_opened_stream(speculative_client);

        // Simulate intermediate stage or full sink table rejecting the open.
        let _ = speculative_server.shutdown(Shutdown::Both);
        drop(speculative_server);

        assert!(
            receiver
                .recv_expected_timeout(WireReplyKind::PredictedToken, Duration::from_millis(50))
                .expect("closing an unused speculative stream must not poison the receiver")
                .is_none()
        );

        let reverse_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (reverse_server, _) = listener.accept().unwrap();
        let reverse_hub = hub.clone();
        let reverse_reader = thread::spawn(move || {
            reverse_hub
                .handle_return_connection(
                    prediction_return_open_message(request_id, session_id),
                    reverse_server,
                )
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
        send_direct_prediction_return(
            &mut FrameStream::unobserved(reverse_client.try_clone().unwrap()),
            expected.clone(),
        )
        .unwrap();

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
        let hub = Arc::new(PredictionReturnHub::default());
        let request_id = 61;
        let session_id = 63;
        let receiver = hub.register(request_id, session_id).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let speculative_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (speculative_server, _) = listener.accept().unwrap();
        receiver.attach_opened_stream(speculative_client);

        send_direct_prediction_return(
            &mut FrameStream::unobserved(speculative_server.try_clone().unwrap()),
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
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(81, 83).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let open = prediction_return_open_message(81, 83);
        let (done_tx, done_rx) = mpsc::channel();
        let reader = {
            let hub = hub.clone();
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
        assert!(hub.register(84, 85).is_err());

        let extra_client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (extra_server, _) = listener.accept().unwrap();
        assert!(
            hub.handle_return_connection(prediction_return_open_message(84, 85), extra_server)
                .is_err()
        );
        assert!(!receiver.attach_opened_stream(extra_client));
        drop(client);
    }

    #[test]
    fn dropping_listener_cancels_idle_connections_promptly() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let listener = PredictionReturnListener::start(addr).unwrap();
        let hub = listener.hub();
        let _receiver = hub.register(91, 93).unwrap();

        let mut pre_open_peer = TcpStream::connect(addr).unwrap();
        recv_ready(&mut pre_open_peer).unwrap();

        let mut active_peer = TcpStream::connect(addr).unwrap();
        recv_ready(&mut active_peer).unwrap();
        write_stage_message(&mut active_peer, &prediction_return_open_message(91, 93)).unwrap();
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
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(101, 103).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        receiver.attach_opened_stream(client);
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
        let idle_hub = Arc::new(PredictionReturnHub::default());
        idle_hub.shutdown();
        assert!(idle_hub.is_shutdown());
        let late_watch = idle_hub.subscribe_shutdown();
        assert!(
            late_watch.is_requested(),
            "shutdown with zero subscribers must remain observable for later subscribers"
        );
        let (_attach_tx, attach_rx) = tokio_mpsc::unbounded_channel();
        let late_reactor =
            spawn_reactor_thread(None, Arc::downgrade(&idle_hub), late_watch, attach_rx).unwrap();
        let (late_done_tx, late_done_rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let _ = late_reactor.join();
            let _ = late_done_tx.send(());
        });
        late_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("reactor subscribed after zero-subscriber shutdown must exit immediately");

        for _ in 0..8 {
            let hub = Arc::new(PredictionReturnHub::default());
            let receiver = hub.register(111, 113).unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (_server, _) = listener.accept().unwrap();

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let shutdown_hub = hub.clone();
            let shutdown_barrier = barrier.clone();
            let (done_tx, done_rx) = mpsc::sync_channel(1);
            let shutdown_thread = thread::spawn(move || {
                shutdown_barrier.wait();
                shutdown_hub.shutdown();
                let _ = done_tx.send(());
            });

            barrier.wait();
            receiver.attach_opened_stream(client);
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
        let hub = Arc::new(PredictionReturnHub::default());
        let receiver = hub.register(121, 123).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        assert!(receiver.attach_opened_stream(client));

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
}
