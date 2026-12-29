#![forbid(unsafe_code)]

use std::{
    future::Future,
    io,
    net::{IpAddr, SocketAddr, TcpStream},
    pin::Pin,
    sync::Arc,
    time::Duration,
};

use crossbeam_queue::ArrayQueue;
use skippy_protocol::StageConfig;
use tokio::{
    net::{TcpSocket, lookup_host},
    sync::Notify,
    time::Instant,
};

use super::{
    socket::{
        SourceBindMode, bind_socket_to_source_interface, downstream_source_ip,
        select_downstream_address,
    },
    stage_drive::{ActiveDrive, RetryBackoff},
};

const WARM_DOWNSTREAM_RETRY_SLEEP: Duration = Duration::from_millis(500);
const WARM_DOWNSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

pub(in crate::binary_transport) struct WarmDownstreamSlot {
    slot: ArrayQueue<TcpStream>,
    vacated: Notify,
}

impl WarmDownstreamSlot {
    #[must_use]
    pub(in crate::binary_transport) fn new() -> Self {
        Self {
            slot: ArrayQueue::new(1),
            vacated: Notify::new(),
        }
    }

    #[must_use]
    pub(in crate::binary_transport) fn take(&self) -> Option<TcpStream> {
        let stream = self.slot.pop()?;
        self.vacated.notify_one();
        Some(stream)
    }

    #[must_use = "unclaimed warm streams must be handled or dropped explicitly"]
    pub(in crate::binary_transport) fn store_if_empty(
        &self,
        stream: TcpStream,
    ) -> std::result::Result<(), TcpStream> {
        self.slot.push(stream)
    }

    #[must_use]
    pub(in crate::binary_transport) fn is_full(&self) -> bool {
        self.slot.is_full()
    }

    pub(in crate::binary_transport) async fn wait_until_empty(&self) {
        loop {
            let notified = self.vacated.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !self.is_full() {
                return;
            }
            notified.await;
        }
    }
}

impl Default for WarmDownstreamSlot {
    fn default() -> Self {
        Self::new()
    }
}

type ConnectFuture = Pin<Box<dyn Future<Output = io::Result<TcpStream>> + Send>>;

struct PreconnectTarget {
    stage_id: String,
    endpoint: String,
    source_ip: Option<IpAddr>,
}

#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::binary_transport) enum WarmPreconnectPolicy {
    Disabled,
    Enabled,
}

#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConnectStep {
    Yield,
    RetryBackoff,
}

enum PreconnectState {
    Parked,
    Connecting(ConnectFuture),
}

pub(super) struct PreconnectDrive {
    target: Arc<PreconnectTarget>,
    warm_downstream: Arc<WarmDownstreamSlot>,
    state: PreconnectState,
    retry_backoff: RetryBackoff,
}

impl PreconnectDrive {
    #[must_use]
    pub(super) fn new(
        policy: WarmPreconnectPolicy,
        config: &StageConfig,
        warm_downstream: Arc<WarmDownstreamSlot>,
    ) -> Option<Self> {
        if policy == WarmPreconnectPolicy::Disabled {
            return None;
        }
        let peer = config.downstream.as_ref()?;
        let source_ip = match downstream_source_ip(config) {
            Ok(source_ip) => source_ip,
            Err(error) => {
                tracing::warn!(
                    "disabling downstream warm preconnect for invalid bind_addr: stage_id={} error={error:#}",
                    config.stage_id,
                );
                return None;
            }
        };
        let endpoint = peer
            .endpoint
            .strip_prefix("tcp://")
            .unwrap_or(&peer.endpoint)
            .to_owned();
        Some(Self {
            target: Arc::new(PreconnectTarget {
                stage_id: config.stage_id.clone(),
                endpoint,
                source_ip,
            }),
            warm_downstream,
            state: PreconnectState::Parked,
            retry_backoff: RetryBackoff::new(),
        })
    }

    async fn step(&mut self) {
        loop {
            let warm_downstream = &self.warm_downstream;
            let target = &self.target;
            let state = &mut self.state;
            let outcome = self
                .retry_backoff
                .poll_or_wait(|| async {
                    loop {
                        match state {
                            PreconnectState::Parked => {
                                warm_downstream.wait_until_empty().await;
                                let target = Arc::clone(target);
                                *state = PreconnectState::Connecting(Box::pin(async move {
                                    connect_warm_downstream(
                                        &target,
                                        WARM_DOWNSTREAM_CONNECT_TIMEOUT,
                                    )
                                    .await
                                }));
                            }
                            PreconnectState::Connecting(connect_fut) => {
                                return connect_fut.as_mut().await;
                            }
                        }
                    }
                })
                .await;
            if let Some(outcome) = outcome {
                match self.finish_connect(outcome) {
                    ConnectStep::Yield => return,
                    ConnectStep::RetryBackoff => {}
                }
            }
        }
    }

    fn finish_connect(&mut self, outcome: io::Result<TcpStream>) -> ConnectStep {
        match outcome {
            Ok(stream) => {
                let local = stream.local_addr().ok();
                let remote = stream.peer_addr().ok();
                if self.warm_downstream.store_if_empty(stream).is_ok() {
                    tracing::info!(
                        "downstream warm preconnect ready: stage_id={} local={local:?} remote={remote:?}",
                        self.target.stage_id,
                    );
                }
                self.state = PreconnectState::Parked;
                ConnectStep::Yield
            }
            Err(error) => {
                tracing::warn!(
                    "downstream warm preconnect failed: stage_id={} error={error:#}",
                    self.target.stage_id,
                );
                self.state = PreconnectState::Parked;
                self.retry_backoff.arm(WARM_DOWNSTREAM_RETRY_SLEEP);
                ConnectStep::RetryBackoff
            }
        }
    }
}

impl ActiveDrive for PreconnectDrive {
    type Draining = ();

    fn step_active(&mut self) -> impl Future<Output = ()> + Send {
        self.step()
    }

    fn into_draining(self) -> Self::Draining {}
}

async fn connect_warm_downstream(
    target: &PreconnectTarget,
    timeout: Duration,
) -> io::Result<TcpStream> {
    let source_ip = target.source_ip;
    let endpoint = target.endpoint.as_str();
    let deadline = Instant::now() + timeout.max(Duration::from_millis(1));
    let downstream_addr = resolve_downstream_endpoint_async(endpoint, source_ip, deadline).await?;
    let stream = connect_downstream_socket_async(downstream_addr, source_ip, deadline)
        .await
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "connect downstream binary stage at {endpoint} ({downstream_addr}): {error}"
                ),
            )
        })?;
    into_blocking_downstream_stream(stream)
}

async fn resolve_downstream_endpoint_async(
    endpoint: &str,
    source_ip: Option<IpAddr>,
    deadline: Instant,
) -> io::Result<SocketAddr> {
    if let Ok(addr) = endpoint.parse::<SocketAddr>() {
        return Ok(addr);
    }
    let addrs = tokio::time::timeout_at(deadline, lookup_host(endpoint))
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::TimedOut,
                "downstream endpoint resolution timed out",
            )
        })?
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("resolve downstream binary stage endpoint {endpoint}: {error}"),
            )
        })?;
    select_downstream_address(addrs, source_ip).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::AddrNotAvailable,
            format!("downstream binary stage endpoint resolved no addresses: {endpoint}"),
        )
    })
}

async fn connect_downstream_socket_async(
    downstream_addr: SocketAddr,
    source_ip: Option<IpAddr>,
    deadline: Instant,
) -> io::Result<tokio::net::TcpStream> {
    let mut errors = Vec::new();
    match connect_route_selected_async(downstream_addr, source_ip, deadline).await {
        Ok(stream) => return Ok(stream),
        Err(error) => {
            tracing::debug!(
                "downstream connect retry: source={source_ip:?} remote={downstream_addr} mode=route-selected error={error}"
            );
            errors.push(format!("route-selected failed: {error}"));
        }
    }

    if let Some(source_ip) = source_ip {
        for bind_mode in [SourceBindMode::BindInterface, SourceBindMode::RouteSelected] {
            let mode = bind_mode.label();
            if Instant::now() >= deadline {
                errors.push(format!("{mode} not tried: deadline reached"));
                return Err(io::Error::new(io::ErrorKind::TimedOut, errors.join("; ")));
            }
            match connect_bound_async(downstream_addr, source_ip, deadline, bind_mode).await {
                Ok(stream) => return Ok(stream),
                Err(error) => {
                    tracing::debug!(
                        "downstream connect retry: source={source_ip:?} remote={downstream_addr} mode={mode} error={error}"
                    );
                    errors.push(format!("{mode} failed: {error}"));
                }
            }
        }
    }

    let error_msg = errors.join("; ");
    if Instant::now() >= deadline {
        Err(io::Error::new(io::ErrorKind::TimedOut, error_msg))
    } else {
        Err(io::Error::other(error_msg))
    }
}

async fn connect_route_selected_async(
    downstream_addr: SocketAddr,
    source_ip: Option<IpAddr>,
    deadline: Instant,
) -> io::Result<tokio::net::TcpStream> {
    let socket = match downstream_addr {
        SocketAddr::V4(_) => TcpSocket::new_v4()?,
        SocketAddr::V6(_) => TcpSocket::new_v6()?,
    };
    let stream = connect_socket_until(socket, downstream_addr, deadline).await?;
    if let Some(source_ip) = source_ip {
        let local_ip = stream.local_addr()?.ip();
        if local_ip != source_ip {
            return Err(io::Error::new(
                io::ErrorKind::AddrNotAvailable,
                format!("route-selected local address {local_ip} did not match {source_ip}"),
            ));
        }
    }
    tracing::debug!(
        "downstream connect succeeded: source={source_ip:?} remote={downstream_addr} mode=route-selected"
    );
    Ok(stream)
}

async fn connect_bound_async(
    downstream_addr: SocketAddr,
    source_ip: IpAddr,
    deadline: Instant,
    bind_mode: SourceBindMode,
) -> io::Result<tokio::net::TcpStream> {
    let socket = match (source_ip, downstream_addr) {
        (IpAddr::V4(_), SocketAddr::V4(_)) => TcpSocket::new_v4()?,
        (IpAddr::V6(_), SocketAddr::V6(_)) => TcpSocket::new_v6()?,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("source address {source_ip} cannot connect to {downstream_addr}"),
            ));
        }
    };
    socket.bind(SocketAddr::new(source_ip, 0))?;
    if bind_mode == SourceBindMode::BindInterface {
        bind_socket_to_source_interface(&socket, source_ip)?;
    }
    connect_socket_until(socket, downstream_addr, deadline).await
}

async fn connect_socket_until(
    socket: TcpSocket,
    downstream_addr: SocketAddr,
    deadline: Instant,
) -> io::Result<tokio::net::TcpStream> {
    if Instant::now() >= deadline {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "downstream connect deadline reached",
        ));
    }
    tokio::time::timeout_at(deadline, socket.connect(downstream_addr))
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "downstream connect timed out"))?
}

fn into_blocking_downstream_stream(stream: tokio::net::TcpStream) -> io::Result<TcpStream> {
    let std_stream = stream.into_std().map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("convert preconnected downstream stream to std socket: {error}"),
        )
    })?;
    std_stream.set_nonblocking(false).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("set preconnected downstream socket blocking: {error}"),
        )
    })?;
    std_stream.set_read_timeout(None).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("clear preconnected downstream read timeout: {error}"),
        )
    })?;
    std_stream.set_write_timeout(None).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("clear preconnected downstream write timeout: {error}"),
        )
    })?;
    std_stream.set_nodelay(true).ok();
    Ok(std_stream)
}

#[cfg(test)]
mod tests {
    use super::{PreconnectDrive, PreconnectState, WarmDownstreamSlot, WarmPreconnectPolicy};
    use crate::binary_transport::{
        StickyCancel,
        stage_drive::ActiveDrive,
        stage_execution::{prefix_cache_test_config, take_ready_downstream},
    };
    use skippy_protocol::binary::{
        StageWireMessage, read_stage_message, send_ready, write_stage_message,
    };
    use socket2::{Domain, Protocol, SockAddr, Socket, Type};
    use std::{
        future::{Future, poll_fn},
        io::{Read, Write},
        net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
        pin::pin,
        sync::Arc,
        task::Poll,
        time::{Duration, Instant},
    };

    fn assert_stream_socket_options(stream: &TcpStream) {
        assert_eq!(stream.read_timeout().map_err(|err| err.kind()), Ok(None));
        assert_eq!(stream.write_timeout().map_err(|err| err.kind()), Ok(None));
        assert_eq!(stream.nodelay().map_err(|err| err.kind()), Ok(true));
    }

    fn assert_blocking_nodelay_stream(stream: &mut TcpStream, peer: &mut TcpStream) {
        assert_stream_socket_options(stream);

        let payload = [0xA5_u8, 0x5A, 0x3C, 0xC3];
        let mut received = [0_u8; 4];
        let started = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(15));
                peer.write_all(&payload).unwrap();
            });
            stream.read_exact(&mut received).unwrap();
        });
        assert!(
            started.elapsed() >= Duration::from_millis(10),
            "blocking read_exact returned before delayed peer write"
        );
        assert_eq!(received, payload);
    }

    fn stalled_listener() -> (Socket, [Socket; 2], String) {
        let listener = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap();
        listener
            .bind(&SockAddr::from(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))))
            .unwrap();
        listener.listen(1).unwrap();
        let addr = listener.local_addr().unwrap();
        let endpoint = addr.as_socket().unwrap().to_string();
        let fillers = std::array::from_fn(|_| {
            let filler = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap();
            filler.set_nonblocking(true).unwrap();
            let _ = filler.connect(&addr);
            filler
        });
        (listener, fillers, endpoint)
    }

    #[tokio::test]
    async fn warm_slot_transfers_ownership_and_drops_unclaimed_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let c1 = TcpStream::connect(addr).unwrap();
        let (s1, _) = listener.accept().unwrap();
        let c2 = TcpStream::connect(addr).unwrap();
        let (s2, _) = listener.accept().unwrap();

        let slot = Arc::new(WarmDownstreamSlot::new());
        assert!(!slot.is_full());
        assert!(slot.take().is_none());
        slot.wait_until_empty().await;

        slot.store_if_empty(s1).unwrap();
        assert!(slot.is_full());
        let rejected = slot.store_if_empty(s2).unwrap_err();
        assert_eq!(rejected.peer_addr().unwrap(), c2.local_addr().unwrap());

        let mut waiter = pin!(slot.wait_until_empty());
        assert!(
            poll_fn(|cx| Poll::Ready(waiter.as_mut().poll(cx)))
                .await
                .is_pending()
        );

        let claimed = slot.take().unwrap();
        assert_eq!(claimed.peer_addr().unwrap(), c1.local_addr().unwrap());
        assert!(!slot.is_full());
        tokio::time::timeout(Duration::from_millis(50), waiter)
            .await
            .unwrap();

        let mut drop_peer = TcpStream::connect(addr).unwrap();
        let (drop_server, _) = listener.accept().unwrap();
        drop_peer
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let drop_slot = WarmDownstreamSlot::default();
        drop_slot.store_if_empty(drop_server).unwrap();
        drop(drop_slot);
        let mut buf = [0_u8; 1];
        assert_eq!(drop_peer.read(&mut buf).unwrap(), 0);
    }

    #[tokio::test]
    async fn drive_populates_parks_while_full_and_refills_via_notify() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut config = prefix_cache_test_config();
        config.downstream.as_mut().unwrap().endpoint = listener.local_addr().unwrap().to_string();
        let slot = Arc::new(WarmDownstreamSlot::new());

        assert!(
            PreconnectDrive::new(WarmPreconnectPolicy::Disabled, &config, Arc::clone(&slot))
                .is_none()
        );
        let mut no_downstream = config.clone();
        no_downstream.downstream = None;
        assert!(
            PreconnectDrive::new(
                WarmPreconnectPolicy::Enabled,
                &no_downstream,
                Arc::clone(&slot)
            )
            .is_none()
        );

        let mut drive =
            PreconnectDrive::new(WarmPreconnectPolicy::Enabled, &config, Arc::clone(&slot))
                .expect("enabled stage with downstream builds PreconnectDrive");

        let ((), accepted) = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(drive.step_active(), listener.accept())
        })
        .await
        .unwrap();
        let (_first_peer, _) = accepted.unwrap();
        assert!(slot.is_full());

        {
            let mut parked_step = pin!(drive.step_active());
            assert!(
                poll_fn(|cx| Poll::Ready(parked_step.as_mut().poll(cx)))
                    .await
                    .is_pending()
            );
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(20), listener.accept())
                .await
                .is_err()
        );

        let started = Instant::now();
        let mut last_peer = None;
        for _ in 0..4 {
            let take_after_park = async {
                tokio::task::yield_now().await;
                let stream = slot.take().unwrap();
                assert_stream_socket_options(&stream);
            };
            let ((), (), accepted) = tokio::time::timeout(Duration::from_millis(100), async {
                tokio::join!(drive.step_active(), take_after_park, listener.accept())
            })
            .await
            .unwrap();
            let (peer, _) = accepted.unwrap();
            last_peer = Some(peer);
            assert!(slot.is_full());
        }
        let refill_elapsed = started.elapsed();
        assert!(
            refill_elapsed < Duration::from_millis(100),
            "4 Notify-driven refills took {refill_elapsed:?}, expected < 100ms without 50ms polling"
        );

        let mut taken = slot.take().unwrap();
        let mut peer = last_peer.unwrap().into_std().unwrap();
        peer.set_nonblocking(false).unwrap();
        tokio::task::spawn_blocking(move || {
            assert_blocking_nodelay_stream(&mut taken, &mut peer);
        })
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drive_preserves_inflight_connect_across_select_interruptions() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut config = prefix_cache_test_config();
        config.downstream.as_mut().unwrap().endpoint =
            format!("tcp://{}", listener.local_addr().unwrap());
        let slot = Arc::new(WarmDownstreamSlot::new());
        let mut drive =
            PreconnectDrive::new(WarmPreconnectPolicy::Enabled, &config, Arc::clone(&slot))
                .unwrap();

        let (tick_tx, mut tick_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        for _ in 0..5 {
            tick_tx.send(()).unwrap();
        }

        tokio::select! {
            biased;
            () = drive.step_active() => panic!("initial non-blocking connect should yield before reactor turn"),
            _ = tick_rx.recv() => {}
        }
        assert!(matches!(drive.state, PreconnectState::Connecting(_)));
        assert!(!slot.is_full());

        for _ in 0..4 {
            tokio::select! {
                biased;
                _ = tick_rx.recv() => {}
                () = drive.step_active() => {}
            }
            tokio::task::yield_now().await;
            assert!(matches!(drive.state, PreconnectState::Connecting(_)));
            assert!(!slot.is_full());
        }

        tokio::time::timeout(Duration::from_secs(1), drive.step_active())
            .await
            .unwrap();
        assert!(slot.is_full());
        assert!(matches!(drive.state, PreconnectState::Parked));

        let (_accepted, peer_addr) =
            tokio::time::timeout(Duration::from_millis(100), listener.accept())
                .await
                .unwrap()
                .unwrap();
        let warm = slot.take().unwrap();
        assert_eq!(warm.local_addr().unwrap(), peer_addr);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), listener.accept())
                .await
                .is_err(),
            "expected exactly one TCP connection across select! interruptions"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropping_drive_mid_connect_completes_promptly_on_current_thread() {
        let (_listener, _fillers, endpoint) = stalled_listener();
        let mut config = prefix_cache_test_config();
        config.downstream.as_mut().unwrap().endpoint = endpoint;
        let slot = Arc::new(WarmDownstreamSlot::new());
        let mut drive =
            PreconnectDrive::new(WarmPreconnectPolicy::Enabled, &config, Arc::clone(&slot))
                .unwrap();

        {
            let mut step = pin!(drive.step_active());
            assert!(
                poll_fn(|cx| Poll::Ready(step.as_mut().poll(cx)))
                    .await
                    .is_pending()
            );
        }
        assert!(matches!(drive.state, PreconnectState::Connecting(_)));
        assert!(!slot.is_full());

        let started = Instant::now();
        let () = drive.into_draining();
        let drop_elapsed = started.elapsed();

        assert!(
            drop_elapsed < Duration::from_millis(10),
            "dropping PreconnectDrive mid-connect took {drop_elapsed:?}, expected < 10ms"
        );
        tokio::task::yield_now().await;
        assert!(!slot.is_full());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn invalid_bind_addr_disables_preconnect_and_transient_errors_reuse_backoff_sleep() {
        let mut invalid_config = prefix_cache_test_config();
        invalid_config.bind_addr = "not-a-socket-addr".to_owned();
        let slot = Arc::new(WarmDownstreamSlot::new());
        assert!(
            PreconnectDrive::new(
                WarmPreconnectPolicy::Enabled,
                &invalid_config,
                Arc::clone(&slot),
            )
            .is_none(),
            "static bind_addr parse errors must disable warm preconnect rather than spin"
        );

        let mut config = prefix_cache_test_config();
        config.downstream.as_mut().unwrap().endpoint = "127.0.0.1:0".to_owned();
        let mut drive =
            PreconnectDrive::new(WarmPreconnectPolicy::Enabled, &config, Arc::clone(&slot))
                .unwrap();
        assert!(!drive.retry_backoff.is_armed());
        assert!(drive.retry_backoff.sleep_addr().is_none());

        assert_eq!(
            drive.finish_connect(Err(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "first transient failure",
            ))),
            super::ConnectStep::RetryBackoff
        );
        assert!(drive.retry_backoff.is_armed());
        let first_ptr = drive
            .retry_backoff
            .sleep_addr()
            .expect("backoff sleep allocated");

        drive.retry_backoff.fire_now_for_test();
        assert_eq!(
            drive.finish_connect(Err(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "second transient failure",
            ))),
            super::ConnectStep::RetryBackoff
        );
        assert!(drive.retry_backoff.is_armed());
        assert_eq!(drive.retry_backoff.sleep_addr(), Some(first_ptr));
    }

    #[tokio::test]
    async fn handoff_to_take_ready_downstream_yields_blocking_nodelay_stream() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut config = prefix_cache_test_config();
        config.downstream.as_mut().unwrap().endpoint = listener.local_addr().unwrap().to_string();
        let slot = Arc::new(WarmDownstreamSlot::new());
        let mut drive =
            PreconnectDrive::new(WarmPreconnectPolicy::Enabled, &config, Arc::clone(&slot))
                .unwrap();

        let ((), accepted) = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(drive.step_active(), listener.accept())
        })
        .await
        .unwrap();
        let (accepted_stream, _) = accepted.unwrap();

        let peer = std::thread::spawn(move || {
            let mut server = accepted_stream.into_std().unwrap();
            server.set_nonblocking(false).unwrap();
            send_ready(&mut server).unwrap();
            server
        });

        let stage_shutdown = StickyCancel::new();
        let shutdown = stage_shutdown.subscribe();
        let mut ready = tokio::task::spawn_blocking(move || {
            take_ready_downstream(&config, &slot, 2, &shutdown)
                .unwrap()
                .unwrap()
        })
        .await
        .unwrap();
        let mut server = peer.join().unwrap();
        let (mut ready, mut server) = tokio::task::spawn_blocking(move || {
            assert_blocking_nodelay_stream(&mut ready, &mut server);
            (ready, server)
        })
        .await
        .unwrap();

        let reader = std::thread::spawn(move || read_stage_message(&mut server, 0).unwrap());
        write_stage_message(&mut ready, &StageWireMessage::stop_with_identity(19, 23)).unwrap();
        let decoded = reader.join().unwrap();
        assert_eq!(decoded.request_id, 19);
        assert_eq!(decoded.session_id, 23);

        let () = drive.into_draining();
    }
}
