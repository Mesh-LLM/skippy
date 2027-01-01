//! Exercise the real worker and its acknowledgment socket without a model.

use super::*;
use crate::runtime_state::RuntimeState;
use crate::stage_session::{StageAttempt, StageSession, StageSessions, StageUsage};
use crate::telemetry::TelemetryLevel;
use skippy_protocol::binary::{StageStateHeader, WireReplyKind, recv_reply};
use std::io::Read;

struct Admitted(Arc<StageSession>);

impl StageSessions for Admitted {
    fn session(&self, attempt: StageAttempt) -> Result<Arc<StageSession>> {
        assert_eq!((attempt.request_id, attempt.session_id), (11, 13));
        Ok(self.0.clone())
    }
}

#[test]
fn denied_work_and_failed_input_return_the_lane_without_ack_or_charge() -> Result<()> {
    let config = StageConfig {
        stage_index: 1,
        layer_start: 1,
        layer_end: 2,
        ctx_size: 512,
        lane_count: 1,
        ..StageConfig::default()
    };
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let runtime = RuntimeState::new_modelless_with_capacity_for_test(1, config.ctx_size);
    let scheduler = IterationScheduler::new(
        Arc::new(Mutex::new(runtime)),
        &config,
        1,
        true,
        None,
        telemetry.clone(),
    )?;
    let ownership = Arc::new(ConnectionSessionOwnership::with_capacity(1));
    let listener = TcpListener::bind("127.0.0.1:0")?;
    // An intentionally truncated activation guarantees that even when
    // granted a position the worker will stop before touching a model.
    for (kind, limit, count) in [
        (WireMessageKind::PrefillEmbd, Some(0), 1),
        (WireMessageKind::DecodeEmbd, Some(0), 1),
        (WireMessageKind::VerifyWindow, Some(0), 1),
        (WireMessageKind::PrefillReadout, Some(0), 1),
        (WireMessageKind::PrefillEmbd, Some(1), 2),
        (WireMessageKind::PrefillEmbd, Some(1), 1),
        (WireMessageKind::PrefillEmbd, None, 1),
    ] {
        let admitted = limit.map(|limit| Admitted(Arc::new(StageSession::new(limit))));
        let mut message = StageWireMessage::stop_with_identity(11, 13);
        message.kind = kind;
        message.state = StageStateHeader::new(kind);
        message.token_count = count;
        message.tokens = vec![1; count as usize];
        message.activation = vec![0];
        let mut peer = TcpStream::connect(listener.local_addr()?)?;
        peer.set_read_timeout(Some(Duration::from_secs(2)))?;
        let (mut upstream, _) = listener.accept()?;
        let (sinks, _sink_drive) = PredictionReturnSinks::channel_for_test();
        let error = handle_binary_connection(
            &config,
            admitted
                .as_ref()
                .map(|registry| registry as &dyn StageSessions),
            None,
            &scheduler,
            None,
            &telemetry,
            &mut upstream,
            None,
            1,
            0,
            1,
            None,
            false,
            WireCondition::new(0.0, None)?,
            1,
            false,
            None,
            crate::binary_transport::direct_return::StageReturnEgress::for_stage(
                &config,
                Some(&sinks),
            ),
            ownership.clone(),
            Arc::default(),
            message,
        )
        .expect_err("worker must reject the frame");
        let expected = if limit == Some(0) {
            "stage session is awaiting authorization"
        } else if count == 2 {
            "stage work limit exceeded"
        } else {
            "decode wire activation frame"
        };
        assert!(error.to_string().contains(expected), "{kind:?}: {error:#}");
        if let Some(admitted) = admitted {
            assert_eq!(admitted.0.usage(), StageUsage::default());
        } else {
            // Standalone workers retain the usual early prefill acknowledgment.
            assert_eq!(recv_reply(&mut peer)?.kind, WireReplyKind::Ack);
        }
        assert_eq!(peer.read(&mut [0])?, 0);
        drop(ownership.claim("13", u64::MAX)?);
    }
    Ok(())
}

#[test]
fn lane_drop_teardown_releases_unclaimed_pending_sinks_without_stop() -> Result<()> {
    let config = StageConfig {
        stage_index: 1,
        layer_start: 1,
        layer_end: 2,
        ctx_size: 512,
        lane_count: 1,
        ..StageConfig::default()
    };
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    let runtime = RuntimeState::new_modelless_with_capacity_for_test(1, config.ctx_size);
    let scheduler = IterationScheduler::new(
        Arc::new(Mutex::new(runtime)),
        &config,
        1,
        true,
        None,
        telemetry.clone(),
    )?;
    let ownership = Arc::new(ConnectionSessionOwnership::with_capacity(1));
    let (sinks, _sink_drive) = PredictionReturnSinks::channel_for_test();
    let listener = TcpListener::bind("127.0.0.1:0")?;

    let sink_client_13 = TcpStream::connect(listener.local_addr()?)?;
    let (sink_server_13, _) = listener.accept()?;
    let mut open_13 = StageWireMessage::stop_with_identity(11, 13);
    open_13.kind = WireMessageKind::PredictionReturnOpen;
    open_13.state = StageStateHeader::new(open_13.kind);
    sinks.insert_opened_sink(open_13, sink_server_13)?;

    let sink_client_99 = TcpStream::connect(listener.local_addr()?)?;
    let (sink_server_99, _) = listener.accept()?;
    let mut open_99 = StageWireMessage::stop_with_identity(21, 99);
    open_99.kind = WireMessageKind::PredictionReturnOpen;
    open_99.state = StageStateHeader::new(open_99.kind);
    sinks.insert_opened_sink(open_99, sink_server_99)?;

    let mut message = StageWireMessage::stop_with_identity(11, 13);
    message.kind = WireMessageKind::PrefillEmbd;
    message.state = StageStateHeader::new(message.kind);
    message.token_count = 1;
    message.tokens = vec![1];
    message.activation = vec![0];

    let _peer = TcpStream::connect(listener.local_addr()?)?;
    let (mut upstream, _) = listener.accept()?;
    let _ = handle_binary_connection(
        &config,
        None,
        None,
        &scheduler,
        None,
        &telemetry,
        &mut upstream,
        None,
        1,
        0,
        1,
        None,
        false,
        WireCondition::new(0.0, None)?,
        1,
        false,
        None,
        crate::binary_transport::direct_return::StageReturnEgress::for_stage(&config, Some(&sinks)),
        ownership,
        Arc::default(),
        message,
    )
    .expect_err("truncated activation must fail the connection before Stop");

    assert!(
        sinks
            .take_wait(
                crate::binary_transport::PredictionReturnKey::new(
                    crate::binary_transport::RequestId::new(11),
                    crate::binary_transport::WireSessionId::new(13),
                ),
                Duration::from_millis(1),
            )?
            .is_none(),
        "lane drop teardown must remove unclaimed pending sinks for tracked session 13"
    );
    assert!(
        sinks
            .take_wait(
                crate::binary_transport::PredictionReturnKey::new(
                    crate::binary_transport::RequestId::new(21),
                    crate::binary_transport::WireSessionId::new(99),
                ),
                Duration::from_millis(1),
            )?
            .is_some(),
        "lane drop teardown must preserve other sessions' pending sinks"
    );
    drop((sink_client_13, sink_client_99));
    Ok(())
}
