use crate::binary_transport::direct_return;
use crate::binary_transport::direct_return::{
    PredictionReturnKey, PredictionReturnSinks, SessionReturnChannels,
};
use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use skippy_protocol::StageConfig;
use skippy_protocol::StageTopology;
use skippy_protocol::binary::StageReply;
use skippy_protocol::binary::StageReplyStats;
use skippy_protocol::binary::StageReplyWindow;
use skippy_protocol::binary::StageWireMessage;
use skippy_protocol::binary::WireMessageKind;
use skippy_protocol::binary::WireReplyKind;
use skippy_protocol::binary::recv_reply;
use skippy_protocol::binary::send_reply_message;
use std::net::TcpStream;
use std::time::Duration;

/// How long a final stage waits for the prediction return stream that stage 0
/// opened. It comes on another connection than the message that announces it.
const UPSTREAM_OPENED_SINK_WAIT: Duration = Duration::from_millis(250);

pub(super) fn drain_deferred_prefill_replies(
    downstream: Option<&mut TcpStream>,
    pending_prefill_replies: &mut usize,
    pending_reply_stats: &mut StageReplyStats,
) -> Result<()> {
    let Some(downstream) = downstream else {
        return Ok(());
    };
    while *pending_prefill_replies > 0 {
        let reply =
            recv_reply(&mut *downstream).context("drain deferred downstream prefill ACK")?;
        if reply.kind != WireReplyKind::Ack {
            bail!("expected deferred downstream ACK");
        }
        pending_reply_stats.merge(reply.stats);
        *pending_prefill_replies -= 1;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "prediction return stream setup threads topology, timeouts, and channel registries"
)]
pub(in crate::binary_transport) fn configure_prediction_return_stream(
    config: &StageConfig,
    topology: Option<&StageTopology>,
    message: &StageWireMessage,
    downstream_connect_timeout_secs: u64,
    prediction_return_sinks: &PredictionReturnSinks,
    return_channels: &mut SessionReturnChannels<'_>,
) {
    let (request_id, session_id) = (message.request_id, message.session_id);
    let key = PredictionReturnKey::new(request_id, session_id);
    if return_channels.contains(key) {
        return;
    }
    // Stage 0's speculative upstream open only targets its direct downstream
    // (stage 1); later final stages dial back directly.
    if config.stage_index == 1
        && let Some(stream) = take_prediction_return_sink(
            prediction_return_sinks,
            request_id,
            session_id,
            upstream_opened_sink_wait(message),
        )
    {
        return_channels.insert(key, stream);
        return;
    }

    match direct_return::open_prediction_return_stream(
        config,
        topology,
        request_id,
        session_id,
        downstream_connect_timeout_secs,
    ) {
        Ok(stream) => {
            return_channels.insert(key, stream);
        }
        Err(error) => {
            tracing::warn!(
                "direct prediction return unavailable; falling back to upstream reply: {error:#}"
            );
        }
    }
}

/// Stage 0 opens the stream only for native MTP and n-gram pipelining, and says
/// so. Any other request would spend the whole wait before its first token. An
/// older stage 0 doesn't say, so its stream may still come.
fn upstream_opened_sink_wait(message: &StageWireMessage) -> Duration {
    if message.state.prediction_return_opened() == Some(false) {
        Duration::ZERO
    } else {
        UPSTREAM_OPENED_SINK_WAIT
    }
}

fn take_prediction_return_sink(
    sinks: &PredictionReturnSinks,
    request_id: u64,
    session_id: u64,
    wait: Duration,
) -> Option<TcpStream> {
    match sinks.take_wait(request_id, session_id, wait) {
        Ok(Some(stream)) => {
            tracing::debug!("direct prediction return using upstream-opened sink");
            Some(stream)
        }
        Ok(None) => None,
        Err(error) => {
            tracing::warn!("direct prediction return sink lookup failed: {error:#}");
            None
        }
    }
}

pub(super) fn send_stage_reply(stream: &mut TcpStream, reply: StageReply) -> Result<()> {
    send_reply_message(stream, &reply).context("send stage reply")
}

pub(super) fn reply_window_for_message(
    message: &skippy_protocol::binary::StageWireMessage,
) -> StageReplyWindow {
    if message.kind == skippy_protocol::binary::WireMessageKind::VerifyWindow {
        StageReplyWindow {
            window_id: message.state.seq_id,
            draft_follows: false,
        }
    } else {
        Default::default()
    }
}

/// Normalizes a downstream `TryRestorePrefill` reply before its stats are
/// merged upstream. A stage without cache integration returns neutral stats;
/// after an upstream stage restored successfully, that neutral response means
/// the chain is incomplete and must be reported as a miss.
pub(super) fn normalize_downstream_prefix_restore_reply(
    kind: WireMessageKind,
    stats: &mut StageReplyStats,
) -> bool {
    if kind != WireMessageKind::TryRestorePrefill {
        return false;
    }
    let missed =
        stats.kv_lookup_misses > 0 || stats.kv_lookup_errors > 0 || stats.kv_lookup_hits == 0;
    if missed
        && stats.kv_lookup_hits == 0
        && stats.kv_lookup_misses == 0
        && stats.kv_lookup_errors == 0
    {
        stats.kv_lookup_misses = 1;
    }
    missed
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::binary::{StageStateHeader, StageWireMessage, WireMessageKind};
    use std::net::TcpListener;

    #[test]
    fn a_final_stage_waits_unless_stage_0_says_that_it_opened_no_return_stream() {
        let mut message = StageWireMessage::configure_generation(11, 13, 3, None, None);
        // An older stage 0 says nothing.
        assert_eq!(message.state.prediction_return_opened(), None);
        assert_eq!(
            upstream_opened_sink_wait(&message),
            UPSTREAM_OPENED_SINK_WAIT
        );

        for (opened, wait) in [
            (true, UPSTREAM_OPENED_SINK_WAIT),
            (false, Duration::ZERO),
            (true, UPSTREAM_OPENED_SINK_WAIT),
        ] {
            message.state.set_prediction_return_opened(opened);
            assert_eq!(message.state.prediction_return_opened(), Some(opened));
            assert_eq!(upstream_opened_sink_wait(&message), wait);
        }
    }

    #[test]
    fn a_return_stream_is_taken_when_it_comes_and_left_alone_when_there_is_none() {
        let sinks = PredictionReturnSinks::default();
        assert!(take_prediction_return_sink(&sinks, 11, 13, Duration::ZERO).is_none());

        let mut open = StageWireMessage::configure_generation(11, 13, 3, None, None);
        open.kind = WireMessageKind::PredictionReturnOpen;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let taken = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                sinks.insert_opened_sink(open, stream).unwrap();
            });
            take_prediction_return_sink(&sinks, 11, 13, Duration::from_secs(30))
        });
        assert!(taken.is_some());
    }

    /// Verification replies report the coordinator's window identity.
    #[test]
    fn verify_window_reply_reports_only_the_coordinator_window_id() {
        let kind = WireMessageKind::VerifyWindow;
        let mut state = StageStateHeader::new(kind);
        state.seq_id = 42;
        let message = StageWireMessage {
            kind,
            pos_start: 0,
            token_count: 3,
            state,
            request_id: 11,
            session_id: 13,
            sampling: None,
            chat_sampling_metadata: None,
            tokens: vec![10, 11, 12],
            positions: Vec::new(),
            activation: Vec::new(),
            readout_tokens: Vec::new(),
            raw_bytes: Vec::new(),
            trace_context: None,
        };

        let reply = reply_window_for_message(&message);

        assert_eq!(reply.window_id, 42);
    }

    #[test]
    fn neutral_terminal_restore_reply_becomes_a_chain_miss() {
        let mut stats = StageReplyStats::default();

        let missed = normalize_downstream_prefix_restore_reply(
            WireMessageKind::TryRestorePrefill,
            &mut stats,
        );

        assert!(missed);
        assert_eq!(stats.kv_lookup_misses, 1);
    }

    #[test]
    fn downstream_restore_hit_remains_a_hit() {
        let mut stats = StageReplyStats {
            kv_lookup_hits: 1,
            ..StageReplyStats::default()
        };

        let missed = normalize_downstream_prefix_restore_reply(
            WireMessageKind::TryRestorePrefill,
            &mut stats,
        );

        assert!(!missed);
        assert_eq!(stats.kv_lookup_hits, 1);
        assert_eq!(stats.kv_lookup_misses, 0);
    }

    #[test]
    fn final_stage_beyond_stage_one_skips_upstream_sink_wait() {
        let config = StageConfig {
            stage_index: 2,
            ..StageConfig::default()
        };
        let sinks = PredictionReturnSinks::default();
        let mut return_channels = SessionReturnChannels::new(Some(&sinks));
        let mut message = StageWireMessage::configure_generation(11, 13, 3, None, None);
        message.state.set_prediction_return_opened(true);
        let started = std::time::Instant::now();

        configure_prediction_return_stream(
            &config,
            None,
            &message,
            1,
            &sinks,
            &mut return_channels,
        );

        assert!(
            started.elapsed() < Duration::from_millis(100),
            "stage_index >= 2 must skip the 250 ms take_wait"
        );
        assert!(!return_channels.contains(PredictionReturnKey::new(11, 13)));
    }
}
