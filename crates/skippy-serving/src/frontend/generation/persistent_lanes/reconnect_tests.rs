use super::*;
use crate::frontend::InferenceCacheHints;
use skippy_protocol::binary::{
    StageWireMessage, read_stage_message, send_ready, write_stage_message,
};
use std::{io::Read, net::TcpListener, sync::mpsc, thread};

/// A downstream that accepts the pool's first lane, then accepts the
/// replacement but never says it is ready, like a stage that is gone behind a
/// relay that still accepts.
#[test]
fn background_replacement_does_not_hold_the_caller() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let config = StageConfig {
        bind_addr: "127.0.0.1:0".into(),
        downstream: Some(skippy_protocol::PeerConfig {
            persistent_lane_marker: true,
            stage_id: "stage-1".into(),
            stage_index: 1,
            endpoint: listener.local_addr().unwrap().to_string(),
        }),
        ..StageConfig::default()
    };
    let (replacement_seen, replacement_accepted) = mpsc::sync_channel(1);
    let server = thread::spawn(move || {
        let (mut first, _) = listener.accept().unwrap();
        send_ready(&mut first).unwrap();
        let (silent, _) = listener.accept().unwrap();
        replacement_seen.send(()).unwrap();
        // Hold both open past the replacement's ready timeout.
        thread::sleep(LANE_STEADY_CONNECT_TIMEOUT + Duration::from_secs(1));
        drop((first, silent));
    });
    let telemetry = Telemetry::new(
        None,
        0,
        config.clone(),
        crate::telemetry::TelemetryLevel::Off,
    );
    let pool = Arc::new(
        PersistentStageLanePool::new(&config, 1, 2, telemetry)
            .unwrap()
            .unwrap(),
    );
    let retired = pool.lanes.lock().unwrap().pop().unwrap();

    let started = std::time::Instant::now();
    pool.replace_lane_in_background(retired);
    let returned_after = started.elapsed();

    assert!(
        returned_after < Duration::from_secs(1),
        "replacing a lane held the caller for {returned_after:?}"
    );
    // The replacement really was attempted, on another thread.
    replacement_accepted
        .recv_timeout(Duration::from_secs(5))
        .expect("the background replacement never connected");
    server.join().unwrap();
}

#[test]
fn checkout_replaces_a_remotely_closed_pooled_lane() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let config = StageConfig {
        bind_addr: "127.0.0.1:0".into(),
        downstream: Some(skippy_protocol::PeerConfig {
            persistent_lane_marker: true,
            stage_id: "stage-1".into(),
            stage_index: 1,
            endpoint: listener.local_addr().unwrap().to_string(),
        }),
        ..StageConfig::default()
    };
    let (closed, closure) = mpsc::sync_channel(1);
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        send_ready(&mut stream).unwrap();
        let mut marker = [0; 4];
        stream.read_exact(&mut marker).unwrap();
        assert_eq!(&marker, b"SPLN");
        drop(stream);
        closed.send(()).unwrap();

        let (mut replacement, _) = listener.accept().unwrap();
        replacement
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        send_ready(&mut replacement).unwrap();
        replacement.read_exact(&mut marker).unwrap();
        assert_eq!(&marker, b"SPLN");
        read_stage_message(&mut replacement, 0).unwrap()
    });
    let telemetry = Telemetry::new(
        None,
        0,
        config.clone(),
        crate::telemetry::TelemetryLevel::Off,
    );
    let pool = PersistentStageLanePool::new(&config, 1, 2, telemetry)
        .unwrap()
        .unwrap();
    closure.recv_timeout(Duration::from_secs(2)).unwrap();
    // Observe FIN on a clone without consuming data or removing the pooled lane.
    let (old_serial, old_slot, socket) = {
        let lanes = pool.lanes.lock().unwrap();
        (
            lanes[0].serial(),
            lanes[0].slot(),
            lanes[0].stream.try_clone().unwrap(),
        )
    };
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_eq!(socket.peek(&mut [0]).unwrap(), 0);

    let ids =
        InferenceGenerationIds::new_with_trust(InferenceCacheHints::default(), None, false, None);
    let mut replacement = pool.checkout(&ids).unwrap();
    assert_ne!(replacement.serial(), old_serial);
    assert_eq!(replacement.slot(), old_slot);
    write_stage_message(
        &mut replacement.stream,
        &StageWireMessage::stop_with_identity(23, 29),
    )
    .unwrap();
    let decoded = server.join().unwrap();
    assert_eq!((decoded.request_id, decoded.session_id), (23, 29));
}

#[test]
fn two_thousand_lane_replacements_conserve_slots_and_hub_high_water() {
    use std::sync::atomic::{AtomicBool, Ordering};

    const CAPACITY: usize = 2;
    const REPLACEMENTS: usize = 2_000;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let config = StageConfig {
        bind_addr: "127.0.0.1:0".into(),
        downstream: Some(skippy_protocol::PeerConfig {
            persistent_lane_marker: false,
            stage_id: "stage-1".into(),
            stage_index: 1,
            endpoint: addr.to_string(),
        }),
        ..StageConfig::default()
    };
    let stop_server = Arc::new(AtomicBool::new(false));
    let server_stop = Arc::clone(&stop_server);
    let server = thread::spawn(move || {
        while !server_stop.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if server_stop.load(Ordering::Acquire) {
                break;
            }
            let _ = send_ready(&mut stream);
            let _ = stream.shutdown(std::net::Shutdown::Write);
        }
    });
    let telemetry = Telemetry::new(
        None,
        0,
        config.clone(),
        crate::telemetry::TelemetryLevel::Off,
    );
    let pool = PersistentStageLanePool::new(&config, CAPACITY, 2, telemetry)
        .unwrap()
        .unwrap();
    let return_listener =
        crate::binary_transport::PredictionReturnListener::start_unlistening().unwrap();
    let hub = return_listener.hub();
    let ids =
        InferenceGenerationIds::new_with_trust(InferenceCacheHints::default(), None, false, None);

    let mut held_lane = pool.checkout(&ids).unwrap();
    let (held_scope, _) = held_lane.split_mut();
    let held_slot = held_scope
        .slot()
        .expect("pooled held lane must carry a slot");
    assert!(held_slot.index() < CAPACITY);
    let _held_rx = hub
        .register_with_slot(
            crate::binary_transport::PredictionReturnKey::new(
                crate::binary_transport::RequestId::new(1),
                crate::binary_transport::WireSessionId::new(1),
            ),
            held_scope.slot(),
        )
        .unwrap();

    let mut last_serial = held_lane.serial().get();
    for step in 0..REPLACEMENTS {
        let mut lane = pool.checkout(&ids).unwrap();
        let serial = lane.serial().get();
        assert!(serial > last_serial || step == 0);
        last_serial = last_serial.max(serial);

        let (scope, _) = lane.split_mut();
        let slot = scope
            .slot()
            .expect("pooled lane must retain a bounded slot");
        assert!(
            slot.index() < CAPACITY,
            "slot {} exceeded pool capacity {CAPACITY} at step {step}",
            slot.index()
        );
        assert_ne!(slot, held_slot);
        let req_id = (step as u64) + 10;
        let rx = hub
            .register_with_slot(
                crate::binary_transport::PredictionReturnKey::new(
                    crate::binary_transport::RequestId::new(req_id),
                    crate::binary_transport::WireSessionId::new(req_id),
                ),
                scope.slot(),
            )
            .unwrap();
        assert!(
            hub.high_water_for_test() <= CAPACITY,
            "hub high_water {} exceeded pool capacity {CAPACITY} at step {step}",
            hub.high_water_for_test()
        );
        drop(rx);
        if step % 2 == 0 {
            pool.replace_lane(lane);
        } else {
            // Wait for the server's FIN to arrive before returning the lane so
            // the next `checkout` deterministically takes the dead-pooled-lane
            // reconnect path instead of racing with `WouldBlock`.
            let prev_timeout = lane.stream.read_timeout().unwrap();
            lane.stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert_eq!(lane.stream.peek(&mut [0]).unwrap(), 0);
            lane.stream.set_read_timeout(prev_timeout).unwrap();
            pool.return_lane(lane);
        }
    }
    assert!(last_serial >= REPLACEMENTS as u64);
    assert!(hub.high_water_for_test() <= CAPACITY);
    drop(_held_rx);
    pool.return_lane(held_lane);
    stop_server.store(true, Ordering::Release);
    let _ = TcpStream::connect(addr);
    server.join().unwrap();
}

#[test]
fn overflow_lanes_are_hintless_and_dropped_on_return_and_replace() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const CAPACITY: usize = 1;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let config = StageConfig {
        bind_addr: "127.0.0.1:0".into(),
        downstream: Some(skippy_protocol::PeerConfig {
            persistent_lane_marker: false,
            stage_id: "stage-1".into(),
            stage_index: 1,
            endpoint: addr.to_string(),
        }),
        ..StageConfig::default()
    };
    let stop_server = Arc::new(AtomicBool::new(false));
    let accepts = Arc::new(AtomicUsize::new(0));
    let server_stop = Arc::clone(&stop_server);
    let server_accepts = Arc::clone(&accepts);
    let server = thread::spawn(move || {
        let mut live_streams = Vec::new();
        while !server_stop.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if server_stop.load(Ordering::Acquire) {
                break;
            }
            server_accepts.fetch_add(1, Ordering::AcqRel);
            let _ = send_ready(&mut stream);
            live_streams.push(stream);
        }
    });
    let telemetry = Telemetry::new(
        None,
        0,
        config.clone(),
        crate::telemetry::TelemetryLevel::Off,
    );
    let pool = PersistentStageLanePool::new(&config, CAPACITY, 2, telemetry)
        .unwrap()
        .unwrap();
    let return_listener =
        crate::binary_transport::PredictionReturnListener::start_unlistening().unwrap();
    let hub = return_listener.hub();
    let ids =
        InferenceGenerationIds::new_with_trust(InferenceCacheHints::default(), None, false, None);

    let mut pooled = pool.checkout(&ids).unwrap();
    assert_eq!(pooled.slot(), Some(LaneSlot::new(0)));
    let (pooled_scope, _) = pooled.split_mut();
    let pooled_rx = hub
        .register_with_slot(
            crate::binary_transport::PredictionReturnKey::new(
                crate::binary_transport::RequestId::new(1),
                crate::binary_transport::WireSessionId::new(1),
            ),
            pooled_scope.slot(),
        )
        .unwrap();
    assert_eq!(hub.high_water_for_test(), 1);

    let mut overflow_return = pool.checkout(&ids).unwrap();
    assert_eq!(overflow_return.slot(), None);
    let (overflow_scope, _) = overflow_return.split_mut();
    let overflow_rx = hub
        .register_with_slot(
            crate::binary_transport::PredictionReturnKey::new(
                crate::binary_transport::RequestId::new(2),
                crate::binary_transport::WireSessionId::new(2),
            ),
            overflow_scope.slot(),
        )
        .unwrap();
    assert_eq!(hub.high_water_for_test(), 2);
    drop(overflow_rx);
    pool.return_lane(overflow_return);
    assert_eq!(
        pool.lanes.lock().unwrap().len(),
        0,
        "returning an overflow lane must not push it into the bounded pool"
    );

    let accepts_before_replace = accepts.load(Ordering::Acquire);
    let overflow_replace = pool.checkout(&ids).unwrap();
    assert_eq!(overflow_replace.slot(), None);
    let accepts_after_checkout = accepts.load(Ordering::Acquire);
    assert_eq!(accepts_after_checkout, accepts_before_replace + 1);
    pool.replace_lane(overflow_replace);
    assert_eq!(
        accepts.load(Ordering::Acquire),
        accepts_after_checkout,
        "replacing an overflow lane must not dial a pooled replacement"
    );
    assert_eq!(pool.lanes.lock().unwrap().len(), 0);

    drop(pooled_rx);
    pool.return_lane(pooled);
    assert_eq!(pool.lanes.lock().unwrap().len(), CAPACITY);
    assert_eq!(hub.high_water_for_test(), 0);

    stop_server.store(true, Ordering::Release);
    let _ = TcpStream::connect(addr);
    server.join().unwrap();
}
