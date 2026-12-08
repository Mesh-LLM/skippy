use super::super::tests::direct_iteration;
use super::*;
use skippy_runtime::{ActivationDesc, IterationSample};

#[test]
fn canonical_batch_order_keeps_inputs_and_native_outputs_with_their_reply_owners() {
    let mut queue = VecDeque::new();
    let mut replies = Vec::new();
    for (session, marker) in [("c", 3), ("a", 1), ("b", 2)] {
        let (reply, result) = std_mpsc::sync_channel(1);
        let mut request = direct_iteration(session, 1);
        request.token_ids = vec![marker];
        request.positions = vec![marker + 10];
        request.selected_tokens = Some(vec![marker + 100]);
        request.input = Some(frame(u8::try_from(marker).unwrap()));
        request.reply = reply.into();
        queue.push_back(request);
        replies.push((marker, result));
    }

    let batch = take_direct_iteration_batch(&mut queue, 3, 3);
    assert_eq!(
        batch
            .iter()
            .map(|r| r.session_id.as_str())
            .collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
    for (request, marker) in batch.iter().zip(1..=3) {
        assert_eq!(request.token_ids, [marker]);
        assert_eq!(request.positions, [marker + 10]);
        assert_eq!(
            request.selected_tokens.as_deref(),
            Some([marker + 100].as_slice())
        );
        assert_eq!(
            request.input.as_ref().unwrap().payload,
            [u8::try_from(marker).unwrap()]
        );
    }
    let output = IterationBatchOutput {
        request_outputs: batch.iter().map(|r| r.input.clone().unwrap()).collect(),
        // Native samples need not arrive in request order.
        samples: vec![sample(2, 3), sample(0, 1), sample(1, 2)],
    };
    let timing = BatchTiming {
        wait: vec![1.0, 2.0, 3.0],
        lock_wait_ms: 4.0,
        lock_hold_ms: 5.0,
        kv_used_cells: None,
        max_context_tokens: 0,
    };
    let next_steps = send_outputs(
        batch.into_iter().map(|r| (r, None)).collect(),
        output,
        vec![vec![1.0], vec![2.0], vec![3.0]],
        &[false, false, false],
        timing,
    );
    assert!(next_steps.is_empty());

    for (marker, result) in replies {
        let outcome = result.try_recv().unwrap().unwrap();
        assert_eq!(outcome.predicted, marker);
        assert_eq!(outcome.output.payload, [u8::try_from(marker).unwrap()]);
        assert_eq!(
            outcome.log_probabilities,
            [f32::from(u8::try_from(marker).unwrap())]
        );
        assert_eq!(outcome.batch_wait_ms, f64::from(marker));
        assert_eq!(outcome.batch_size, 3);
        assert_eq!(outcome.runtime_lock_wait_ms, 4.0);
        assert_eq!(outcome.runtime_lock_hold_ms, 5.0);
    }
}

fn sample(request_index: usize, predicted_token: i32) -> IterationSample {
    IterationSample {
        request_index,
        predicted_token,
    }
}

fn frame(marker: u8) -> ActivationFrame {
    ActivationFrame {
        desc: ActivationDesc {
            version: 0,
            producer_stage_index: 0,
            layer_start: 0,
            layer_end: 0,
            token_count: 1,
            sequence_count: 1,
            part_count: 0,
            payload_bytes: 1,
            frontier_identity: Default::default(),
            parts: Default::default(),
        },
        payload: vec![marker],
    }
}

fn stream_iteration(
    session: &str,
    token: i32,
    remaining_steps: usize,
    ignore_eos: bool,
) -> (
    DirectIteration,
    std_mpsc::Receiver<DirectDecodeEvent>,
    Arc<AtomicBool>,
) {
    let (sender, events) = std_mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let mut request = direct_iteration(session, 1);
    request.token_ids = vec![token];
    request.work = IterationWork::Generation;
    request.reply = DirectReply::stream(
        sender,
        DirectDecodeContinuation {
            remaining_steps,
            ignore_eos,
            stop: Arc::clone(&stop),
        },
    );
    (request, events, stop)
}

#[test]
fn streaming_decode_auto_advances_until_remaining_steps_reach_zero() {
    let (req_a, events_a, _stop_a) = stream_iteration("a", 10, 1, false);
    let (req_b, events_b, _stop_b) = stream_iteration("b", 20, 1, false);

    let first_output = IterationBatchOutput {
        request_outputs: vec![frame(1), frame(2)],
        samples: vec![sample(0, 11), sample(1, 21)],
    };
    let timing = BatchTiming {
        wait: vec![0.1, 0.2],
        lock_wait_ms: 0.3,
        lock_hold_ms: 0.4,
        kv_used_cells: None,
        max_context_tokens: 0,
    };
    let next = send_outputs(
        vec![(req_a, None), (req_b, None)],
        first_output,
        vec![Vec::new(), Vec::new()],
        &[false, false],
        timing,
    );
    assert_eq!(next.len(), 2);
    assert_eq!(next[0].session_id, "a");
    assert_eq!(next[0].token_ids, [11]);
    assert_eq!(next[0].work, IterationWork::Generation);
    assert_eq!(next[1].session_id, "b");
    assert_eq!(next[1].token_ids, [21]);

    let second_output = IterationBatchOutput {
        request_outputs: vec![frame(3), frame(4)],
        samples: vec![sample(0, 12), sample(1, 22)],
    };
    let timing = BatchTiming {
        wait: vec![0.1, 0.2],
        lock_wait_ms: 0.3,
        lock_hold_ms: 0.4,
        kv_used_cells: None,
        max_context_tokens: 0,
    };
    let done = send_outputs(
        next.into_iter().map(|r| (r, None)).collect(),
        second_output,
        vec![Vec::new(), Vec::new()],
        &[false, false],
        timing,
    );
    assert!(done.is_empty());

    for (events, expected) in [(events_a, [11, 12]), (events_b, [21, 22])] {
        let mut got = Vec::new();
        while let Ok(event) = events.try_recv() {
            match event {
                DirectDecodeEvent::Step(outcome) => got.push(outcome.predicted),
                DirectDecodeEvent::Complete => break,
                DirectDecodeEvent::Error(error) => panic!("unexpected error: {error}"),
            }
        }
        assert_eq!(got, expected);
    }
}

#[test]
fn streaming_decode_stops_at_eog_unless_ignore_eos_is_set() {
    let (respects_eog, events_stop, _) = stream_iteration("stop", 1, 3, false);
    let (ignores_eog, events_keep, _) = stream_iteration("keep", 2, 3, true);

    let output = IterationBatchOutput {
        request_outputs: vec![frame(1), frame(2)],
        samples: vec![sample(0, 99), sample(1, 99)],
    };
    let timing = BatchTiming {
        wait: vec![0.1, 0.2],
        lock_wait_ms: 0.3,
        lock_hold_ms: 0.4,
        kv_used_cells: None,
        max_context_tokens: 0,
    };
    let next = send_outputs(
        vec![(respects_eog, None), (ignores_eog, None)],
        output,
        vec![Vec::new(), Vec::new()],
        &[true, true],
        timing,
    );
    assert_eq!(next.len(), 1);
    assert_eq!(next[0].session_id, "keep");
    assert_eq!(next[0].token_ids, [99]);

    assert!(matches!(
        events_stop.try_recv().unwrap(),
        DirectDecodeEvent::Step(outcome) if outcome.predicted == 99
    ));
    assert!(matches!(
        events_stop.try_recv().unwrap(),
        DirectDecodeEvent::Complete
    ));
    assert!(matches!(
        events_keep.try_recv().unwrap(),
        DirectDecodeEvent::Step(outcome) if outcome.predicted == 99
    ));
    assert!(events_keep.try_recv().is_err());
}

#[test]
fn streaming_decode_completes_cleanly_when_caller_requests_stop() {
    let (in_flight, events_in_flight, stop_in_flight) = stream_iteration("in-flight", 1, 4, false);
    stop_in_flight.store(true, Ordering::Release);
    let output = IterationBatchOutput {
        request_outputs: vec![frame(1)],
        samples: vec![sample(0, 7)],
    };
    let timing = BatchTiming {
        wait: vec![0.1],
        lock_wait_ms: 0.2,
        lock_hold_ms: 0.3,
        kv_used_cells: None,
        max_context_tokens: 0,
    };
    let next = send_outputs(
        vec![(in_flight, None)],
        output,
        vec![Vec::new()],
        &[false],
        timing,
    );
    assert!(next.is_empty());
    assert!(matches!(
        events_in_flight.try_recv().unwrap(),
        DirectDecodeEvent::Step(outcome) if outcome.predicted == 7
    ));
    assert!(matches!(
        events_in_flight.try_recv().unwrap(),
        DirectDecodeEvent::Complete
    ));

    let (queued, events_queued, stop_queued) = stream_iteration("queued", 1, 4, false);
    stop_queued.store(true, Ordering::Release);
    let mut queue = VecDeque::from([queued]);
    drop_inactive(&mut queue);
    assert!(queue.is_empty());
    assert!(matches!(
        events_queued.try_recv().unwrap(),
        DirectDecodeEvent::Complete
    ));
}
