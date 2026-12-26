use super::{
    Arc, ControlFlow, FinishReason, InferenceRequestContext, NonZeroUsize,
    request::{Plan, Termination},
    spawn, state,
    transport::Event,
};
use futures_util::StreamExt;
use skippy_engine::BackendState;
use skippy_inference_api::{InferenceErrorKind, InferenceExecutionLease, InferenceExecutionScope};
use std::{
    sync::mpsc::channel,
    time::{Duration, Instant},
};

const WAIT: Duration = Duration::from_secs(5);

#[test]
fn startup_error_is_returned_after_owner_cleanup() {
    let (retired, observed) = channel();
    let failed = spawn(move |_, _publish| {
        let _resource = ThreadResource(retired);
        anyhow::bail!("fake weight bind failed");
    });
    assert!(
        failed
            .err()
            .unwrap()
            .to_string()
            .contains("weight bind failed")
    );
    observed.try_recv().unwrap();
}

#[derive(Debug)]
struct ThreadResource(std::sync::mpsc::Sender<()>);
impl InferenceExecutionLease for ThreadResource {}
impl Drop for ThreadResource {
    fn drop(&mut self) {
        let _receiver_may_have_gone = self.0.send(());
    }
}

#[tokio::test]
async fn dropped_waiter_keeps_lease_through_retirement_and_shutdown_joins() {
    let (entered, active) = tokio::sync::oneshot::channel();
    let (retired, joined) = channel();
    let (check, check_now) = channel();
    let (observed, cancellation) = tokio::sync::oneshot::channel();
    let running = spawn(move |worker, startup| {
        let _resource = ThreadResource(retired);
        let mut report = Some((entered, observed));
        worker.serve(startup, state(None), &mut |plan, cancelled, token, _| {
            if let Some((entered, observed)) = report.take() {
                entered.send(()).unwrap();
                check_now.recv_timeout(WAIT).unwrap();
                observed.send(cancelled()).unwrap();
            }
            ControlFlow::Continue(token(plan.ids[0]).map(|_| FinishReason::Length))
        })
    })
    .unwrap();
    let (release, released) = channel();
    let context = InferenceRequestContext::new().with_execution_scope(
        InferenceExecutionScope::new(),
        Arc::new(ThreadResource(release)),
    );
    let backend = running.backend.clone();
    let request = backend.mailbox.submit(plan(1), context.clone()).unwrap();
    tokio::time::timeout(WAIT, active).await.unwrap().unwrap();
    let other_context = InferenceRequestContext::new();
    let queued = backend
        .mailbox
        .submit(plan(9419), other_context.clone())
        .unwrap();
    let busy = backend
        .mailbox
        .submit(plan(3), other_context)
        .err()
        .unwrap();
    assert!(busy.message().contains("busy"));

    drop(request);
    drop(context);
    assert!(released.try_recv().is_err());
    check.send(()).unwrap();
    assert!(
        tokio::time::timeout(WAIT, cancellation)
            .await
            .unwrap()
            .unwrap()
    );
    futures_util::pin_mut!(queued);
    let item = tokio::time::timeout(WAIT, queued.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(item, Event::Delta(text) if text == "Hello"));
    released.recv_timeout(WAIT).unwrap();
    tokio::task::spawn_blocking(move || running.shutdown())
        .await
        .unwrap()
        .unwrap();
    joined.try_recv().unwrap();
}

#[tokio::test]
async fn shutdown_cancels_active_and_queued_without_publishing_success() {
    let (entered, active) = tokio::sync::oneshot::channel();
    let running = spawn(move |worker, startup| {
        let mut first = Some(entered);
        worker.serve(startup, state(None), &mut |_, cancelled, _, _| {
            first
                .take()
                .expect("queued work must not run")
                .send(())
                .unwrap();
            let start = Instant::now();
            while !cancelled() {
                assert!(
                    start.elapsed() < WAIT,
                    "shutdown did not cancel active work"
                );
                std::thread::yield_now();
            }
            ControlFlow::Continue(Ok(FinishReason::Length))
        })
    })
    .unwrap();
    let backend = running.backend.clone();
    let context = InferenceRequestContext::new();
    let request = backend.mailbox.submit(plan(1), context.clone()).unwrap();
    tokio::time::timeout(WAIT, active).await.unwrap().unwrap();
    let queued = backend.mailbox.submit(plan(2), context.clone()).unwrap();

    tokio::task::spawn_blocking(move || running.shutdown())
        .await
        .unwrap()
        .unwrap();
    for stream in [request, queued] {
        futures_util::pin_mut!(stream);
        let error = stream.next().await.unwrap().err().unwrap();
        assert_eq!(error.kind(), InferenceErrorKind::Cancelled);
    }
    assert!(backend.mailbox.submit(plan(3), context).is_err());
}

#[tokio::test]
async fn visible_first_token_then_late_failure_streams_an_error_not_completion() {
    use skippy_inference_api::{InferenceError, InferenceRequestContext as Context};
    let running = spawn(move |worker, startup| {
        worker.serve(startup, state(None), &mut |plan, _, token, _| {
            // The first ID is published, then the deferred draft bootstrap fails.
            let published = token(plan.ids[0]);
            assert!(matches!(published, Ok(false)));
            ControlFlow::Continue(Err(InferenceError::backend("draft bootstrap failed")))
        })
    })
    .unwrap();
    let backend = running.backend();
    let stream = backend
        .completion_stream(super::completion(super::MODEL_ID, 9419), Context::new())
        .await
        .unwrap();
    let items: Vec<_> = tokio::time::timeout(WAIT, stream.collect()).await.unwrap();
    assert_eq!(items.len(), 2, "one visible delta and one terminal error");
    let first = items[0].as_ref().unwrap();
    assert_eq!(first.choices[0].text, "Hello");
    assert_eq!(first.choices[0].finish_reason, None);
    let error = items[1].as_ref().unwrap_err();
    assert_eq!(error.kind(), InferenceErrorKind::ServiceUnavailable);
    assert!(error.message().contains("draft bootstrap failed"));
    let collected = backend
        .completion(super::completion(super::MODEL_ID, 9419))
        .await
        .unwrap_err();
    assert!(collected.message().contains("draft bootstrap failed"));
    tokio::task::spawn_blocking(move || running.shutdown())
        .await
        .unwrap()
        .unwrap();
}

/// Runs one request to its terminal event, which must be an error.
async fn terminal_error(
    running: &super::Running,
    context: InferenceRequestContext,
) -> InferenceErrorKind {
    let stream = running.backend.mailbox.submit(plan(1), context).unwrap();
    futures_util::pin_mut!(stream);
    let event = tokio::time::timeout(WAIT, stream.next()).await.unwrap();
    event.unwrap().err().unwrap().kind()
}

#[tokio::test]
async fn failed_drain_is_final_once_the_terminal_reply_is_visible() {
    use skippy_inference_api::InferenceError;
    let running = spawn(move |worker, startup| {
        worker.serve(startup, state(None), &mut |_, _, _, _| {
            ControlFlow::Break(Err(InferenceError::backend("drain failed")))
        })?;
        anyhow::bail!("stopped after a failed drain")
    })
    .unwrap();
    assert_eq!(running.owner_state(), BackendState::Serving);
    let kind = terminal_error(&running, InferenceRequestContext::new()).await;
    assert_eq!(kind, InferenceErrorKind::ServiceUnavailable);
    assert_eq!(running.owner_state(), BackendState::Failed);
    let closed = tokio::task::spawn_blocking(move || running.shutdown());
    assert!(closed.await.unwrap().is_err());
}

#[tokio::test]
async fn failed_and_cancelled_requests_leave_the_owner_serving() {
    use skippy_inference_api::InferenceError;
    let running = spawn(move |worker, startup| {
        worker.serve(startup, state(None), &mut |_, cancelled, _, _| {
            let start = Instant::now();
            while !cancelled() && start.elapsed() < Duration::from_millis(50) {
                std::thread::yield_now();
            }
            ControlFlow::Continue(Err(InferenceError::backend("request failed")))
        })
    })
    .unwrap();
    let context = InferenceRequestContext::new();
    let failed = terminal_error(&running, context.clone()).await;
    assert_eq!(failed, InferenceErrorKind::ServiceUnavailable);
    assert_eq!(running.owner_state(), BackendState::Serving);

    let stream = running.backend.mailbox.submit(plan(1), context.clone());
    context.cancel();
    let stream = stream.unwrap();
    futures_util::pin_mut!(stream);
    assert!(stream.next().await.unwrap().is_err());
    assert_eq!(running.owner_state(), BackendState::Serving);
    let closed = tokio::task::spawn_blocking(move || running.shutdown());
    closed.await.unwrap().unwrap();
}

#[tokio::test]
async fn owner_panic_is_visible_before_its_teardown_finishes() {
    struct Teardown(std::sync::mpsc::Receiver<()>);
    impl Drop for Teardown {
        fn drop(&mut self) {
            let _released_or_timed_out = self.0.recv_timeout(WAIT);
        }
    }
    let (release, blocked) = channel();
    let running = spawn(move |worker, startup| {
        let _teardown = Teardown(blocked);
        worker.serve(startup, state(None), &mut |_, _, _, _| {
            panic!("owner failure")
        })
    })
    .unwrap();
    terminal_error(&running, InferenceRequestContext::new()).await;
    let start = Instant::now();
    while running.owner_state() == BackendState::Serving {
        assert!(start.elapsed() < WAIT / 2, "the failure is not visible");
        std::thread::yield_now();
    }
    release.send(()).unwrap();
    let closed = tokio::task::spawn_blocking(move || running.shutdown());
    assert!(closed.await.unwrap().is_err());
}

fn plan(id: u32) -> Plan {
    Plan {
        ids: vec![id],
        limit: NonZeroUsize::MIN,
        termination: Termination::Normal(Vec::new()),
    }
}
