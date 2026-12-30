#![forbid(unsafe_code)]

use std::{
    future::{Future, pending},
    pin::Pin,
    time::Duration,
};

use tokio::time::{Instant, Sleep};

#[derive(Default)]
enum BackoffSlot {
    #[default]
    Unallocated,
    Idle(Pin<Box<Sleep>>),
    Armed(Pin<Box<Sleep>>),
}

#[derive(Default)]
pub(in crate::binary_transport) struct RetryBackoff {
    slot: BackoffSlot,
}

impl RetryBackoff {
    #[must_use]
    pub(in crate::binary_transport) const fn new() -> Self {
        Self {
            slot: BackoffSlot::Unallocated,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(in crate::binary_transport) const fn is_armed(&self) -> bool {
        matches!(self.slot, BackoffSlot::Armed(_))
    }

    pub(in crate::binary_transport) fn arm(&mut self, duration: Duration) {
        let deadline = Instant::now() + duration;
        let sleep = match std::mem::take(&mut self.slot) {
            BackoffSlot::Unallocated => Box::pin(tokio::time::sleep_until(deadline)),
            BackoffSlot::Idle(mut sleep) | BackoffSlot::Armed(mut sleep) => {
                sleep.as_mut().reset(deadline);
                sleep
            }
        };
        self.slot = BackoffSlot::Armed(sleep);
    }

    pub(in crate::binary_transport) async fn poll_or_wait<T, F>(
        &mut self,
        ready_op: impl FnOnce() -> F,
    ) -> Option<T>
    where
        F: Future<Output = T>,
    {
        if let BackoffSlot::Armed(sleep) = &mut self.slot {
            sleep.as_mut().await;
            if let BackoffSlot::Armed(sleep) = std::mem::take(&mut self.slot) {
                self.slot = BackoffSlot::Idle(sleep);
            }
            None
        } else {
            Some(ready_op().await)
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(in crate::binary_transport) fn sleep_addr(&self) -> Option<usize> {
        match &self.slot {
            BackoffSlot::Unallocated => None,
            BackoffSlot::Idle(sleep) | BackoffSlot::Armed(sleep) => {
                Some(std::ptr::from_ref(sleep.as_ref().get_ref()) as usize)
            }
        }
    }

    #[cfg(test)]
    pub(in crate::binary_transport) fn fire_now_for_test(&mut self) {
        if let BackoffSlot::Idle(sleep) | BackoffSlot::Armed(sleep) = &mut self.slot {
            sleep.as_mut().reset(Instant::now());
        }
    }
}

pub(in crate::binary_transport) trait ActiveDrive:
    Sized + Send
{
    type Draining: DrainDrive;

    /// One cancellation-safe step while the stage is admitting new work.
    fn step_active(&mut self) -> impl Future<Output = ()> + Send;

    /// Consume active-only capabilities by move; return only what may run during drain.
    #[must_use]
    fn into_draining(self) -> Self::Draining;

    /// Terminal teardown when stopping directly from Active without a Drain phase.
    fn stop(self) -> impl Future<Output = ()> + Send {
        async move {
            self.into_draining().stop().await;
        }
    }
}

pub(in crate::binary_transport) trait DrainDrive: Sized + Send {
    /// One cancellation-safe step while admitted sessions finish draining.
    fn step_draining(&mut self) -> impl Future<Output = ()> + Send;

    /// Terminal teardown barrier: close channels, wake/fail-closed waiters, release resources.
    fn stop(self) -> impl Future<Output = ()> + Send;
}

impl DrainDrive for () {
    fn step_draining(&mut self) -> impl Future<Output = ()> + Send {
        pending::<()>()
    }

    async fn stop(self) {}
}

impl ActiveDrive for () {
    type Draining = ();

    fn step_active(&mut self) -> impl Future<Output = ()> + Send {
        pending::<()>()
    }

    fn into_draining(self) -> Self::Draining {}
}

impl<D: ActiveDrive> ActiveDrive for Option<D> {
    type Draining = Option<D::Draining>;

    async fn step_active(&mut self) {
        match self {
            Some(driver) => driver.step_active().await,
            None => pending::<()>().await,
        }
    }

    fn into_draining(self) -> Self::Draining {
        self.map(ActiveDrive::into_draining)
    }
}

impl<D: DrainDrive> DrainDrive for Option<D> {
    async fn step_draining(&mut self) {
        match self {
            Some(driver) => driver.step_draining().await,
            None => pending::<()>().await,
        }
    }

    async fn stop(self) {
        if let Some(driver) = self {
            driver.stop().await;
        }
    }
}

impl<A: ActiveDrive, B: ActiveDrive> ActiveDrive for (A, B) {
    type Draining = (A::Draining, B::Draining);

    async fn step_active(&mut self) {
        let (left, right) = self;
        tokio::select! {
            () = left.step_active() => {}
            () = right.step_active() => {}
        }
    }

    fn into_draining(self) -> Self::Draining {
        (self.0.into_draining(), self.1.into_draining())
    }
}

impl<A: DrainDrive, B: DrainDrive> DrainDrive for (A, B) {
    async fn step_draining(&mut self) {
        let (left, right) = self;
        tokio::select! {
            () = left.step_draining() => {}
            () = right.step_draining() => {}
        }
    }

    async fn stop(self) {
        let (left, right) = self;
        tokio::join!(left.stop(), right.stop());
    }
}

#[cfg(test)]
mod tests {
    use std::{
        future::{Future, pending, poll_fn},
        pin::pin,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        task::Poll,
        time::Duration,
    };

    use super::{ActiveDrive, DrainDrive, RetryBackoff};

    struct ActiveOnlyProbe {
        active_steps: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
        yielded_once: bool,
    }

    impl ActiveOnlyProbe {
        fn new(active_steps: Arc<AtomicUsize>, dropped: Arc<AtomicBool>) -> Self {
            Self {
                active_steps,
                dropped,
                yielded_once: false,
            }
        }
    }

    impl Drop for ActiveOnlyProbe {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl ActiveDrive for ActiveOnlyProbe {
        type Draining = ();

        async fn step_active(&mut self) {
            if self.yielded_once {
                pending::<()>().await;
            }
            self.yielded_once = true;
            self.active_steps.fetch_add(1, Ordering::SeqCst);
        }

        fn into_draining(self) -> Self::Draining {}
    }

    #[derive(Default)]
    struct TwoPhaseCounters {
        active_steps: AtomicUsize,
        drain_steps: AtomicUsize,
        stopped: AtomicBool,
    }

    struct TwoPhaseProbe {
        counters: Arc<TwoPhaseCounters>,
        active_only_dropped: Arc<AtomicBool>,
        stepped: bool,
    }

    struct TwoPhaseDrainProbe {
        counters: Arc<TwoPhaseCounters>,
        active_only_dropped: Arc<AtomicBool>,
        stepped: bool,
    }

    impl ActiveDrive for TwoPhaseProbe {
        type Draining = TwoPhaseDrainProbe;

        async fn step_active(&mut self) {
            if self.stepped {
                pending::<()>().await;
            }
            self.stepped = true;
            self.counters.active_steps.fetch_add(1, Ordering::SeqCst);
        }

        fn into_draining(self) -> Self::Draining {
            TwoPhaseDrainProbe {
                counters: self.counters,
                active_only_dropped: self.active_only_dropped,
                stepped: false,
            }
        }
    }

    impl DrainDrive for TwoPhaseDrainProbe {
        async fn step_draining(&mut self) {
            if self.stepped {
                pending::<()>().await;
            }
            self.stepped = true;
            self.counters.drain_steps.fetch_add(1, Ordering::SeqCst);
        }

        async fn stop(self) {
            assert!(
                self.active_only_dropped.load(Ordering::SeqCst),
                "active-only driver must already be dropped before DrainDrive::stop runs"
            );
            self.counters.stopped.store(true, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn composed_tuple_drops_active_only_at_into_draining_before_stop() {
        let active_only_steps = Arc::new(AtomicUsize::new(0));
        let active_only_dropped = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(TwoPhaseCounters::default());

        let mut drivers = (
            Some(ActiveOnlyProbe::new(
                Arc::clone(&active_only_steps),
                Arc::clone(&active_only_dropped),
            )),
            TwoPhaseProbe {
                counters: Arc::clone(&counters),
                active_only_dropped: Arc::clone(&active_only_dropped),
                stepped: false,
            },
        );

        drivers.step_active().await;
        drivers.step_active().await;
        assert_eq!(active_only_steps.load(Ordering::SeqCst), 1);
        assert_eq!(counters.active_steps.load(Ordering::SeqCst), 1);
        assert!(!active_only_dropped.load(Ordering::SeqCst));

        let mut draining = drivers.into_draining();
        assert!(
            active_only_dropped.load(Ordering::SeqCst),
            "into_draining must drop active-only driver immediately by move"
        );
        assert!(!counters.stopped.load(Ordering::SeqCst));

        draining.step_draining().await;
        assert_eq!(counters.drain_steps.load(Ordering::SeqCst), 1);
        {
            let mut parked = pin!(draining.step_draining());
            assert!(
                poll_fn(|cx| Poll::Ready(parked.as_mut().poll(cx)))
                    .await
                    .is_pending()
            );
        }

        draining.stop().await;
        assert!(counters.stopped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn none_option_and_direct_active_stop_park_and_teardown_cleanly() {
        let mut disabled: (Option<ActiveOnlyProbe>, ()) = (None, ());
        {
            let mut step = pin!(disabled.step_active());
            assert!(
                poll_fn(|cx| Poll::Ready(step.as_mut().poll(cx)))
                    .await
                    .is_pending()
            );
        }
        let mut draining_disabled = disabled.into_draining();
        {
            let mut step = pin!(draining_disabled.step_draining());
            assert!(
                poll_fn(|cx| Poll::Ready(step.as_mut().poll(cx)))
                    .await
                    .is_pending()
            );
        }
        DrainDrive::stop(draining_disabled).await;

        let active_only_dropped = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(TwoPhaseCounters::default());
        let direct_stop = (
            Some(ActiveOnlyProbe::new(
                Arc::new(AtomicUsize::new(0)),
                Arc::clone(&active_only_dropped),
            )),
            TwoPhaseProbe {
                counters: Arc::clone(&counters),
                active_only_dropped: Arc::clone(&active_only_dropped),
                stepped: false,
            },
        );
        direct_stop.stop().await;
        assert!(active_only_dropped.load(Ordering::SeqCst));
        assert!(counters.stopped.load(Ordering::SeqCst));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn retry_backoff_gates_ready_op_while_armed_and_reuses_sleep_allocation() {
        let mut backoff = RetryBackoff::new();
        assert!(!backoff.is_armed());
        assert!(backoff.sleep_addr().is_none());

        let mut polls = 0_usize;
        let first = backoff
            .poll_or_wait(|| {
                polls += 1;
                async { 7_u8 }
            })
            .await;
        assert_eq!(first, Some(7));
        assert_eq!(polls, 1);

        backoff.arm(Duration::from_secs(60));
        assert!(backoff.is_armed());
        let first_addr = backoff.sleep_addr().expect("sleep allocated on first arm");

        {
            let mut gated = pin!(backoff.poll_or_wait(|| {
                polls += 1;
                async { 9_u8 }
            }));
            assert!(
                poll_fn(|cx| Poll::Ready(gated.as_mut().poll(cx)))
                    .await
                    .is_pending()
            );
        }
        assert_eq!(polls, 1, "ready_op must not run while backoff is armed");
        assert!(
            backoff.is_armed(),
            "dropping a pending backoff wait must preserve armed state"
        );

        backoff.fire_now_for_test();
        let woke = backoff
            .poll_or_wait(|| {
                polls += 1;
                async { 11_u8 }
            })
            .await;
        assert_eq!(woke, None);
        assert!(!backoff.is_armed());
        assert_eq!(polls, 1);

        backoff.arm(Duration::from_secs(60));
        assert_eq!(
            backoff.sleep_addr(),
            Some(first_addr),
            "re-arming RetryBackoff must reuse the single pinned Sleep allocation"
        );
    }
}
