use crate::frontend::generation::GENERATION_RETRY_AFTER_SECS;
use axum::http::StatusCode;
use skippy_inference_api::InferenceError;
use skippy_inference_api::InferenceErrorKind;
use skippy_inference_api::InferenceRequestTier;
use skippy_inference_api::InferenceResult;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use std::time::Instant;
use tokio::sync::Notify;

#[cfg(test)]
use std::sync::Condvar;

/// Decode headroom this server actually reserves per in-flight request.
///
/// A client's `max_tokens` is a *ceiling*, not a reservation: most replies are
/// far shorter, so reserving each request's full ceiling would let a couple of
/// clients with generous defaults exhaust the KV budget. Admission therefore
/// reserves `min(max_tokens, DECODE_BATCH_HEADROOM_TOKENS)`.
///
/// Exported because host-runtime routing must use the same rule when it decides
/// whether a target's context can fit a request. Two different rules here mean
/// routing can refuse a request the server would have served.
pub const DECODE_BATCH_HEADROOM_TOKENS: usize = 512;

#[derive(Debug)]
pub(crate) struct GenerationTokenBudget {
    capacity_tokens: usize,
    /// Tokens only `local` requests may reserve. Lower tiers share the rest.
    local_reserve_tokens: usize,
    state: Mutex<GenerationTokenBudgetState>,
    #[cfg(test)]
    released: Condvar,
    released_async: Notify,
}

#[derive(Debug, Default)]
struct GenerationTokenBudgetState {
    active_tokens: usize,
    /// Cells filled by prefilled media beyond the positions their sessions
    /// count. An image can take many cells for few positions.
    uncounted_media_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GenerationTokenBudgetRequest {
    prompt_tokens: usize,
    max_tokens: u32,
    tier: InferenceRequestTier,
}

#[derive(Debug)]
pub(super) struct GenerationTokenReservation {
    budget: Arc<GenerationTokenBudget>,
    tier: InferenceRequestTier,
    /// Both counts change only under the budget's lock.
    tokens: AtomicUsize,
    uncounted_media_cells: AtomicUsize,
    active_tokens_after_reservation: usize,
}

impl GenerationTokenBudget {
    /// All frontends sharing a runtime reserve against one aggregate pool.
    /// The first frontend sets the pool's `local` reserve.
    pub(crate) fn shared_for_runtime(
        runtime: &mut crate::runtime_state::RuntimeState,
        configured_tokens: usize,
        local_reserve_percent: u8,
    ) -> Arc<Self> {
        if let Some(budget) = runtime.generation_token_budget.as_ref() {
            return Arc::clone(budget);
        }
        let budget = Arc::new(
            Self::for_runtime(runtime, configured_tokens)
                .with_local_reserve_percent(local_reserve_percent),
        );
        runtime.generation_token_budget = Some(Arc::clone(&budget));
        budget
    }

    /// Admission shares the loaded context's aggregate pool across its lanes.
    /// Modelless runtimes may leave capacity unknown; retain the caller's
    /// configured budget in that case without inferring a native allocation.
    pub(super) fn for_runtime(
        runtime: &crate::runtime_state::RuntimeState,
        configured_tokens: usize,
    ) -> Self {
        let pool_tokens = runtime.kv_pool_tokens();
        Self::new(if pool_tokens == 0 {
            configured_tokens
        } else {
            usize::try_from(pool_tokens).unwrap_or(usize::MAX)
        })
    }

    pub(super) fn new(ctx_size: usize) -> Self {
        Self {
            capacity_tokens: ctx_size.max(1),
            local_reserve_tokens: 0,
            state: Mutex::new(GenerationTokenBudgetState::default()),
            #[cfg(test)]
            released: Condvar::new(),
            released_async: Notify::new(),
        }
    }

    /// Hold back `percent` of the pool for `local` requests. Lower tiers
    /// cannot reserve into that share; `local` requests can use all of it.
    /// The reserve rounds up, so lower tiers never get more than the rest.
    pub(super) fn with_local_reserve_percent(mut self, percent: u8) -> Self {
        let percent = usize::from(percent.min(100));
        self.local_reserve_tokens = self
            .capacity_tokens
            .saturating_mul(percent)
            .div_ceil(100)
            .min(self.capacity_tokens);
        self
    }

    /// The share of the pool a request at `tier` may occupy together with
    /// everything already reserved.
    fn capacity_for(&self, tier: InferenceRequestTier) -> usize {
        match tier {
            InferenceRequestTier::Local => self.capacity_tokens,
            InferenceRequestTier::Trusted | InferenceRequestTier::Mesh => self
                .capacity_tokens
                .saturating_sub(self.local_reserve_tokens),
        }
    }

    pub(super) fn try_reserve(
        self: &Arc<Self>,
        request: GenerationTokenBudgetRequest,
    ) -> InferenceResult<Option<GenerationTokenReservation>> {
        let tokens = request.reservation_tokens();
        self.ensure_request_fits(tokens, request.tier)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| InferenceError::backend("generation token budget lock poisoned"))?;
        if state.active_tokens.saturating_add(tokens) > self.capacity_for(request.tier) {
            return Ok(None);
        }
        state.active_tokens = state.active_tokens.saturating_add(tokens);
        Ok(Some(GenerationTokenReservation {
            budget: self.clone(),
            tier: request.tier,
            tokens: AtomicUsize::new(tokens),
            uncounted_media_cells: AtomicUsize::new(0),
            active_tokens_after_reservation: state.active_tokens,
        }))
    }

    pub(super) fn can_reserve_now(
        &self,
        request: GenerationTokenBudgetRequest,
    ) -> InferenceResult<bool> {
        let tokens = request.reservation_tokens();
        self.ensure_request_fits(tokens, request.tier)?;
        let state = self
            .state
            .lock()
            .map_err(|_| InferenceError::backend("generation token budget lock poisoned"))?;
        Ok(state.active_tokens.saturating_add(tokens) <= self.capacity_for(request.tier))
    }

    pub(super) fn release_notification(&self) -> &Notify {
        &self.released_async
    }

    #[cfg(test)]
    pub(super) fn reserve(
        self: &Arc<Self>,
        request: GenerationTokenBudgetRequest,
        admission_timeout: Duration,
    ) -> InferenceResult<GenerationTokenReservation> {
        self.reserve_cancellable(request, admission_timeout, None)
    }

    #[cfg(test)]
    fn reserve_cancellable(
        self: &Arc<Self>,
        request: GenerationTokenBudgetRequest,
        admission_timeout: Duration,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
    ) -> InferenceResult<GenerationTokenReservation> {
        let tokens = request.reservation_tokens();
        self.ensure_request_fits(tokens, request.tier)?;
        let deadline = Instant::now() + admission_timeout;
        let mut state = self
            .state
            .lock()
            .map_err(|_| InferenceError::backend("generation token budget lock poisoned"))?;
        loop {
            if cancellation.is_some_and(skippy_inference_api::CancellationToken::is_cancelled) {
                return Err(InferenceError::backend("request cancelled"));
            }
            if state.active_tokens.saturating_add(tokens) <= self.capacity_for(request.tier) {
                state.active_tokens = state.active_tokens.saturating_add(tokens);
                return Ok(GenerationTokenReservation {
                    budget: self.clone(),
                    tier: request.tier,
                    tokens: AtomicUsize::new(tokens),
                    uncounted_media_cells: AtomicUsize::new(0),
                    active_tokens_after_reservation: state.active_tokens,
                });
            }

            let now = Instant::now();
            if now >= deadline {
                return Err(generation_token_budget_timeout_error(
                    admission_timeout,
                    tokens,
                    state.active_tokens,
                    self.capacity_tokens,
                ));
            }

            let wait_for = deadline.saturating_duration_since(now).min(
                cancellation
                    .map(|_| Duration::from_millis(10))
                    .unwrap_or(admission_timeout),
            );
            let (next_state, wait_result) = self
                .released
                .wait_timeout(state, wait_for)
                .map_err(|_| InferenceError::backend("generation token budget lock poisoned"))?;
            state = next_state;
            if wait_result.timed_out() && Instant::now() >= deadline {
                return Err(generation_token_budget_timeout_error(
                    admission_timeout,
                    tokens,
                    state.active_tokens,
                    self.capacity_tokens,
                ));
            }
        }
    }

    pub(super) fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    fn ensure_request_fits(
        &self,
        requested_tokens: usize,
        tier: InferenceRequestTier,
    ) -> InferenceResult<()> {
        let capacity = self.capacity_for(tier);
        if requested_tokens <= capacity {
            return Ok(());
        }
        if capacity == self.capacity_tokens {
            return Err(InferenceError::context_length_exceeded(format!(
                "request requires {requested_tokens} KV tokens but the runtime pool holds {}",
                self.capacity_tokens
            )));
        }
        // Worded as an overflow, so a mesh router retries it on another node.
        Err(InferenceError::context_length_exceeded(format!(
            "request requires {requested_tokens} KV tokens, which exceeds the {capacity} of the \
             {}-token runtime pool that {tier} requests may use; the rest is reserved for local \
             requests",
            self.capacity_tokens
        )))
    }

    /// Prompt and bounded decode tokens held by admitted requests.
    pub(crate) fn active_tokens(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_tokens
    }

    /// The same tokens, without the media cells that are filled already but
    /// that no session position shows.
    pub(crate) fn active_tokens_to_count(&self) -> usize {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .active_tokens
            .saturating_sub(state.uncounted_media_cells)
    }

    fn released(&self) {
        #[cfg(test)]
        self.released.notify_one();
        self.released_async.notify_waiters();
    }
}

impl GenerationTokenBudgetRequest {
    pub(super) fn new(prompt_tokens: usize, max_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            max_tokens,
            tier: InferenceRequestTier::default(),
        }
    }

    /// Reserve as a request at `tier`.
    pub(super) fn with_tier(mut self, tier: InferenceRequestTier) -> Self {
        self.tier = tier;
        self
    }

    pub(super) fn reservation_tokens(self) -> usize {
        let max_tokens = usize::try_from(self.max_tokens).unwrap_or(usize::MAX);
        let decode_headroom = max_tokens.min(DECODE_BATCH_HEADROOM_TOKENS);
        self.prompt_tokens.saturating_add(decode_headroom)
    }
}

impl GenerationTokenReservation {
    pub(super) fn tokens(&self) -> usize {
        self.tokens.load(Ordering::Relaxed)
    }

    /// Replace an estimate by the `tokens` a request turned out to need.
    /// Fails when its tier can never hold them, and returns `false`, with the
    /// reservation unchanged, while other requests hold too much.
    pub(super) fn try_resize(&self, tokens: usize) -> InferenceResult<bool> {
        self.budget.ensure_request_fits(tokens, self.tier)?;
        let mut state = self
            .budget
            .state
            .lock()
            .map_err(|_| InferenceError::backend("generation token budget lock poisoned"))?;
        let current = self.tokens();
        let others = state.active_tokens.saturating_sub(current);
        let resized = others.saturating_add(tokens);
        if tokens > current && resized > self.budget.capacity_for(self.tier) {
            return Ok(false);
        }
        state.active_tokens = resized;
        self.tokens.store(tokens, Ordering::Relaxed);
        drop(state);
        if tokens < current {
            self.budget.released();
        }
        Ok(true)
    }

    /// Wait until `tokens` fit. The estimate is given back first: two requests
    /// that each kept theirs could wait for each other forever. A zero timeout
    /// waits without limit, as admission does.
    pub(super) fn wait_to_resize(
        &self,
        tokens: usize,
        timeout: Duration,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
    ) -> InferenceResult<()> {
        let started = Instant::now();
        self.try_resize(0)?;
        while !self.try_resize(tokens)? {
            if cancellation.is_some_and(skippy_inference_api::CancellationToken::is_cancelled) {
                return Err(InferenceError::cancelled("request cancelled"));
            }
            if !timeout.is_zero() && started.elapsed() >= timeout {
                return Err(generation_token_budget_timeout_error(
                    timeout,
                    tokens,
                    self.budget.active_tokens(),
                    self.budget.capacity_tokens,
                ));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }

    /// Note that a media prompt filled `cells` while its session counts only
    /// `positions`.
    pub(super) fn media_prefilled(&self, cells: usize, positions: usize) {
        let uncounted = cells.saturating_sub(positions);
        let mut state = self
            .budget
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = self
            .uncounted_media_cells
            .swap(uncounted, Ordering::Relaxed);
        state.uncounted_media_cells = state
            .uncounted_media_cells
            .saturating_sub(previous)
            .saturating_add(uncounted);
    }

    pub(super) fn active_tokens_after_reservation(&self) -> usize {
        self.active_tokens_after_reservation
    }
}

impl Drop for GenerationTokenReservation {
    fn drop(&mut self) {
        let tokens = self.tokens();
        let uncounted_media_cells = self.uncounted_media_cells.load(Ordering::Relaxed);
        if tokens == 0 && uncounted_media_cells == 0 {
            return;
        }
        if let Ok(mut state) = self.budget.state.lock() {
            state.active_tokens = state.active_tokens.saturating_sub(tokens);
            state.uncounted_media_cells = state
                .uncounted_media_cells
                .saturating_sub(uncounted_media_cells);
            drop(state);
            self.budget.released();
        }
    }
}

fn generation_token_budget_timeout_error(
    timeout: Duration,
    requested_tokens: usize,
    active_tokens: usize,
    capacity_tokens: usize,
) -> InferenceError {
    InferenceError::from_kind(
        StatusCode::TOO_MANY_REQUESTS,
        InferenceErrorKind::RateLimit,
        format!(
            "timed out waiting for KV token budget after {} seconds \
             (requested_tokens={requested_tokens}, active_tokens={active_tokens}, \
             capacity_tokens={capacity_tokens})",
            timeout.as_secs()
        ),
    )
    .with_retry_after_secs(GENERATION_RETRY_AFTER_SECS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn frontend_admission_uses_loaded_aggregate_pool() {
        use crate::runtime_state::RuntimeState;
        use std::sync::Arc;

        let runtime = RuntimeState::new_modelless_with_capacity_for_test(4, 524_288);
        let budget = Arc::new(GenerationTokenBudget::for_runtime(&runtime, 131_072));
        let requests = (0..4)
            .map(|_| {
                budget
                    .try_reserve(GenerationTokenBudgetRequest::new(94_000, 512))
                    .unwrap()
                    .expect("four long requests fit the loaded four-lane pool")
            })
            .collect::<Vec<_>>();
        assert_eq!(budget.active_tokens(), 378_048);
        drop(requests);

        let _requests = (0..4)
            .map(|_| {
                budget
                    .try_reserve(GenerationTokenBudgetRequest::new(120_000, 512))
                    .unwrap()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert!(
            budget
                .try_reserve(GenerationTokenBudgetRequest::new(94_000, 512))
                .unwrap()
                .is_none(),
            "aggregate admission must still stop requests that exceed the native pool"
        );
    }

    #[test]
    fn frontend_admission_keeps_modelless_capacity_and_unknown_fallback() {
        use crate::runtime_state::RuntimeState;
        use std::sync::Arc;

        let runtime = RuntimeState::new_modelless_for_test(4);
        let fallback = Arc::new(GenerationTokenBudget::for_runtime(&runtime, 128));
        assert!(
            fallback
                .try_reserve(GenerationTokenBudgetRequest::new(129, 0))
                .is_err()
        );
        let runtime = RuntimeState::new_modelless_with_capacity_for_test(4, 256);
        let explicit = Arc::new(GenerationTokenBudget::for_runtime(&runtime, 128));
        assert!(
            explicit
                .try_reserve(GenerationTokenBudgetRequest::new(256, 0))
                .unwrap()
                .is_some()
        );
        assert!(
            explicit
                .try_reserve(GenerationTokenBudgetRequest::new(257, 0))
                .is_err()
        );
    }

    #[test]
    fn multiple_frontends_share_one_runtime_token_reservation_pool() {
        let mut runtime =
            crate::runtime_state::RuntimeState::new_modelless_with_capacity_for_test(2, 1024);
        let first = GenerationTokenBudget::shared_for_runtime(&mut runtime, 512, 0);
        let second = GenerationTokenBudget::shared_for_runtime(&mut runtime, 512, 0);
        assert!(Arc::ptr_eq(&first, &second));
        let reservation = first
            .try_reserve(GenerationTokenBudgetRequest::new(768, 0))
            .unwrap()
            .unwrap();
        assert!(
            second
                .try_reserve(GenerationTokenBudgetRequest::new(512, 0))
                .unwrap()
                .is_none()
        );
        drop(reservation);
        assert!(
            second
                .try_reserve(GenerationTokenBudgetRequest::new(512, 0))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn generation_token_budget_reserves_and_releases_tokens() {
        let budget = Arc::new(GenerationTokenBudget::new(1_024));
        let reservation = budget
            .reserve(
                GenerationTokenBudgetRequest::new(400, 128),
                Duration::from_millis(10),
            )
            .unwrap();

        assert_eq!(reservation.tokens(), 528);
        assert_eq!(reservation.active_tokens_after_reservation(), 528);
        assert_eq!(budget.active_tokens(), 528);

        drop(reservation);
        assert_eq!(budget.active_tokens(), 0);
    }

    #[test]
    fn generation_token_budget_clamps_decode_headroom() {
        let budget = Arc::new(GenerationTokenBudget::new(8_192));
        let reservation = budget
            .reserve(
                GenerationTokenBudgetRequest::new(4_506, 4_096),
                Duration::from_millis(10),
            )
            .unwrap();

        assert_eq!(reservation.tokens(), 5_018);
        assert_eq!(reservation.active_tokens_after_reservation(), 5_018);
    }

    #[test]
    fn generation_token_budget_waits_for_tokens_to_release() {
        let budget = Arc::new(GenerationTokenBudget::new(1_000));
        let first = budget
            .reserve(
                GenerationTokenBudgetRequest::new(800, 0),
                Duration::from_millis(10),
            )
            .unwrap();
        let waiter = budget.clone();
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let reservation = waiter
                .reserve(
                    GenerationTokenBudgetRequest::new(300, 0),
                    Duration::from_secs(1),
                )
                .unwrap();
            tx.send(reservation.active_tokens_after_reservation())
                .unwrap();
        });

        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        drop(first);

        assert_eq!(rx.recv_timeout(Duration::from_secs(1)).unwrap(), 300);
        handle.join().unwrap();
        assert_eq!(budget.active_tokens(), 0);
    }

    #[test]
    fn generation_token_budget_times_out_when_tokens_do_not_fit() {
        let budget = Arc::new(GenerationTokenBudget::new(1_000));
        let _first = budget
            .reserve(
                GenerationTokenBudgetRequest::new(800, 0),
                Duration::from_millis(10),
            )
            .unwrap();

        let started = Instant::now();
        let error = budget
            .reserve(
                GenerationTokenBudgetRequest::new(300, 0),
                Duration::from_millis(15),
            )
            .unwrap_err();

        assert!(started.elapsed() >= Duration::from_millis(10));
        assert_eq!(error.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            error.body().error.code.as_deref(),
            Some("rate_limit_exceeded")
        );
        assert!(error.to_string().contains("KV token budget"));
        assert_eq!(budget.active_tokens(), 800);
    }

    /// Two requests that each keep an estimate while they wait for the whole
    /// pool would wait for each other forever.
    #[test]
    fn requests_that_wait_to_grow_do_not_block_each_other() {
        let budget = Arc::new(GenerationTokenBudget::new(1_000));
        let reserve = || {
            budget
                .try_reserve(GenerationTokenBudgetRequest::new(10, 0))
                .unwrap()
                .unwrap()
        };
        let waiters = [reserve(), reserve()].map(|reservation| {
            thread::spawn(move || {
                reservation
                    .wait_to_resize(1_000, Duration::from_secs(60), None)
                    .map(|()| reservation.tokens())
            })
        });
        for waiter in waiters {
            assert_eq!(waiter.join().unwrap().unwrap(), 1_000);
        }
        assert_eq!(budget.active_tokens(), 0);
    }

    #[test]
    fn a_wait_to_grow_ends_on_timeout_and_cancellation() {
        let budget = Arc::new(GenerationTokenBudget::new(1_000));
        let _other = budget
            .try_reserve(GenerationTokenBudgetRequest::new(800, 0))
            .unwrap()
            .unwrap();
        let reservation = budget
            .try_reserve(GenerationTokenBudgetRequest::new(10, 0))
            .unwrap()
            .unwrap();

        let error = reservation
            .wait_to_resize(300, Duration::from_millis(15), None)
            .unwrap_err();
        assert_eq!(error.status(), StatusCode::TOO_MANY_REQUESTS);

        let cancellation = skippy_inference_api::CancellationToken::new();
        cancellation.cancel();
        let error = reservation
            .wait_to_resize(300, Duration::ZERO, Some(&cancellation))
            .unwrap_err();
        assert_eq!(error.kind(), InferenceErrorKind::Cancelled);
        assert_eq!(budget.active_tokens(), 800);
    }

    #[test]
    fn the_local_reserve_rounds_up() {
        let budget = GenerationTokenBudget::new(10).with_local_reserve_percent(25);
        assert_eq!(budget.capacity_for(InferenceRequestTier::Mesh), 7);
        assert_eq!(budget.capacity_for(InferenceRequestTier::Local), 10);
        let all = GenerationTokenBudget::new(10).with_local_reserve_percent(100);
        assert_eq!(all.capacity_for(InferenceRequestTier::Trusted), 0);
    }
}
