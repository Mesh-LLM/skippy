//! The sessions that hand the worker direct iterations one step at a time:
//! prompts in their chunked prefill and requests generating tokens. Each
//! counts itself in with a guard, so the worker waits for these rather than
//! for every session the runtime holds, and a prompt can size its chunk by
//! the generated tokens that will share its step, or step aside until they
//! are done.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

#[derive(Debug, Default)]
pub(crate) struct DirectSessions {
    prefilling: AtomicUsize,
    generating: AtomicUsize,
    /// Held to check for, and to announce, the moment no session is
    /// generating tokens, so the announcement cannot fall between a waiter's
    /// check and its wait.
    quiet: Mutex<()>,
    quieted: Condvar,
}

impl DirectSessions {
    /// Sessions whose next direct iteration is on its way.
    pub(super) fn expected(&self) -> usize {
        self.prefilling
            .load(Ordering::Relaxed)
            .saturating_add(self.generating.load(Ordering::Relaxed))
    }

    /// Sessions generating tokens.
    pub(super) fn generating(&self) -> usize {
        self.generating.load(Ordering::Relaxed)
    }

    /// Waits up to `timeout` for every session generating tokens to finish.
    /// Whether none is generating.
    pub(super) fn wait_until_none_generating(&self, timeout: Duration) -> bool {
        let quiet = self.quiet.lock().unwrap_or_else(PoisonError::into_inner);
        let (_quiet, waited) = self
            .quieted
            .wait_timeout_while(quiet, timeout, |()| self.generating() > 0)
            .unwrap_or_else(PoisonError::into_inner);
        !waited.timed_out()
    }

    fn counter(&self, role: DirectRole) -> &AtomicUsize {
        match role {
            DirectRole::Prefilling => &self.prefilling,
            DirectRole::Generating => &self.generating,
        }
    }
}

/// What a session hands the worker while its guard lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DirectRole {
    /// Chunks of its prompt.
    Prefilling,
    /// One generated token a step.
    Generating,
}

/// One session's place among the direct ones; it leaves on drop.
#[derive(Debug)]
pub(crate) struct DirectSession {
    sessions: Arc<DirectSessions>,
    role: DirectRole,
}

impl DirectSession {
    pub(super) fn enter(sessions: &Arc<DirectSessions>, role: DirectRole) -> Self {
        sessions.counter(role).fetch_add(1, Ordering::Relaxed);
        Self {
            sessions: Arc::clone(sessions),
            role,
        }
    }
}

impl Drop for DirectSession {
    fn drop(&mut self) {
        let before = self
            .sessions
            .counter(self.role)
            .fetch_sub(1, Ordering::Relaxed);
        if self.role == DirectRole::Generating && before == 1 {
            let _quiet = self
                .sessions
                .quiet
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.sessions.quieted.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DirectRole, DirectSession, DirectSessions};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn sessions_count_while_their_guards_live() {
        let sessions = Arc::new(DirectSessions::default());
        let prompt = DirectSession::enter(&sessions, DirectRole::Prefilling);
        let first = DirectSession::enter(&sessions, DirectRole::Generating);
        let second = DirectSession::enter(&sessions, DirectRole::Generating);
        assert_eq!((sessions.expected(), sessions.generating()), (3, 2));
        drop(prompt);
        drop(first);
        assert_eq!((sessions.expected(), sessions.generating()), (1, 1));
        drop(second);
        assert_eq!(sessions.expected(), 0);
    }

    #[test]
    fn a_wait_ends_when_the_last_generating_session_leaves() {
        let sessions = Arc::new(DirectSessions::default());
        let prompt = DirectSession::enter(&sessions, DirectRole::Prefilling);
        let first = DirectSession::enter(&sessions, DirectRole::Generating);
        let second = DirectSession::enter(&sessions, DirectRole::Generating);
        let leaving = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            drop(first);
            thread::sleep(Duration::from_millis(20));
            drop(second);
        });
        let started = Instant::now();
        assert!(sessions.wait_until_none_generating(Duration::from_secs(30)));
        assert!(started.elapsed() >= Duration::from_millis(40));
        leaving.join().unwrap();
        // A prompt in its prefill never holds the wait up.
        assert_eq!(sessions.expected(), 1);
        drop(prompt);
    }

    #[test]
    fn a_wait_gives_up_at_its_timeout_while_a_session_generates() {
        let sessions = Arc::new(DirectSessions::default());
        let generating = DirectSession::enter(&sessions, DirectRole::Generating);
        assert!(!sessions.wait_until_none_generating(Duration::from_millis(10)));
        drop(generating);
        assert!(sessions.wait_until_none_generating(Duration::ZERO));
    }
}
