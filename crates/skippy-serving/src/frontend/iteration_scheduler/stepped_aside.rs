//! Prompt chunks kept out of the queue while requests generate tokens.
//!
//! A prompt hands each chunk in with how long it may step aside. While any
//! session is generating tokens the worker keeps such a chunk here, where no
//! batch waits for it or takes it, and queues it once none is generating or
//! its time is up. The prompt waits for the chunk's outcome as it does for
//! any chunk, so stepping aside takes no lock and no wait of its own: the
//! worker reads the count of generating sessions each time round its loop.

use super::*;

/// How long an idle worker waits before it reads the generating sessions
/// again. Nothing tells the worker when the last of them leaves, so a chunk
/// can stay aside this much longer than it had to.
const LOOK_AGAIN: Duration = Duration::from_millis(1);

/// One chunk kept aside, and when its time there is up.
struct Kept {
    request: DirectIteration,
    until: Instant,
}

/// The chunks kept aside, oldest first.
#[derive(Default)]
pub(super) struct SteppedAside(Vec<Kept>);

impl SteppedAside {
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn keep(&mut self, request: DirectIteration, until: Instant) {
        self.0.push(Kept { request, until });
    }

    /// Answer every chunk whose request was cancelled or is past its deadline,
    /// so none waits out its time aside, or holds a batch open, for a request
    /// that has ended.
    fn answer_ended(&mut self) {
        self.0 = std::mem::take(&mut self.0)
            .into_iter()
            .filter_map(|kept| match kept.request.ensure_active() {
                Ok(()) => Some(kept),
                Err(error) => {
                    kept.request.reply.send(Err(error));
                    None
                }
            })
            .collect();
    }

    /// The chunks to queue at `now`, oldest first: every one when no session
    /// is generating tokens, otherwise those whose time is up. Each records
    /// how long it was aside, and waits in the queue from `now`.
    fn release(&mut self, generating: usize, now: Instant) -> Vec<DirectIteration> {
        let (due, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.0)
            .into_iter()
            .partition(|kept| generating == 0 || now >= kept.until);
        self.0 = kept;
        due.into_iter()
            .map(|Kept { mut request, .. }| {
                request.stepped_aside = now.saturating_duration_since(request.enqueued_at);
                request.enqueued_at = now;
                request
            })
            .collect()
    }

    /// How long an idle worker may wait before it looks again; `None` with
    /// no chunk aside.
    pub(super) fn look_again_in(&self, now: Instant) -> Option<Duration> {
        self.0
            .iter()
            .map(|kept| kept.until.saturating_duration_since(now))
            .min()
            .map(|due| due.min(LOOK_AGAIN))
    }

    /// Every chunk aside, for the caller to answer.
    pub(super) fn take_all(&mut self) -> Vec<DirectIteration> {
        std::mem::take(&mut self.0)
            .into_iter()
            .map(|kept| kept.request)
            .collect()
    }
}

impl SchedulerWorker {
    /// Take a direct iteration a session handed in: into the queue, or aside
    /// when it is a prompt's chunk that may wait and a session is generating
    /// tokens.
    pub(super) fn accept_direct_iteration(&mut self, request: DirectIteration) {
        let step_aside = request.step_aside;
        match step_aside {
            StepAside::Until(until)
                if self.direct_sessions.generating() > 0 && Instant::now() < until =>
            {
                self.stepped_aside.keep(request, until);
            }
            StepAside::Never | StepAside::Until(_) => self.direct_iterations.push_back(request),
        }
    }

    /// Answer the chunks aside whose request has ended, and queue those whose
    /// time aside is over.
    pub(super) fn release_stepped_aside(&mut self) {
        if self.stepped_aside.is_empty() {
            return;
        }
        self.stepped_aside.answer_ended();
        let due = self
            .stepped_aside
            .release(self.direct_sessions.generating(), Instant::now());
        self.direct_iterations.extend(due);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(session: &str, handed_in: Instant) -> DirectIteration {
        let mut request = super::super::tests::direct_iteration(session, 4);
        request.enqueued_at = handed_in;
        request
    }

    #[test]
    fn a_chunk_stays_aside_while_a_session_generates_and_its_time_is_not_up() {
        let handed_in = Instant::now();
        let mut aside = SteppedAside::default();
        aside.keep(
            chunk("prompt", handed_in),
            handed_in + Duration::from_secs(2),
        );

        assert!(
            aside
                .release(1, handed_in + Duration::from_secs(1))
                .is_empty()
        );
        assert_eq!(aside.len(), 1);
    }

    #[test]
    fn every_chunk_is_queued_once_no_session_generates() {
        let handed_in = Instant::now();
        let mut aside = SteppedAside::default();
        aside.keep(
            chunk("first", handed_in),
            handed_in + Duration::from_secs(2),
        );
        aside.keep(
            chunk("second", handed_in),
            handed_in + Duration::from_secs(4),
        );
        let now = handed_in + Duration::from_millis(300);

        let due = aside.release(0, now);

        assert_eq!(
            due.iter()
                .map(|request| request.session_id.as_str())
                .collect::<Vec<_>>(),
            ["first", "second"]
        );
        assert!(
            due.iter()
                .all(|request| request.stepped_aside == Duration::from_millis(300))
        );
        // Its wait in the queue starts when it joins it.
        assert!(due.iter().all(|request| request.enqueued_at == now));
        assert!(aside.is_empty());
    }

    #[test]
    fn a_chunk_is_queued_when_its_time_is_up_though_a_session_generates() {
        let handed_in = Instant::now();
        let mut aside = SteppedAside::default();
        aside.keep(
            chunk("short", handed_in),
            handed_in + Duration::from_secs(1),
        );
        aside.keep(chunk("long", handed_in), handed_in + Duration::from_secs(3));

        let due = aside.release(2, handed_in + Duration::from_secs(1));

        assert_eq!(due.len(), 1);
        assert_eq!(due[0].session_id, "short");
        assert_eq!(due[0].stepped_aside, Duration::from_secs(1));
        assert_eq!(aside.len(), 1);
    }

    #[test]
    fn a_chunk_whose_request_has_ended_is_answered_where_it_is() {
        let handed_in = Instant::now();
        let mut aside = SteppedAside::default();
        let (reply, result) = std_mpsc::sync_channel(1);
        let mut ended = chunk("ended", handed_in);
        ended.deadline = Some(handed_in);
        ended.reply = reply.into();
        aside.keep(ended, handed_in + Duration::from_secs(60));
        aside.keep(
            chunk("active", handed_in),
            handed_in + Duration::from_secs(60),
        );

        aside.answer_ended();

        assert!(result.try_recv().unwrap().is_err());
        assert_eq!(aside.len(), 1);
        assert!(aside.release(1, handed_in).is_empty());
    }

    #[test]
    fn an_idle_worker_looks_again_soon_and_no_later_than_a_chunk_is_due() {
        let now = Instant::now();
        let mut aside = SteppedAside::default();
        assert_eq!(aside.look_again_in(now), None);

        aside.keep(chunk("prompt", now), now + Duration::from_secs(2));
        assert_eq!(aside.look_again_in(now), Some(LOOK_AGAIN));
        assert_eq!(
            aside.look_again_in(now + Duration::from_secs(3)),
            Some(Duration::ZERO)
        );

        aside.keep(chunk("due", now), now + LOOK_AGAIN / 2);
        assert_eq!(aside.look_again_in(now), Some(LOOK_AGAIN / 2));
    }

    #[test]
    fn taking_every_chunk_leaves_none_aside() {
        let now = Instant::now();
        let mut aside = SteppedAside::default();
        aside.keep(chunk("first", now), now + Duration::from_secs(2));
        aside.keep(chunk("second", now), now + Duration::from_secs(2));

        assert_eq!(aside.take_all().len(), 2);
        assert!(aside.is_empty());
    }
}
