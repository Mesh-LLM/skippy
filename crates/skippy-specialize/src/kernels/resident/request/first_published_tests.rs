use super::super::retirement::{self, Cancelled};
use super::*;
use std::cell::Cell;

/// Records consumer and hook order; the hook stands in for the draft bootstrap.
struct Early<'a> {
    events: &'a mut Vec<String>,
    retired: &'a mut Option<bool>,
    fail_selected: bool,
    callback_stop: bool,
    fail_hook: bool,
}

impl RequestSession for Early<'_> {
    fn select(&mut self, index: usize, input: &[u32], _: usize) -> Result<Vec<u32>> {
        self.events.push(format!("select {index} {input:?}"));
        Ok(vec![u32::try_from(index).unwrap() + 7])
    }

    fn selected(&mut self, id: u32) -> Result<bool> {
        self.events.push(format!("selected {id}"));
        ensure!(!self.fail_selected, "consumer failed");
        Ok(self.callback_stop)
    }

    fn first_published(&mut self, prompt: &[u32], id: u32) -> Result<()> {
        self.events.push(format!("bootstrap {prompt:?} {id}"));
        ensure!(!self.fail_hook, "bootstrap failed");
        Ok(())
    }

    fn between_ids(&self) -> Result<()> {
        unreachable!("selections hold one token")
    }

    fn keep_prefix(&mut self, _: usize) -> Result<()> {
        unreachable!("selections hold one token")
    }

    fn retire(self, outcome: Option<&Outcome>) -> Result<()> {
        *self.retired = Some(outcome.is_some());
        Ok(())
    }
}

fn run_early(
    limit: usize,
    termination: Termination<'_>,
    fail_selected: bool,
    callback_stop: bool,
    fail_hook: bool,
) -> (Result<Outcome>, Vec<String>, Option<bool>) {
    let (mut events, mut retired) = (Vec::new(), None);
    let request = Request::new(&[2, 3], limit, None, termination).unwrap();
    let result = run(
        request,
        Early {
            events: &mut events,
            retired: &mut retired,
            fail_selected,
            callback_stop,
            fail_hook,
        },
    );
    (result, events, retired)
}

#[test]
fn hook_follows_the_first_consumer_callback_once_before_the_next_selection() {
    let (outcome, events, retired) = run_early(3, Termination::FixedCount, false, false, false);
    assert_eq!(outcome.unwrap().ids, [7, 8, 9]);
    assert_eq!(
        events,
        [
            "select 0 [2, 3]",
            "selected 7",
            "bootstrap [2, 3] 7",
            "select 1 [7]",
            "selected 8",
            "select 2 [8]",
            "selected 9",
        ]
    );
    assert_eq!(retired, Some(true));
}

#[test]
fn terminal_first_id_still_runs_the_hook_for_length_eos_and_callback_stop() {
    let eos = Termination::StopTokens {
        eos: &[7],
        stop: &[],
    };
    let stop = Termination::StopTokens {
        eos: &[],
        stop: &[7],
    };
    for (limit, termination, callback_stop, finish) in [
        (1, Termination::FixedCount, false, Finish::Length),
        (3, eos, false, Finish::Eos),
        (3, stop, false, Finish::Stop),
        (3, Termination::FixedCount, true, Finish::Stop),
    ] {
        let (outcome, events, retired) = run_early(limit, termination, false, callback_stop, false);
        let outcome = outcome.unwrap();
        assert_eq!((outcome.ids, outcome.finish), (vec![7], finish));
        assert_eq!(
            events,
            ["select 0 [2, 3]", "selected 7", "bootstrap [2, 3] 7"]
        );
        assert_eq!(retired, Some(true));
    }
}

/// Cancels from the first consumer; the hook checks for it as the bootstrap does.
struct Cancelling<'a> {
    events: &'a mut Vec<String>,
    retired: &'a mut Option<bool>,
    cancel: &'a Cell<bool>,
    fail_selected: bool,
}

impl RequestSession for Cancelling<'_> {
    fn select(&mut self, index: usize, _: &[u32], _: usize) -> Result<Vec<u32>> {
        self.events.push(format!("select {index}"));
        Ok(vec![7])
    }

    fn selected(&mut self, id: u32) -> Result<bool> {
        self.events.push(format!("selected {id}"));
        self.cancel.set(true);
        ensure!(!self.fail_selected, "consumer failed");
        Ok(false)
    }

    fn first_published(&mut self, _prompt: &[u32], id: u32) -> Result<()> {
        self.events.push(format!("bootstrap {id}"));
        retirement::check(&|| self.cancel.get())
    }

    fn between_ids(&self) -> Result<()> {
        unreachable!("selections hold one token")
    }

    fn keep_prefix(&mut self, _: usize) -> Result<()> {
        unreachable!("selections hold one token")
    }

    fn retire(self, outcome: Option<&Outcome>) -> Result<()> {
        *self.retired = Some(outcome.is_some());
        anyhow::bail!("drain failed")
    }
}

#[test]
fn first_consumer_cancellation_stops_in_the_hook_and_keeps_the_cancelled_cause() {
    for fail_selected in [false, true] {
        let (mut events, mut retired, cancel) = (Vec::new(), None, Cell::new(false));
        let request = Request::new(&[2, 3], 3, None, Termination::FixedCount).unwrap();
        let session = Cancelling {
            events: &mut events,
            retired: &mut retired,
            cancel: &cancel,
            fail_selected,
        };
        let error = run(request, session).unwrap_err();
        assert_eq!(retired, Some(false));
        let message = format!("{error:#}");
        assert!(message.contains("request retirement also failed: drain failed"));
        if fail_selected {
            assert!(error.downcast_ref::<Cancelled>().is_none());
            assert!(message.contains("consumer failed"));
            assert_eq!(events, ["select 0", "selected 7"]);
        } else {
            assert!(error.downcast_ref::<Cancelled>().is_some());
            assert_eq!(events, ["select 0", "selected 7", "bootstrap 7"]);
        }
    }
}

#[test]
fn consumer_failure_skips_the_hook_and_hook_failure_retires_unsuccessfully() {
    let (result, events, retired) = run_early(3, Termination::FixedCount, true, false, false);
    assert_eq!(result.unwrap_err().to_string(), "consumer failed");
    assert_eq!(events, ["select 0 [2, 3]", "selected 7"]);
    assert_eq!(retired, Some(false));

    let (result, events, retired) = run_early(3, Termination::FixedCount, false, false, true);
    assert_eq!(result.unwrap_err().to_string(), "bootstrap failed");
    assert_eq!(
        events,
        ["select 0 [2, 3]", "selected 7", "bootstrap [2, 3] 7"]
    );
    assert_eq!(retired, Some(false));
}
