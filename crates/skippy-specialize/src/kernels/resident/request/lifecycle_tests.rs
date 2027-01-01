use super::*;

struct Fake<'a> {
    fed: &'a mut Vec<u32>,
    retired: &'a mut bool,
    fail_select: Option<&'static str>,
    fail_retire: bool,
    text_stop: Option<u32>,
}

impl RequestSession for Fake<'_> {
    fn select(&mut self, index: usize, input: &[u32], _: usize) -> Result<Vec<u32>> {
        if index == 1
            && let Some(site) = self.fail_select
        {
            anyhow::bail!(site);
        }
        self.fed.extend_from_slice(input);
        Ok(vec![self.fed.iter().sum()])
    }

    fn first_published(&mut self, _: &[u32], _: u32) -> Result<()> {
        Ok(())
    }

    fn between_ids(&self) -> Result<()> {
        unreachable!("selections hold one token")
    }

    fn keep_prefix(&mut self, _: usize) -> Result<()> {
        unreachable!("selections hold one token")
    }

    fn selected(&mut self, id: u32) -> Result<bool> {
        Ok(self.text_stop == Some(id))
    }

    fn retire(self, outcome: Option<&Outcome>) -> Result<()> {
        *self.retired = true;
        if let Some(outcome) = outcome {
            ensure!(outcome.past == self.fed.len(), "wrong physical cursor");
        }
        ensure!(!self.fail_retire, "drain failed");
        Ok(())
    }
}

#[test]
fn returns_one_terminal_outcome_without_feeding_the_final_id() {
    let prompt = [2, 3];
    for (termination, ids, history, finish) in [
        (
            Termination::FixedCount,
            &[5, 10, 20][..],
            &[2, 3, 5, 10][..],
            Finish::Length,
        ),
        (
            Termination::StopTokens {
                eos: &[5],
                stop: &[],
            },
            &[5],
            &[2, 3],
            Finish::Eos,
        ),
        (
            Termination::StopTokens {
                eos: &[20],
                stop: &[10],
            },
            &[5, 10],
            &[2, 3, 5],
            Finish::Stop,
        ),
    ] {
        let request = Request::new(&prompt, 3, None, termination).unwrap();
        let mut fed = Vec::new();
        let mut retired = false;
        let outcome = run(
            request,
            Fake {
                fed: &mut fed,
                retired: &mut retired,
                fail_select: None,
                fail_retire: false,
                text_stop: None,
            },
        )
        .unwrap();
        assert!(retired);
        assert_eq!(outcome.ids, ids);
        assert_eq!(outcome.finish, finish);
        assert_eq!(fed, history);
    }
}

#[test]
fn selection_and_drain_errors_retire_without_a_successful_terminal() {
    let request = Request::new(&[2], 3, None, Termination::FixedCount).unwrap();
    for (fail_select, fail_retire, history, error) in [
        (Some("enqueue"), false, &[2][..], "enqueue"),
        (Some("read"), false, &[2][..], "read"),
        (None, true, &[2, 2, 4][..], "drain failed"),
        (
            Some("enqueue"),
            true,
            &[2][..],
            "enqueue; request retirement also failed: drain failed",
        ),
    ] {
        let mut fed = Vec::new();
        let mut retired = false;
        let result = run(
            request,
            Fake {
                fed: &mut fed,
                retired: &mut retired,
                fail_select,
                fail_retire,
                text_stop: None,
            },
        );
        assert_eq!(result.unwrap_err().to_string(), error);
        assert!(retired);
        assert_eq!(fed, history);
    }
}

#[test]
fn selected_text_stop_retires_without_feeding_the_stop_id() {
    let request = Request::new(
        &[2, 3],
        3,
        None,
        Termination::StopTokens {
            eos: &[20],
            stop: &[],
        },
    )
    .unwrap();
    let mut fed = Vec::new();
    let mut retired = false;
    let outcome = run(
        request,
        Fake {
            fed: &mut fed,
            retired: &mut retired,
            fail_select: None,
            fail_retire: false,
            text_stop: Some(10),
        },
    )
    .unwrap();
    assert!(retired);
    assert_eq!(outcome.finish, Finish::Stop);
    assert_eq!(outcome.ids, [5, 10]);
    assert_eq!(fed, [2, 3, 5]);
}

#[test]
fn admission_checks_every_token_and_limit() {
    let bad = u32::try_from(VOCAB).unwrap();
    let fixed = Termination::FixedCount;
    let stop = |eos, stop| Termination::StopTokens { eos, stop };
    for (prompt, limit, mode) in [
        (&[][..], 1, fixed),
        (&[1, bad], 2, fixed),
        (&[1], 0, fixed),
        (&[1], 514, fixed),
        (&[1], usize::MAX, fixed),
        (&[1], 2, stop(&[bad], &[])),
        (&[1], 2, stop(&[], &[bad])),
        (&[1; 32_768], 1, fixed),
    ] {
        assert!(Request::new(prompt, limit, None, mode).is_err());
    }
    assert!(Request::new(&[1; 32_767], 513, None, fixed).is_ok());
}

#[test]
fn a_request_reserves_only_the_rows_it_can_feed() {
    let fixed = Termination::FixedCount;
    let capacity = |rows| Request::new(&[1, 2], 2, NonZeroUsize::new(rows), fixed);
    let admitted = Request::new(&[1, 2], 2, None, fixed).unwrap();
    assert_eq!(
        (admitted.prompt(), admitted.capacity().get()),
        (&[1, 2][..], 3)
    );
    assert_eq!(capacity(40_960).unwrap().capacity().get(), 40_960);
    for rows in [2, 40_961] {
        assert!(capacity(rows).is_err());
    }
}

struct RoundFixture<'a> {
    width: usize,
    base: usize,
    past: usize,
    observed: &'a mut Vec<u32>,
    retired: &'a mut Option<usize>,
    callback_stop: Option<u32>,
    cancel_after: Option<u32>,
}

impl RequestSession for RoundFixture<'_> {
    fn select(&mut self, index: usize, input: &[u32], remaining: usize) -> Result<Vec<u32>> {
        self.base = self.past;
        let count = if index == 0 {
            self.past += input.len();
            1
        } else {
            let count = remaining.min(self.width);
            self.past += count;
            count
        };
        Ok((index..index + count)
            .map(|n| u32::try_from(n + 1).unwrap())
            .collect())
    }
    fn selected(&mut self, id: u32) -> Result<bool> {
        self.observed.push(id);
        Ok(self.callback_stop == Some(id))
    }
    fn first_published(&mut self, _: &[u32], _: u32) -> Result<()> {
        Ok(())
    }
    fn between_ids(&self) -> Result<()> {
        ensure!(
            self.observed.last() != self.cancel_after.as_ref(),
            "cancelled"
        );
        Ok(())
    }
    fn keep_prefix(&mut self, kept: usize) -> Result<()> {
        self.past = self.base + kept;
        Ok(())
    }
    fn retire(self, outcome: Option<&Outcome>) -> Result<()> {
        if let Some(outcome) = outcome {
            assert_eq!(outcome.past, self.past);
        }
        *self.retired = Some(self.past);
        Ok(())
    }
}

#[test]
fn terminal_inside_accepted_round_retires_the_same_prefix_as_single_id_decode() {
    let stop = |eos, stop| Termination::StopTokens { eos, stop };
    for (mode, text_stop, expected, finish) in [
        (stop(&[3], &[]), None, 3, Finish::Eos),
        (stop(&[], &[4]), None, 4, Finish::Stop),
        (Termination::FixedCount, Some(2), 2, Finish::Stop),
        (Termination::FixedCount, None, 6, Finish::Length),
    ] {
        for width in [1, 4] {
            let (mut observed, mut retired) = (Vec::new(), None);
            let request = Request::new(&[8, 9], 6, None, mode).unwrap();
            let outcome = run(
                request,
                RoundFixture {
                    width,
                    base: 0,
                    past: 0,
                    observed: &mut observed,
                    retired: &mut retired,
                    callback_stop: text_stop,
                    cancel_after: None,
                },
            )
            .unwrap();
            assert_eq!(observed, (1..=expected).collect::<Vec<_>>());
            assert_eq!(outcome.ids, observed);
            assert_eq!(outcome.finish, finish);
            assert_eq!(retired, Some(2 + observed.len() - 1));
        }
    }
}

#[test]
fn cancellation_between_accepted_ids_retires_without_observing_the_tail() {
    let (mut observed, mut retired) = (Vec::new(), None);
    let request = Request::new(&[8, 9], 6, None, Termination::FixedCount).unwrap();
    let result = run(
        request,
        RoundFixture {
            width: 4,
            base: 0,
            past: 0,
            observed: &mut observed,
            retired: &mut retired,
            callback_stop: None,
            cancel_after: Some(3),
        },
    );
    assert_eq!(result.unwrap_err().to_string(), "cancelled");
    assert_eq!(observed, [1, 2, 3]);
    assert_eq!(retired, Some(4));
}
