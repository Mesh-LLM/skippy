//! Running a component's independent layer conversions across the cores.
//!
//! A layer's conversion reads and writes only its own streams, so the archive
//! codec hands layers to a shared work queue one at a time. A slow core takes
//! fewer layers instead of delaying every later one.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use std::thread::{self, available_parallelism};

/// Runs `work` for every job, on the calling thread and on as many helper
/// threads as there are cores, taking jobs from a shared queue.
pub(super) fn run<J, F>(jobs: Vec<J>, work: F)
where
    J: Send,
    F: Fn(J) + Sync,
{
    let threads = available_parallelism()
        .map_or(1, usize::from)
        .min(jobs.len());
    let queue = Mutex::new(jobs.into_iter().collect::<VecDeque<J>>());
    thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|| {
                while let Some(job) = take(&queue) {
                    work(job);
                }
            });
        }
        while let Some(job) = take(&queue) {
            work(job);
        }
    });
}

/// Takes the next queued job; a panic in a worker must not stall the others.
fn take<J>(queue: &Mutex<VecDeque<J>>) -> Option<J> {
    queue
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pop_front()
}

/// Splits `bytes` along the given disjoint ranges and returns the part of
/// each range at its own index, whatever order the ranges are in. The ranges
/// must not overlap: overlapping parts would alias each other.
pub(super) fn split_disjoint<'a>(
    bytes: &'a mut [u8],
    ranges: &[Range<usize>],
) -> Vec<&'a mut [u8]> {
    let mut order: Vec<usize> = (0..ranges.len()).collect();
    order.sort_by_key(|index| ranges[*index].start);
    let mut slots: Vec<Option<&mut [u8]>> = (0..ranges.len()).map(|_| None).collect();
    let mut rest = bytes;
    let mut consumed = 0;
    for index in order {
        let range = &ranges[index];
        assert!(
            range.start >= consumed && range.end >= range.start,
            "ranges overlap or exceed the buffer: {range:?} after {consumed}"
        );
        let (_, after) = rest.split_at_mut(range.start - consumed);
        let (part, tail) = after.split_at_mut(range.end - range.start);
        slots[index] = Some(part);
        rest = tail;
        consumed = range.end;
    }
    slots
        .into_iter()
        .map(|slot| slot.expect("every range has a part"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_ranges_yield_disjoint_parts() {
        let mut bytes = *b"abcdefghij";
        // Out of order, with a part that starts where another ends.
        let ranges = [6..9, 3..4, 9..10, 1..3];
        let parts: Vec<String> = split_disjoint(&mut bytes, &ranges)
            .iter()
            .map(|part| String::from_utf8(part.to_vec()).expect("text"))
            .collect();
        assert_eq!(parts, ["ghi", "d", "j", "bc"]);
    }

    #[test]
    fn every_job_runs_exactly_once_across_the_workers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        for count in [0, 1, 2, 7, 200] {
            let seen = AtomicUsize::new(0);
            let jobs: Vec<usize> = (0..count).collect();
            run(jobs, |job| {
                seen.fetch_add(job + 1, Ordering::Relaxed);
            });
            // Each job adds its own number plus one, so a repeated or a
            // skipped job would change the total.
            assert_eq!(seen.load(Ordering::Relaxed), count * (count + 1) / 2);
        }
    }
}
