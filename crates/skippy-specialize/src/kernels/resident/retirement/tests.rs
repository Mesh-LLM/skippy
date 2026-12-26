use super::*;
use std::{
    cell::{Cell, RefCell},
    panic::{AssertUnwindSafe, catch_unwind},
};

#[test]
fn a_cancelled_waiter_cannot_take_an_idle_or_busy_lane() {
    let lane = Lane::default();
    let queued = Cell::new(false);
    let active = lane.enter(&|| false).unwrap();
    let cancelled = || queued.get();
    assert!(lane.enter(&cancelled).is_err());
    queued.set(true);
    assert!(lane.enter(&cancelled).err().unwrap().is::<Cancelled>());
    drop(active);
    assert!(lane.enter(&cancelled).err().unwrap().is::<Cancelled>());
    assert!(lane.available());
}

struct Owner<'a>(&'a RefCell<Vec<&'static str>>, &'a Lane);

impl Drop for Owner<'_> {
    fn drop(&mut self) {
        assert!(
            self.1.enter(&|| false).is_err(),
            "released before dropping an owner"
        );
        self.0.borrow_mut().push("owner drop");
    }
}

#[test]
fn failed_drain_stops_the_worker_without_releasing_admission() {
    let lane = Lane::default();
    let events = RefCell::new(Vec::new());
    let lease = lane.enter(&|| false).unwrap();
    let owner = Owner(&events, &lane);
    let mut drain = Drain::new(&lane, || {
        assert!(!lane.available());
        assert!(events.borrow().is_empty());
        events.borrow_mut().push("drain failed");
        anyhow::bail!("device completion unknown")
    });
    assert!(drain.finish().is_err());
    drop(drain);
    drop(owner);
    drop(lease);
    assert_eq!(*events.borrow(), ["drain failed", "owner drop"]);
    assert!(lane.enter(&|| false).is_err());
}

#[test]
fn unwind_drains_before_dropping_owners_and_releasing_admission() {
    let lane = Lane::default();
    let events = RefCell::new(Vec::new());
    let unwind = catch_unwind(AssertUnwindSafe(|| {
        let lease = lane.enter(&|| false).unwrap();
        let _active = (
            Drain::new(&lane, || {
                assert!(lane.enter(&|| false).is_err());
                events.borrow_mut().push("drained");
                Ok(())
            }),
            Owner(&events, &lane),
            lease,
        );
        panic!("in-flight selection panicked");
    }));
    assert!(unwind.is_err());
    assert_eq!(*events.borrow(), ["drained", "owner drop"]);
    assert!(lane.enter(&|| false).is_ok());
}
