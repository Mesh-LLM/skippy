//! Installing a process-wide observer must not affect other ANE tests.
use skippy_ane::{SpanObserver, set_span_observer, trace_span};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<(&'static str, u64)>>>);

impl SpanObserver for Recorder {
    fn enter(&self, name: &'static str) -> u64 {
        self.0.lock().unwrap().push((name, 10));
        10
    }

    fn exit(&self, token: u64) {
        self.0.lock().unwrap().push(("exit", token));
    }
}

#[test]
fn set_span_observer_installs_first_observer_once() {
    let recorder = Recorder::default();
    assert!(set_span_observer(Box::new(recorder.clone())));
    assert!(!set_span_observer(Box::new(Recorder::default())));
    assert_eq!(trace_span("ane.dflash.coreml_predict", || 99), 99);
    assert_eq!(
        *recorder.0.lock().unwrap(),
        vec![("ane.dflash.coreml_predict", 10), ("exit", 10)]
    );
}
