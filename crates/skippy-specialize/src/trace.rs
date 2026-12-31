//! What an engine reports about a request besides its tokens.
use serde::Serialize;

/// How a request went. It is filled in as far as the request came, also when it fails.
#[derive(Debug, Default, Serialize)]
pub struct GenerationTrace {
    /// Rows that the target had fed at the end.
    pub final_cursor: Option<usize>,
    /// Time to the first token, with the draft's prompt when that comes first.
    pub prefill_ns: Option<u64>,
    pub decode_ns: Option<u64>,
    pub drain_ns: Option<u64>,
    /// Whether the device finished and released the request.
    pub drained: bool,
    /// Set once the draft has read the prompt after the first token was published.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub early_draft: Option<EarlyDraftTrace>,
    /// Set for engines that launch verifies from graphs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round_graph: Option<RoundGraphTrace>,
}

/// Time from the return of the first token's callback to the start and the end of the
/// draft's prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct EarlyDraftTrace {
    pub callback_to_start_ns: u64,
    pub callback_to_end_ns: u64,
}

/// How the verifies of one request were launched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RoundGraphTrace {
    /// Verifies that were captured, then launched as graphs.
    pub captures: usize,
    /// Later verifies launched as the same graphs.
    pub replays: usize,
    /// Nodes rewritten for the replays.
    pub parameter_updates: usize,
    /// Captures whose nodes did not match their launches.
    pub verification_failures: usize,
    /// Verifies launched eagerly because they had fewer rows than a full one.
    pub rows: usize,
    /// Verifies launched eagerly because their history was too short.
    pub reader: usize,
    /// Verifies launched eagerly because the capture did not match.
    pub unverified: usize,
    /// Host time to capture.
    pub capture_ns: u64,
    /// Host time to split and instantiate the graphs.
    pub instantiate_ns: u64,
    /// Host time to compare the captured nodes with their launches.
    pub verify_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_requests_that_draft_early_or_from_graphs_report_it() {
        let mut trace = GenerationTrace {
            final_cursor: Some(9),
            drained: true,
            ..GenerationTrace::default()
        };
        let plain = json!({
            "final_cursor": 9,
            "prefill_ns": null,
            "decode_ns": null,
            "drain_ns": null,
            "drained": true,
        });
        assert_eq!(serde_json::to_value(&trace).unwrap(), plain);
        trace.early_draft = Some(EarlyDraftTrace {
            callback_to_start_ns: 1,
            callback_to_end_ns: 2,
        });
        trace.round_graph = Some(RoundGraphTrace {
            captures: 1,
            replays: 61,
            ..RoundGraphTrace::default()
        });
        let value = serde_json::to_value(&trace).unwrap();
        assert_eq!(
            value["early_draft"],
            json!({"callback_to_start_ns": 1, "callback_to_end_ns": 2})
        );
        assert_eq!(value["round_graph"]["captures"], 1);
        assert_eq!(value["round_graph"]["replays"], 61);
    }
}
