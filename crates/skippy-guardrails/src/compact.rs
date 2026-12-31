use serde_json::Value;

pub const MESH_COMPACT_FIELD: &str = "mesh_compact";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionOverride {
    Unset,
    Enabled,
    Disabled,
    InvalidType,
}

impl CompactionOverride {
    pub fn from_value(value: Option<&Value>) -> Self {
        match value {
            None => Self::Unset,
            Some(Value::Bool(true)) => Self::Enabled,
            Some(Value::Bool(false)) => Self::Disabled,
            Some(_) => Self::InvalidType,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionConfig {
    pub enabled: bool,
    pub context_limit_tokens: Option<usize>,
    pub trigger_ratio_percent: u8,
    pub target_ratio_percent: u8,
    pub allow_reasoning_drop: bool,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            context_limit_tokens: None,
            trigger_ratio_percent: 90,
            target_ratio_percent: 80,
            allow_reasoning_drop: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompactionRequest {
    pub messages: Vec<Value>,
    pub override_value: CompactionOverride,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionDecision {
    Disabled,
    BelowThreshold,
    NoReduction,
    Compacted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionReport {
    pub decision: CompactionDecision,
    pub estimated_tokens_before: usize,
    pub estimated_tokens_after: usize,
    pub messages_before: usize,
    pub messages_after: usize,
    pub dropped_nudges: usize,
    pub dropped_tool_results: usize,
    pub dropped_reasoning: usize,
    pub warning_injected: bool,
}

pub fn compact_messages(
    request: CompactionRequest,
    config: CompactionConfig,
) -> (Vec<Value>, CompactionReport) {
    let before_tokens = estimate_messages_tokens(&request.messages);
    let mut report = CompactionReport {
        decision: CompactionDecision::Disabled,
        estimated_tokens_before: before_tokens,
        estimated_tokens_after: before_tokens,
        messages_before: request.messages.len(),
        messages_after: request.messages.len(),
        dropped_nudges: 0,
        dropped_tool_results: 0,
        dropped_reasoning: 0,
        warning_injected: false,
    };

    if !should_compact(&request, &config, before_tokens) {
        report.decision =
            if config.enabled || matches!(request.override_value, CompactionOverride::Enabled) {
                CompactionDecision::BelowThreshold
            } else {
                CompactionDecision::Disabled
            };
        return (request.messages, report);
    }

    let target_tokens = target_tokens(&config, before_tokens);
    let mut messages = request.messages;
    report.dropped_nudges = drop_old_retry_nudges(&mut messages);
    let estimated_tokens = estimate_messages_tokens(&messages);
    if estimated_tokens > target_tokens {
        report.dropped_tool_results =
            drop_old_tool_results(&mut messages, estimated_tokens, target_tokens);
    }
    if config.allow_reasoning_drop && estimate_messages_tokens(&messages) > target_tokens {
        report.dropped_reasoning = strip_reasoning_fields(&mut messages);
    }
    if report.dropped_nudges + report.dropped_tool_results + report.dropped_reasoning > 0 {
        inject_compaction_warning(&mut messages);
        report.warning_injected = true;
        report.decision = CompactionDecision::Compacted;
    } else {
        report.decision = CompactionDecision::NoReduction;
    }
    report.estimated_tokens_after = estimate_messages_tokens(&messages);
    report.messages_after = messages.len();
    (messages, report)
}

pub fn estimate_message_tokens(message: &Value) -> usize {
    // Estimate compactable text only. Encoded media bytes and image URLs are
    // not text tokens; the runtime owns the actual multimodal context limit.
    let chars = message.as_object().map_or_else(
        || estimate_value_chars(message),
        |object| {
            object
                .iter()
                .map(|(key, value)| {
                    if key == "content" {
                        estimate_content_chars(value)
                    } else {
                        estimate_value_chars(value)
                    }
                })
                .sum()
        },
    );
    chars / 4 + 1
}

fn estimate_content_chars(content: &Value) -> usize {
    let Value::Array(parts) = content else {
        return estimate_value_chars(content);
    };
    parts
        .iter()
        .map(|part| {
            if matches!(
                part.get("type").and_then(Value::as_str),
                Some("image_url" | "input_image" | "input_audio")
            ) {
                0
            } else {
                estimate_value_chars(part)
            }
        })
        .sum()
}

fn estimate_messages_tokens(messages: &[Value]) -> usize {
    messages.iter().map(estimate_message_tokens).sum()
}

fn should_compact(
    request: &CompactionRequest,
    config: &CompactionConfig,
    estimated_tokens: usize,
) -> bool {
    if matches!(request.override_value, CompactionOverride::Disabled) {
        return false;
    }
    if !config.enabled && !matches!(request.override_value, CompactionOverride::Enabled) {
        return false;
    }
    let Some(limit) = config.context_limit_tokens else {
        return matches!(request.override_value, CompactionOverride::Enabled);
    };
    estimated_tokens >= percent_of(limit, config.trigger_ratio_percent)
}

fn target_tokens(config: &CompactionConfig, fallback: usize) -> usize {
    config
        .context_limit_tokens
        .map(|limit| percent_of(limit, config.target_ratio_percent))
        .unwrap_or(fallback.saturating_mul(80) / 100)
}

fn percent_of(value: usize, percent: u8) -> usize {
    value.saturating_mul(percent as usize) / 100
}

fn estimate_value_chars(value: &Value) -> usize {
    match value {
        Value::String(value) => value.len(),
        Value::Array(values) => values.iter().map(estimate_value_chars).sum(),
        Value::Object(object) => object.values().map(estimate_value_chars).sum(),
        _ => value.to_string().len(),
    }
}

/// How a guardrail retry instruction starts and ends, and the sentence before
/// its end. Compaction recognizes an old instruction by them.
const RETRY_NUDGE_START: &str = "Your previous reply";
pub const RETRY_NUDGE_END: &str = "Do not add extra text.";
pub const RETRY_TEXT_CONTRACT: &str =
    "Reply with normal assistant text and do not make a tool call.";
pub const RETRY_TOOL_CONTRACT: &str = "Reply with exactly one valid tool call using only the provided tools and valid JSON arguments.";
pub const RETRY_STRUCTURED_CONTRACT: &str = "Reply with exactly one valid structured-output tool call whose JSON arguments satisfy the requested schema.";
const RETRY_CONTRACTS: [&str; 3] = [
    RETRY_TEXT_CONTRACT,
    RETRY_TOOL_CONTRACT,
    RETRY_STRUCTURED_CONTRACT,
];

/// Drops the retry messages before the last user message, and returns how many.
/// The model still has to answer the last one, and a retry of the guardrails
/// starts it with the same text, in front of what the user asked.
fn drop_old_retry_nudges(messages: &mut Vec<Value>) -> usize {
    let messages_before = messages.len();
    let last_user = messages.iter().rposition(is_user_message).unwrap_or(0);
    let mut index = 0;
    messages.retain(|message| {
        let old = index < last_user;
        index += 1;
        !(old && is_retry_nudge_message(message))
    });
    messages_before - messages.len()
}

fn is_user_message(message: &Value) -> bool {
    message.get("role").and_then(Value::as_str) == Some("user")
}

/// Whether a user message holds a retry instruction and nothing else. Other
/// messages, such as the result of reading a file, may quote one.
fn is_retry_nudge_message(message: &Value) -> bool {
    is_user_message(message)
        && message
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|content| {
                content.starts_with(RETRY_NUDGE_START)
                    && content
                        .strip_suffix(RETRY_NUDGE_END)
                        .map(str::trim_end)
                        .is_some_and(|content| {
                            RETRY_CONTRACTS
                                .iter()
                                .any(|contract| content.ends_with(contract))
                        })
            })
}

/// Drops tool results from the oldest on, until `estimated_tokens`, the estimate
/// of `messages`, reaches `target_tokens`, and returns how many. The results of the last tool call
/// stay until the model has answered them.
fn drop_old_tool_results(
    messages: &mut Vec<Value>,
    mut estimated_tokens: usize,
    target_tokens: usize,
) -> usize {
    let messages_before = messages.len();
    // An answer has no tool calls. Once there is one, all the results are old.
    let last_call = messages
        .iter()
        .rposition(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
        .filter(|last| has_tool_calls(&messages[*last]))
        .unwrap_or(messages_before);
    let mut index = 0;
    messages.retain(|message| {
        let droppable = index < last_call && is_tool_result_message(message);
        index += 1;
        if !droppable || estimated_tokens <= target_tokens {
            return true;
        }
        estimated_tokens = estimated_tokens.saturating_sub(estimate_message_tokens(message));
        false
    });
    messages_before.saturating_sub(messages.len())
}

fn is_tool_result_message(message: &Value) -> bool {
    matches!(message.get("role").and_then(Value::as_str), Some("tool"))
}

fn has_tool_calls(message: &Value) -> bool {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
}

fn strip_reasoning_fields(messages: &mut [Value]) -> usize {
    let mut dropped = 0;
    for message in messages {
        if let Some(object) = message.as_object_mut()
            && (object.remove("reasoning_content").is_some()
                || object.remove("reasoning").is_some()
                || object.remove("thinking").is_some())
        {
            dropped += 1;
        }
    }
    dropped
}

const COMPACTION_WARNING: &str = "Context was compacted before this turn: retry nudges, old tool results, or hidden reasoning may have been removed. Use the remaining messages as authoritative.";

/// Tells the model what was removed, at the end of the first system message:
/// some chat templates reject a second one. Without a system message, the
/// warning becomes one.
fn inject_compaction_warning(messages: &mut Vec<Value>) {
    let system = messages
        .iter_mut()
        .filter(|message| {
            matches!(
                message.get("role").and_then(Value::as_str),
                Some("system" | "developer")
            )
        })
        .find_map(Value::as_object_mut);
    let Some(system) = system else {
        messages.insert(
            0,
            serde_json::json!({"role": "system", "content": COMPACTION_WARNING}),
        );
        return;
    };
    match system.get_mut("content") {
        Some(Value::String(text)) if !text.is_empty() => {
            text.push_str("\n\n");
            text.push_str(COMPACTION_WARNING);
        }
        Some(Value::Array(parts)) => {
            parts.push(serde_json::json!({"type": "text", "text": COMPACTION_WARNING}));
        }
        _ => {
            system.insert("content".to_string(), COMPACTION_WARNING.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_shaped_tool_arguments_and_plain_text_still_count() {
        let payload = "A".repeat(64_000);
        for message in [
            serde_json::json!({"role":"assistant","tool_calls":[{"function":{"arguments":{"type":"image_url","image_url":{"url":payload}}}}]}),
            serde_json::json!({"role":"user","content":[{"type":"text","text":payload}]}),
        ] {
            assert!(estimate_message_tokens(&message) >= 16_000);
        }
    }

    #[test]
    fn encoded_media_does_not_trigger_text_compaction() {
        for part in [
            serde_json::json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}", "A".repeat(64_000))}}),
            serde_json::json!({"type":"input_audio","input_audio":{"data":"A".repeat(64_000),"format":"wav"}}),
        ] {
            let messages = vec![
                serde_json::json!({"role":"user","content":[{"type":"text","text":"Describe this."},part]}),
            ];
            let (actual, report) = compact_messages(
                CompactionRequest {
                    messages: messages.clone(),
                    override_value: CompactionOverride::Unset,
                },
                CompactionConfig {
                    enabled: true,
                    context_limit_tokens: Some(2048),
                    ..Default::default()
                },
            );
            assert_eq!(actual, messages);
            assert_eq!(report.decision, CompactionDecision::BelowThreshold);
            assert!(!report.warning_injected);
        }
    }

    #[test]
    fn unsuccessful_compaction_preserves_the_prompt_even_when_forced() {
        for override_value in [CompactionOverride::Unset, CompactionOverride::Enabled] {
            let messages = vec![serde_json::json!({"role":"user","content":"x".repeat(10_000)})];
            let (actual, report) = compact_messages(
                CompactionRequest {
                    messages: messages.clone(),
                    override_value,
                },
                CompactionConfig {
                    enabled: true,
                    context_limit_tokens: Some(2048),
                    ..Default::default()
                },
            );
            assert_eq!(actual, messages);
            assert_eq!(report.decision, CompactionDecision::NoReduction);
            assert!(!report.warning_injected);
        }
    }

    #[test]
    fn disabled_config_passes_through() {
        let messages = vec![serde_json::json!({"role":"user","content":"hi"})];
        let (compacted, report) = compact_messages(
            CompactionRequest {
                messages: messages.clone(),
                override_value: CompactionOverride::Unset,
            },
            CompactionConfig::default(),
        );
        assert_eq!(compacted, messages);
        assert_eq!(report.decision, CompactionDecision::Disabled);
    }

    #[test]
    fn forced_compaction_drops_tool_results_and_injects_warning() {
        let messages = vec![
            serde_json::json!({"role":"tool","content":"large result"}),
            serde_json::json!({"role":"user","content":"next"}),
        ];
        let (compacted, report) = compact_messages(
            CompactionRequest {
                messages,
                override_value: CompactionOverride::Enabled,
            },
            CompactionConfig::default(),
        );
        assert_eq!(report.decision, CompactionDecision::Compacted);
        assert_eq!(report.dropped_tool_results, 1);
        assert_eq!(compacted[0]["role"], "system");
    }

    /// A tool call `id` and its result, of about `characters / 4` tokens.
    fn tool_turn(id: &str, characters: usize) -> [Value; 2] {
        [
            serde_json::json!({"role":"assistant","content":"","tool_calls":[{"id":id,"type":"function","function":{"name":"read_file","arguments":"{}"}}]}),
            serde_json::json!({"role":"tool","tool_call_id":id,"content":"x".repeat(characters)}),
        ]
    }

    /// Compacts as a server with 2048 tokens of context does: from 1843
    /// estimated tokens, down to 1638.
    fn compact(messages: &[Value]) -> (Vec<Value>, CompactionReport) {
        compact_messages(
            CompactionRequest {
                messages: messages.to_vec(),
                override_value: CompactionOverride::Unset,
            },
            CompactionConfig {
                enabled: true,
                context_limit_tokens: Some(2048),
                ..Default::default()
            },
        )
    }

    fn tool_result_ids(messages: &[Value]) -> Vec<&str> {
        messages
            .iter()
            .filter(|message| is_tool_result_message(message))
            .filter_map(|message| message["tool_call_id"].as_str())
            .collect()
    }

    #[test]
    fn results_of_the_last_tool_call_are_kept() {
        let question = serde_json::json!({"role":"user","content":"What does it say?"});
        let mut messages = vec![question.clone()];
        messages.extend(tool_turn("only", 7_600));
        let (actual, report) = compact(&messages);
        assert_eq!(actual, messages);
        assert_eq!(report.decision, CompactionDecision::NoReduction);

        // Both results of a parallel call, however large they are.
        let mut messages = vec![question];
        messages.extend(tool_turn("old", 4_000));
        messages.extend(tool_turn("first", 4_000));
        messages.push(
            serde_json::json!({"role":"tool","tool_call_id":"second","content":"x".repeat(4_000)}),
        );
        let (actual, report) = compact(&messages);
        assert_eq!(tool_result_ids(&actual), ["first", "second"]);
        assert_eq!(report.dropped_tool_results, 1);
    }

    #[test]
    fn only_old_retry_messages_are_dropped() {
        let nudge = |contract| {
            format!(
                "Your previous reply used invalid JSON tool arguments. {contract} {RETRY_NUDGE_END}\n\n"
            )
        };
        let text = nudge(RETRY_TOOL_CONTRACT);
        let user = |content: &str| serde_json::json!({"role":"user","content":content});
        let mut messages = tool_turn("old", 8_000).to_vec();
        messages.extend(RETRY_CONTRACTS.map(|contract| user(&nudge(contract))));
        messages.push(user(&format!("What does this mean? {text}")));
        messages.push(user(
            "Your previous reply omitted the meeting date. What date is it? Do not add extra text.",
        ));
        let mut pending = tool_turn("pending", 10);
        pending[1]["content"] = serde_json::json!(text);
        messages.extend(pending);

        // The question and the file that quote the text stay, and so does a
        // correction in the user's own words.
        let (actual, report) = compact(&messages);
        assert_eq!(report.dropped_nudges, 3);
        assert_eq!(tool_result_ids(&actual), ["pending"]);
        assert_eq!(actual[actual.len() - 4..], messages[5..]);

        // So does a retry that the model has not answered yet.
        messages.push(user(&text));
        let (actual, report) = compact(&messages);
        assert_eq!(report.dropped_nudges, 3);
        assert_eq!(actual.last(), messages.last());
    }

    #[test]
    fn a_result_that_the_model_has_answered_is_an_old_one() {
        let mut messages = tool_turn("answered", 8_000).to_vec();
        messages.push(serde_json::json!({"role":"assistant","content":"It says hello."}));
        messages.push(serde_json::json!({"role":"user","content":"Thanks. What is 2 + 2?"}));
        let (actual, report) = compact(&messages);
        assert!(tool_result_ids(&actual).is_empty());
        assert_eq!(report.dropped_tool_results, 1);

        // A message of the user alone is not an answer.
        messages.remove(2);
        let (actual, report) = compact(&messages);
        assert_eq!(tool_result_ids(&actual), ["answered"]);
        assert_eq!(report.dropped_tool_results, 0);
    }

    #[test]
    fn old_tool_results_go_first_and_only_down_to_the_target() {
        let messages: Vec<Value> = ["a", "b", "c", "d", "e"]
            .into_iter()
            .flat_map(|id| tool_turn(id, 1_500))
            .collect();
        let (actual, report) = compact(&messages);
        assert_eq!(tool_result_ids(&actual), ["b", "c", "d", "e"]);
        assert_eq!(report.dropped_tool_results, 1);
    }

    #[test]
    fn the_warning_joins_the_first_system_message() {
        let warned = |system: Value| {
            let mut messages = vec![system];
            messages.extend(tool_turn("old", 8_000));
            messages.extend(tool_turn("new", 10));
            let (actual, report) = compact(&messages);
            assert!(report.warning_injected);
            assert_eq!(actual.len(), 4);
            actual[0].clone()
        };
        let joined = format!("Be brief.\n\n{COMPACTION_WARNING}");
        for role in ["system", "developer"] {
            assert_eq!(
                warned(serde_json::json!({"role":role,"content":"Be brief."})),
                serde_json::json!({"role":role,"content":joined})
            );
        }
        assert_eq!(
            warned(
                serde_json::json!({"role":"system","content":[{"type":"text","text":"Be brief."}]})
            ),
            serde_json::json!({"role":"system","content":[
                {"type":"text","text":"Be brief."},
                {"type":"text","text":COMPACTION_WARNING}
            ]})
        );
        assert_eq!(
            warned(serde_json::json!({"role":"system","content":null})),
            serde_json::json!({"role":"system","content":COMPACTION_WARNING})
        );
    }
}
