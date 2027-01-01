use std::num::NonZeroU32;

use super::*;
use serde_json::{Value, json};

fn policy(stop: bool, raw_tokens: bool) -> JobPolicy {
    JobPolicy {
        context: NonZeroU32::new(1024).unwrap(),
        max_output_tokens: NonZeroU32::new(256).unwrap(),
        raw_tokens,
        sampling: false,
        stop,
    }
}

fn chat_body(extra: Value) -> Value {
    let mut body = json!({
        "model": "fake:text",
        "messages": [{"role": "user", "content": "hello"}]
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

fn completion_body(extra: Value) -> Value {
    let mut body = json!({"model": "fake:text", "prompt": "hello"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

fn kind<T>(result: Result<T, JobFailure>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(failure) => failure.kind,
    }
}

#[test]
fn only_an_engine_failure_keeps_its_cause() {
    for error in [
        InferenceError::backend("CUDA error 719"),
        InferenceError::internal("CUDA error 719"),
        InferenceError::timeout("CUDA error 719"),
    ] {
        let failure = from_inference(&error);
        assert_eq!(failure.cause.as_deref(), Some("CUDA error 719"));
        assert!(!failure.message.contains("719"), "{}", failure.message);
    }
    for error in [
        InferenceError::invalid_request("quoted prompt"),
        InferenceError::unsupported("quoted prompt"),
        InferenceError::model_not_found("quoted prompt"),
        InferenceError::payload_too_large("quoted prompt"),
        InferenceError::context_length_exceeded("quoted prompt"),
        InferenceError::cancelled("quoted prompt"),
    ] {
        let failure = from_inference(&error);
        assert_eq!(failure.cause, None);
        assert!(!failure.message.contains("quoted"), "{}", failure.message);
    }
}

#[test]
fn missing_output_limit_stays_missing_and_bounds_by_engine_maximum() {
    let admitted = chat(chat_body(json!({})), &policy(false, false)).unwrap();
    assert_eq!(admitted.request.max_tokens, None);
    assert_eq!(admitted.request.max_completion_tokens, None);
    assert_eq!(admitted.max_output, 256);

    let admitted = completion(completion_body(json!({})), &policy(false, false)).unwrap();
    assert_eq!(admitted.request.max_tokens, None);
    assert_eq!(admitted.max_output, 256);
}

#[test]
fn explicit_limits_are_preserved_as_written() {
    let legacy = chat(chat_body(json!({"max_tokens": 32})), &policy(false, false)).unwrap();
    assert_eq!(legacy.request.max_tokens, Some(32));
    assert_eq!(legacy.request.max_completion_tokens, None);
    assert_eq!(legacy.max_output, 32);

    let current = chat(
        chat_body(json!({"max_completion_tokens": 16})),
        &policy(false, false),
    )
    .unwrap();
    assert_eq!(current.request.max_tokens, None);
    assert_eq!(current.request.max_completion_tokens, Some(16));
    assert_eq!(current.max_output, 16);
}

#[test]
fn stop_is_forwarded_with_explicit_limit_when_supported() {
    let admitted = chat(
        chat_body(json!({"max_tokens": 8, "stop": ["\n"]})),
        &policy(true, false),
    )
    .unwrap();
    assert_eq!(
        admitted.request.stop,
        Some(StopSequence::Many(vec!["\n".to_owned()]))
    );
    assert_eq!(admitted.request.max_tokens, Some(8));

    let admitted = completion(
        completion_body(json!({"max_tokens": 8, "stop": "END"})),
        &policy(true, false),
    )
    .unwrap();
    assert_eq!(
        admitted.request.stop,
        Some(StopSequence::One("END".to_owned()))
    );
}

#[test]
fn stop_is_refused_without_the_capability() {
    let body = json!({"stop": "END"});
    assert_eq!(
        kind(chat(chat_body(body.clone()), &policy(false, false))),
        ErrorKind::Unsupported
    );
    assert_eq!(
        kind(completion(completion_body(body), &policy(false, false))),
        ErrorKind::Unsupported
    );
}

#[test]
fn refusals_carry_kinds_without_body_text() {
    let cases = [
        (chat_body(json!({"max_tokens": 257})), ErrorKind::TooLarge),
        (
            chat_body(json!({"temperature": 0.5})),
            ErrorKind::Unsupported,
        ),
        (chat_body(json!({"n": 2})), ErrorKind::Unsupported),
        (
            chat_body(json!({"user": "secret-user"})),
            ErrorKind::Unsupported,
        ),
        (chat_body(json!({"vendor_knob": 1})), ErrorKind::Unsupported),
        (chat_body(json!({"tools": []})), ErrorKind::Unsupported),
    ];
    for (body, expected) in cases {
        match chat(body, &policy(false, false)) {
            Ok(_) => panic!("expected {expected:?}"),
            Err(failure) => {
                assert_eq!(failure.kind, expected);
                assert!(!failure.message.contains("secret"));
            }
        }
    }
}

#[test]
fn token_prompts_need_capability_valid_ids_and_room() {
    let tokens =
        |ids: Value, max: Value| completion_body(json!({"prompt": ids, "max_tokens": max}));
    assert_eq!(
        kind(completion(
            tokens(json!([1, 2]), json!(4)),
            &policy(false, false)
        )),
        ErrorKind::Unsupported
    );
    let admitted = completion(tokens(json!([1, 2]), json!(4)), &policy(false, true)).unwrap();
    assert_eq!(
        admitted.request.prompt,
        CompletionPrompt::Tokens(vec![1, 2])
    );
    assert_eq!(
        kind(completion(
            tokens(json!([1, -2]), json!(4)),
            &policy(false, true)
        )),
        ErrorKind::InvalidRequest
    );
    let long: Vec<i32> = vec![1; 1000];
    assert_eq!(
        kind(completion(
            tokens(json!(long), json!(100)),
            &policy(false, true)
        )),
        ErrorKind::ContextLength
    );
}
