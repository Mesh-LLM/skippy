use super::{
    ControlFlow, FinishReason, MODEL_ID, Running, fixture_tokenizer, qualification::Sink,
    request::Termination, spawn, state,
};
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
    response::Response,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use skippy_inference_api::{ChatCompletionRequest, REQUEST_ID_HEADER, router_for};
use std::{path::Path, time::Duration};
use tower::ServiceExt;

const WAIT: Duration = Duration::from_secs(5);
const CHAT_MESSAGES: &str = r#"[
    {"role":"system","content":" Be brief. "},
    {"role":"user","content":"Hello!"},
    {"role":"assistant","content":"Hi."},
    {"role":"developer","content":"Continue."},
    {"role":"user","content":[{"type":"text","text":"Two"},{"type":"text","text":" words?"}]}
]"#;
const RENDERED: &str = concat!(
    "<|im_start|>system\nBe brief.<|im_end|>\n",
    "<|im_start|>user\nHello!<|im_end|>\n",
    "<|im_start|>assistant\n<think>\n\n</think>\n\nHi.<|im_end|>\n",
    "<|im_start|>system\nContinue.<|im_end|>\n",
    "<|im_start|>user\nTwo words?<|im_end|>\n",
    "<|im_start|>assistant\n<think>\n\n</think>\n\n",
);
const GOLDEN_IDS: &[u32] = &[
    248045, 8678, 198, 3320, 9522, 13, 248046, 198, 248045, 846, 198, 9419, 0, 248046, 198, 248045,
    74455, 198, 248068, 271, 248069, 271, 12675, 13, 248046, 198, 248045, 8678, 198, 22791, 13,
    248046, 198, 248045, 846, 198, 11280, 4105, 30, 248046, 198, 248045, 74455, 198, 248068, 271,
    248069, 271,
];

fn chat() -> Value {
    json!({
        "model": MODEL_ID, "messages": serde_json::from_str::<Value>(CHAT_MESSAGES).unwrap(),
        "max_tokens": 3,
    })
}

#[test]
fn pinned_native_template_and_sparse_bundle_projection_match_exact_prompt_and_ids() {
    // Rendered with Python Jinja 3 and encoded independently with the pinned
    // bundle's BPE rules. The fixture retains only the needed original IDs and
    // merges, in the bundle order.
    let tokenizer = fixture_tokenizer();
    assert_eq!(
        tokenizer.template_sha256,
        "a497db9e663941e6f7a05307c2bafa8374c12e142ad1fbea6229888d41f1ab16"
    );
    let request: ChatCompletionRequest = serde_json::from_value(chat()).unwrap();
    let rendered = tokenizer
        .render(request.messages.as_deref().unwrap())
        .unwrap();
    assert_eq!(rendered, RENDERED);
    assert_eq!(tokenizer.text_ids(rendered).unwrap(), GOLDEN_IDS);
}

fn fake(directory: Option<&Path>) -> Running {
    let storage = directory.map(|path| Sink::new(path.into()).unwrap());
    spawn(move |worker, startup| {
        worker.serve(
            startup,
            state(storage),
            &mut |plan, cancelled, emit, observation| {
                let fixed = matches!(plan.termination, Termination::FixedCount(_));
                let ids = match plan.ids.first() {
                    Some(77) => vec![9419; plan.limit.get()],
                    Some(78) => vec![13, 9419, 0, 248046],
                    _ => vec![9419, 248046, 0],
                };
                let mut finish = FinishReason::Length;
                let mut result = Ok(());
                for (index, &id) in ids.iter().take(plan.limit.get()).enumerate() {
                    if cancelled() {
                        result = Err(super::transport::cancelled());
                        break;
                    }
                    observation.final_cursor = Some(plan.ids.len() + index);
                    match emit(id) {
                        Ok(stop) => {
                            if stop || (!fixed && id == 248046) {
                                finish = FinishReason::Stop;
                                break;
                            }
                        }
                        Err(error) => {
                            result = Err(error);
                            break;
                        }
                    }
                }
                observation.drained = true;
                ControlFlow::Continue(result.map(|()| finish))
            },
        )
    })
    .unwrap()
}

fn private_directory() -> tempfile::TempDir {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder.prefix("ninfer-").tempdir().unwrap()
}

async fn post(router: &Router, path: &str, body: Value) -> Response {
    router
        .clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

async fn content(response: Response) -> String {
    assert_eq!(response.status(), StatusCode::OK);
    String::from_utf8(
        to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}

async fn response_json(response: Response) -> Value {
    serde_json::from_str(&content(response).await).unwrap()
}

fn raw(prompt: Value) -> Value {
    json!({"model":MODEL_ID, "prompt":prompt, "max_tokens":3, "temperature":0})
}

#[tokio::test]
async fn router_preserves_raw_arrays_and_keys_private_witness_by_frontend_id() {
    let directory = private_directory();
    let running = fake(Some(directory.path()));
    let router = router_for(running.backend());
    let mut request = raw(json!([1000, 1037, 1000]));
    request["request_id"] = json!("/tmp/not-a-trusted-id");
    assert_eq!(
        post(&router, "/v1/completions", request).await.status(),
        StatusCode::BAD_REQUEST
    );
    for prompt in [json!([-1]), json!([248320]), json!([[7, 8], [9]])] {
        assert_eq!(
            post(&router, "/v1/completions", raw(prompt)).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    let mut request = raw(json!([1000, 1037, 1000]));
    request["stop"] = json!("Hi");
    assert_eq!(
        post(&router, "/v1/completions", request).await.status(),
        StatusCode::BAD_REQUEST
    );
    let response = post(&router, "/v1/completions", raw(json!([1000, 1037, 1000]))).await;
    let id = response.headers()[&REQUEST_ID_HEADER]
        .to_str()
        .unwrap()
        .to_owned();
    let body = response_json(response).await;
    assert_eq!(body["usage"]["completion_tokens"], 3);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert!(body.get("receipt").is_none());
    let path = directory.path().join(format!("{id}.json"));
    let witness: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(witness["request_id"], id);
    assert_eq!(witness["status"], "completed");
    assert_eq!(witness["request"]["input_ids"], json!([1000, 1037, 1000]));
    assert_eq!(witness["request"]["output_ids"], json!([9419, 248046, 0]));
    assert_eq!(witness["request"]["observation"]["final_cursor"], 5);
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    let reused = router
        .clone()
        .oneshot(
            Request::post("/v1/completions")
                .header("content-type", "application/json")
                .header(REQUEST_ID_HEADER.clone(), id)
                .body(Body::from(raw(json!([1185])).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reused.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        serde_json::from_slice::<Value>(&std::fs::read(path).unwrap()).unwrap(),
        witness
    );
    running.shutdown().unwrap();
}

#[tokio::test]
async fn qualification_rejects_multi_receipt_raw_requests_before_any_work() {
    let directory = private_directory();
    let running = fake(Some(directory.path()));
    let backend = running.backend();
    let router = router_for(backend.clone());
    for stream in [false, true] {
        for (prompt, n) in [(json!([[7, 8], [9]]), 1), (json!([1000]), 2)] {
            let mut request = raw(prompt);
            request["n"] = json!(n);
            request["stream"] = json!(stream);
            let response = post(&router, "/v1/completions", request).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "stream {stream}"
            );
        }
    }
    let mut request = raw(json!([1000]));
    request["n"] = json!(2);
    let request: skippy_inference_api::CompletionRequest = serde_json::from_value(request).unwrap();
    let error = backend.completion(request).await.unwrap_err();
    assert_eq!(error.status(), StatusCode::BAD_REQUEST);
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
    let body = response_json(post(&router, "/v1/completions", raw(json!([1000]))).await).await;
    assert_eq!(body["usage"]["completion_tokens"], 3);
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    running.shutdown().unwrap();
}

#[tokio::test]
async fn ordinary_serving_fans_out_batched_and_multi_choice_raw_prompts() {
    let running = fake(None);
    let router = router_for(running.backend());
    let mut request = raw(json!([[1000], [1001]]));
    request["n"] = json!(2);
    let body = response_json(post(&router, "/v1/completions", request.clone()).await).await;
    assert_eq!(body["choices"].as_array().unwrap().len(), 4);
    request["stream"] = json!(true);
    let sse = content(post(&router, "/v1/completions", request).await).await;
    let items = frames(&sse);
    assert!(items.iter().all(|item| item.get("error").is_none()));
    assert_eq!(
        items
            .iter()
            .filter(|item| !item["choices"][0]["finish_reason"].is_null())
            .count(),
        4
    );
    assert!(sse.ends_with("data: [DONE]\n\n"));
    running.shutdown().unwrap();
}

#[tokio::test]
async fn disabled_qualification_does_not_require_context_and_honors_normal_eos() {
    let running = fake(None);
    let backend = running.backend();
    let request = serde_json::from_value(raw(json!([1000, 1037, 1000]))).unwrap();
    let response = backend.completion(request).await.unwrap();
    assert_eq!(response.choices[0].text, "Hello");
    assert_eq!(response.choices[0].finish_reason, Some(FinishReason::Stop));
    assert_eq!(response.usage.completion_tokens, 2);
    running.shutdown().unwrap();
}

#[tokio::test]
async fn chat_count_and_usage_match_and_chat_stream_keeps_one_identity() {
    let running = fake(None);
    let backend = running.backend();
    let router = router_for(backend.clone());
    let request: ChatCompletionRequest = serde_json::from_value(chat()).unwrap();
    assert_eq!(
        backend.count_chat_tokens(request.into()).await.unwrap() as usize,
        GOLDEN_IDS.len()
    );
    let body = response_json(post(&router, "/v1/chat/completions", chat()).await).await;
    assert_eq!(body["usage"]["prompt_tokens"], GOLDEN_IDS.len());
    assert_eq!(body["choices"][0]["message"]["content"], "Hello");

    let mut request = chat();
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage":true});
    let sse = content(post(&router, "/v1/chat/completions", request).await).await;
    let items = frames(&sse);
    assert_eq!(items.len(), 4);
    assert!(
        items
            .iter()
            .all(|event| event["id"] == items[0]["id"] && event["created"] == items[0]["created"])
    );
    assert_eq!(items[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(items[1]["choices"][0]["delta"]["content"], "Hello");
    assert_eq!(items[2]["choices"][0]["finish_reason"], "stop");
    assert_eq!(items[3]["usage"], body["usage"]);
    assert!(sse.ends_with("data: [DONE]\n\n"));
    running.shutdown().unwrap();
}

#[tokio::test]
async fn chat_stream_without_usage_request_omits_usage_chunk() {
    let running = fake(None);
    let router = router_for(running.backend());
    let mut request = chat();
    request["stream"] = json!(true);
    let sse = content(post(&router, "/v1/chat/completions", request).await).await;
    let items = frames(&sse);
    assert_eq!(items.len(), 3);
    assert_eq!(items[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(items[1]["choices"][0]["delta"]["content"], "Hello");
    assert_eq!(items[2]["choices"][0]["finish_reason"], "stop");
    assert!(items.iter().all(|item| item.get("usage").is_none()));
    assert!(sse.ends_with("data: [DONE]\n\n"));
    running.shutdown().unwrap();
}

fn choice_counts(items: &[Value], index: u64) -> (usize, usize, String) {
    let mut roles = 0;
    let mut finishes = 0;
    let mut text = String::new();
    for choice in items
        .iter()
        .filter_map(|item| item["choices"].as_array())
        .flatten()
        .filter(|choice| choice["index"] == index)
    {
        roles += usize::from(choice["delta"]["role"] == "assistant");
        finishes += usize::from(!choice["finish_reason"].is_null());
        text.push_str(choice["delta"]["content"].as_str().unwrap_or_default());
    }
    (roles, finishes, text)
}

#[tokio::test]
async fn chat_stream_fan_out_has_one_role_and_finish_per_choice_and_aggregate_usage() {
    let running = fake(None);
    let router = router_for(running.backend());
    let mut request = chat();
    request["n"] = json!(2);
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage":true});
    let sse = content(post(&router, "/v1/chat/completions", request).await).await;
    let items = frames(&sse);
    assert!(items.iter().all(|item| item.get("error").is_none()));
    assert!(
        items
            .iter()
            .all(|item| item["id"] == items[0]["id"] && item["created"] == items[0]["created"])
    );
    assert!(items[0]["id"].as_str().unwrap().starts_with("chatcmpl"));
    for index in 0..2 {
        assert_eq!(
            choice_counts(&items, index),
            (1, 1, "Hello".to_owned()),
            "choice {index}"
        );
    }
    let usage: Vec<_> = items
        .iter()
        .filter(|item| !item["usage"].is_null())
        .collect();
    assert_eq!(usage.len(), 1);
    assert!(std::ptr::eq(usage[0], items.last().unwrap()));
    assert_eq!(usage[0]["usage"]["prompt_tokens"], GOLDEN_IDS.len());
    assert_eq!(usage[0]["usage"]["completion_tokens"], 4);
    assert_eq!(usage[0]["usage"]["total_tokens"], GOLDEN_IDS.len() + 4);
    assert!(sse.ends_with("data: [DONE]\n\n"));

    let mut request = chat();
    request["n"] = json!(2);
    request["stream"] = json!(true);
    let sse = content(post(&router, "/v1/chat/completions", request).await).await;
    let items = frames(&sse);
    assert!(items.iter().all(|item| item.get("error").is_none()));
    assert!(items.iter().all(|item| item.get("usage").is_none()));
    assert!(items.iter().all(|item| item["id"] == items[0]["id"]));
    for index in 0..2 {
        assert_eq!(
            choice_counts(&items, index),
            (1, 1, "Hello".to_owned()),
            "choice {index}"
        );
    }
    assert!(sse.ends_with("data: [DONE]\n\n"));
    running.shutdown().unwrap();
}

fn frames(sse: &str) -> Vec<Value> {
    sse.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
async fn completion_stop_spanning_tokens_does_not_leak_to_sse() {
    let running = fake(None);
    let router = router_for(running.backend());
    let response = post(
        &router,
        "/v1/completions",
        json!({
            "model": MODEL_ID, "prompt":[78], "max_tokens":4, "stop":"Hello!",
            "stream":true, "stream_options":{"include_usage":true}
        }),
    )
    .await;
    let sse = content(response).await;
    let items = frames(&sse);
    assert_eq!(items.len(), 3);
    assert!(
        items
            .iter()
            .all(|item| item["id"] == items[0]["id"] && item["created"] == items[0]["created"])
    );
    assert_eq!(items[0]["choices"][0]["text"], ".");
    assert_eq!(items[1]["choices"][0]["finish_reason"], "stop");
    assert_eq!(items[2]["usage"]["completion_tokens"], 3);
    assert!(sse.ends_with("data: [DONE]\n\n"));
    running.shutdown().unwrap();
}

#[tokio::test]
async fn typed_completion_disconnect_and_slow_receiver_release_owner_before_next_request() {
    let directory = private_directory();
    let running = fake(Some(directory.path()));
    let router = router_for(running.backend());
    let mut request = raw(json!([77]));
    request["max_tokens"] = json!(32);
    request["stream"] = json!(true);
    let response = post(&router, "/v1/completions", request.clone()).await;
    let disconnected_id = response.headers()[&REQUEST_ID_HEADER]
        .to_str()
        .unwrap()
        .to_owned();
    let mut stream = response.into_body().into_data_stream();
    assert!(
        tokio::time::timeout(WAIT, stream.next())
            .await
            .unwrap()
            .unwrap()
            .is_ok()
    );
    drop(stream);
    let after = post(&router, "/v1/completions", raw(json!([1000]))).await;
    let after_id = after.headers()[&REQUEST_ID_HEADER]
        .to_str()
        .unwrap()
        .to_owned();
    response_json(after).await;
    let read = |id| {
        serde_json::from_slice::<Value>(
            &std::fs::read(directory.path().join(format!("{id}.json"))).unwrap(),
        )
        .unwrap()
    };
    let disconnected = read(disconnected_id);
    assert_eq!(disconnected["status"], "cancelled");
    assert_eq!(disconnected["request"]["observation"]["drained"], true);
    assert!(
        disconnected["request"]["owner_released_ns"]
            .as_u64()
            .unwrap()
            <= read(after_id)["request"]["admitted_ns"].as_u64().unwrap()
    );

    let slow = post(&router, "/v1/completions", request).await;
    let mut slow = slow.into_body().into_data_stream();
    let first = tokio::time::timeout(WAIT, slow.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    // Stop polling the first body. Waiting for the successor therefore proves
    // that a full channel cannot prevent retirement or the next admission.
    tokio::time::timeout(WAIT, async {
        response_json(post(&router, "/v1/completions", raw(json!([1001]))).await).await
    })
    .await
    .unwrap();
    let mut sse = String::from_utf8(first.to_vec()).unwrap();
    while let Some(frame) = slow.next().await {
        sse.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
    }
    let items = frames(&sse);
    assert!(
        items.last().unwrap()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("too slow")
    );
    assert!(
        items
            .iter()
            .take(items.len() - 1)
            .all(|item| item["choices"][0]["finish_reason"].is_null())
    );
    running.shutdown().unwrap();
}

#[tokio::test]
async fn sampled_requests_get_a_client_error_and_the_lane_still_serves_greedy() {
    let running = fake(None);
    let router = router_for(running.backend());
    for (path, mut request) in [
        ("/v1/completions", raw(json!([1000]))),
        ("/v1/chat/completions", chat()),
    ] {
        request["temperature"] = json!(0.8);
        let response = post(&router, path, request).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("greedy generation only")
        );
    }
    assert_eq!(
        post(&router, "/v1/completions", raw(json!([1000])))
            .await
            .status(),
        StatusCode::OK
    );
    running.shutdown().unwrap();
}
