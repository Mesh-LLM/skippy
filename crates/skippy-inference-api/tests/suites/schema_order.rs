//! The schema of a reply reaches the backend in the order the client wrote it.
use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use axum::{Router, body::Body, extract::ConnectInfo, http::Request};
use futures_util::stream;
use http_body_util::BodyExt;
use serde_json::Value;
use skippy_inference_api::{
    FinishReason, InferenceBackend, InferenceFrontendConfig, InferenceRequestContext,
    InferenceResult, ModelObject, Usage,
    generation::{GenerationEvent, GenerationEventStream, GenerationRequest, GenerationResponse},
    responses::{CallerScope, ResponseStore},
    router_for_with_config,
};
use tower::ServiceExt;

const SCHEMA: &str = r#"{"type":"object","properties":{"steps":{"type":"array","items":{"type":"object","properties":{"why":{},"at":{}}}},"answer":{"type":["string","null"]}},"required":["steps","answer"]}"#;

/// Records the schema text of every request it gets.
#[derive(Default)]
struct SchemaBackend(Mutex<Vec<String>>);

impl SchemaBackend {
    fn record(&self, request: &GenerationRequest) {
        let format = request.response_format.as_ref();
        let schema = format.and_then(|format| format.schema_json());
        let schema = schema.unwrap_or("none");
        self.0.lock().unwrap().push(schema.into());
    }
}

#[async_trait]
impl InferenceBackend for SchemaBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("m")])
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        self.record(&request);
        Ok(GenerationResponse::new("m", "{}", Usage::new(1, 1)))
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        self.record(&request);
        Ok(Box::pin(stream::iter([
            Ok(GenerationEvent::delta("m", "{}")),
            Ok(GenerationEvent::usage("m", Usage::new(1, 1))),
            Ok(GenerationEvent::done_with_reason("m", FinishReason::Stop)),
        ])))
    }
}

/// Post `body` as written and return the reply.
async fn post(app: &Router, path: &str, body: String) -> String {
    let mut request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let peer: SocketAddr = "127.0.0.1:12345".parse().unwrap();
    request.extensions_mut().insert(ConnectInfo(peer));
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(status.is_success(), "{path}: {status} {body}");
    body
}

fn app(backend: &Arc<SchemaBackend>) -> Router {
    app_with_store(backend, Arc::default())
}

fn app_with_store(backend: &Arc<SchemaBackend>, store: Arc<ResponseStore>) -> Router {
    let config = InferenceFrontendConfig::default().with_response_store(store);
    router_for_with_config(backend.clone(), config)
}

fn response_id(reply: &str) -> String {
    let reply: Value = serde_json::from_str(reply).unwrap();
    reply["id"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn every_route_keeps_the_order_of_the_schema() {
    let backend = Arc::new(SchemaBackend::default());
    let app = app(&backend);
    let chat = format!(
        r#""response_format":{{"type":"json_schema","json_schema":{{"name":"a","schema":{SCHEMA}}}}}"#
    );
    let text =
        format!(r#""text":{{"format":{{"type":"json_schema","name":"a","schema":{SCHEMA}}}}}"#);
    let config =
        format!(r#""output_config":{{"format":{{"type":"json_schema","schema":{SCHEMA}}}}}"#);
    let messages = r#""messages":[{"role":"user","content":"hi"}]"#;
    for stream in [false, true] {
        for (path, fields) in [
            ("/v1/chat/completions", format!("{messages},{chat}")),
            ("/v1/responses", format!(r#""input":"hi",{text}"#)),
            ("/v1/responses", format!(r#""input":"hi",{chat}"#)),
            (
                "/v1/messages",
                format!(r#""max_tokens":9,{messages},{config}"#),
            ),
        ] {
            post(
                &app,
                path,
                format!(r#"{{"model":"m","stream":{stream},{fields}}}"#),
            )
            .await;
            let schemas = std::mem::take(&mut *backend.0.lock().unwrap());
            assert_eq!(schemas, [SCHEMA], "{path} stream={stream}");
        }
    }
}

#[tokio::test]
async fn a_continuation_that_inherits_the_schema_inherits_its_order() {
    let backend = Arc::new(SchemaBackend::default());
    let app = app(&backend);
    let mut fields =
        format!(r#","text":{{"format":{{"type":"json_schema","name":"a","schema":{SCHEMA}}}}}"#);
    for _ in 0..3 {
        let body = format!(r#"{{"model":"m","input":"hi"{fields}}}"#);
        let previous = response_id(&post(&app, "/v1/responses", body).await);
        fields = format!(r#","previous_response_id":"{previous}""#);
    }
    assert_eq!(*backend.0.lock().unwrap(), [SCHEMA; 3]);

    // A schema of its own replaces the inherited one, and so does no schema.
    let own = r#"{"type":"object","properties":{"z":{},"b":{}}}"#;
    for (format, schema) in [
        (
            format!(r#"{{"type":"json_schema","name":"a","schema":{own}}}"#),
            own,
        ),
        (r#"{"type":"json_object"}"#.into(), "none"),
    ] {
        let body = format!(r#"{{"model":"m","input":"hi"{fields},"text":{{"format":{format}}}}}"#);
        post(&app, "/v1/responses", body).await;
        assert_eq!(backend.0.lock().unwrap().last().unwrap(), schema);
    }
}

/// A `text.format` without a type selects nothing, so `response_format` is the
/// format of the reply.
#[tokio::test]
async fn a_text_format_without_a_type_gives_no_order() {
    let backend = Arc::new(SchemaBackend::default());
    let app = app(&backend);
    // The same schema in another order, and another schema.
    let reordered = r#"{"required":["steps","answer"],"properties":{"answer":{"type":["string","null"]},"steps":{"type":"array","items":{"properties":{"at":{},"why":{}},"type":"object"}}},"type":"object"}"#;
    for unused in [reordered, r#"{"type":"object"}"#] {
        let body = format!(
            r#"{{"model":"m","input":"hi","text":{{"format":{{"schema":{unused}}}}},"response_format":{{"type":"json_schema","json_schema":{{"name":"a","schema":{SCHEMA}}}}}}}"#
        );
        post(&app, "/v1/responses", body).await;
        assert_eq!(backend.0.lock().unwrap().last().unwrap(), SCHEMA);
    }
}

#[tokio::test]
async fn a_turn_without_the_schema_does_not_store_it() {
    let store = Arc::new(ResponseStore::default());
    let app = app_with_store(&Arc::default(), store.clone());
    let schema = format!(r#"{{"format":{{"type":"json_schema","name":"a","schema":{SCHEMA}}}}}"#);
    let plain = r#"{"format":{"type":"json_object"}}"#;
    for own in [
        plain,
        r#"{"format":{"type":"text"}}"#,
        r#"{"format":{"type":"json_schema","name":"a"}}"#,
        "{}",
    ] {
        // What each later turn adds, after a first turn with and without a schema.
        let mut growth = [Vec::new(), Vec::new()];
        for (first, growth) in [schema.as_str(), plain].into_iter().zip(&mut growth) {
            let mut fields = format!(r#""text":{first}"#);
            let mut before = None;
            for next in [&format!(r#","text":{own}"#), "", ""] {
                let body = format!(r#"{{"model":"m","input":"hi",{fields}}}"#);
                let id = response_id(&post(&app, "/v1/responses", body).await);
                let stored = store.get(&CallerScope::LocalHost, &id).unwrap();
                growth.extend(before.map(|before| stored.transcript_bytes - before));
                before = Some(stored.transcript_bytes);
                fields = format!(r#""previous_response_id":"{id}"{next}"#);
            }
        }
        assert_eq!(growth[0], growth[1], "text: {own}");
    }
}
