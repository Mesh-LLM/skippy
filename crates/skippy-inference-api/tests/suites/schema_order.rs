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
    responses::ResponseStore,
    router_for_with_config,
};
use tower::ServiceExt;

const SCHEMA: &str = r#"{"type":"object","properties":{"steps":{"type":"array","items":{"type":"object","properties":{"why":{},"at":{}}}},"answer":{"type":["string","null"]}},"required":["steps","answer"]}"#;

/// Records the schema text of every request it gets.
#[derive(Default)]
struct SchemaBackend(Mutex<Vec<String>>);

impl SchemaBackend {
    fn record(&self, request: &GenerationRequest) {
        let format = request.response_format.as_ref().unwrap();
        let schema = format.schema_json().unwrap_or("none");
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
    let config =
        InferenceFrontendConfig::default().with_response_store(Arc::new(ResponseStore::default()));
    router_for_with_config(backend.clone(), config)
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
    let id = |reply: String| {
        serde_json::from_str::<Value>(&reply).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let mut fields =
        format!(r#","text":{{"format":{{"type":"json_schema","name":"a","schema":{SCHEMA}}}}}"#);
    for _ in 0..3 {
        let body = format!(r#"{{"model":"m","input":"hi"{fields}}}"#);
        let previous = id(post(&app, "/v1/responses", body).await);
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
