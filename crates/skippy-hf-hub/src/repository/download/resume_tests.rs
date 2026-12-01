use std::path::Path;
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::content_range_matches;
use crate::HFClientBuilder;
use crate::cache::storage as cache;

const TEST_COMMIT: &str = "0123456789012345678901234567890123456789";
const TEST_ETAG: &str = "etag-http";

#[test]
fn content_range_validation_accepts_expected_range() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_RANGE,
        reqwest::header::HeaderValue::from_static("bytes 4-9/10"),
    );
    assert!(content_range_matches(&headers, 4, 10));
}

#[test]
fn content_range_validation_rejects_wrong_start() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_RANGE,
        reqwest::header::HeaderValue::from_static("bytes 0-5/10"),
    );
    assert!(!content_range_matches(&headers, 4, 10));
}

#[tokio::test]
async fn cache_download_resumes_http_incomplete_blob() {
    let body = Arc::new(b"abcdefghij".to_vec());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let endpoint = start_http_resume_server(Arc::clone(&body), Arc::clone(&ranges), false).await;

    let dir = tempfile::tempdir().unwrap();
    write_incomplete_blob(dir.path(), b"abcd");

    let client = HFClientBuilder::new()
        .endpoint(endpoint)
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .revision("main")
        .send()
        .await
        .unwrap();

    assert_eq!(std::fs::read(path).unwrap(), body.as_slice());
    assert!(
        ranges
            .lock()
            .unwrap()
            .iter()
            .any(|range| range.as_deref() == Some("bytes=4-"))
    );
}

#[tokio::test]
async fn cache_download_restarts_when_partial_response_is_invalid() {
    let body = Arc::new(b"abcdefghij".to_vec());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let endpoint = start_http_resume_server(Arc::clone(&body), Arc::clone(&ranges), true).await;

    let dir = tempfile::tempdir().unwrap();
    write_incomplete_blob(dir.path(), b"abcd");

    let client = HFClientBuilder::new()
        .endpoint(endpoint)
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .revision("main")
        .send()
        .await
        .unwrap();

    assert_eq!(std::fs::read(path).unwrap(), body.as_slice());
    let ranges = ranges.lock().unwrap();
    assert!(
        ranges
            .iter()
            .any(|range| range.as_deref() == Some("bytes=4-"))
    );
    assert!(ranges.iter().any(Option::is_none));
}

#[tokio::test]
async fn local_dir_download_resumes_http_partial_file() {
    let body = Arc::new(b"abcdefghij".to_vec());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let endpoint = start_http_resume_server(Arc::clone(&body), Arc::clone(&ranges), false).await;

    let cache_dir = tempfile::tempdir().unwrap();
    let local_dir = tempfile::tempdir().unwrap();
    std::fs::write(local_dir.path().join("model.bin"), b"abcd").unwrap();

    let client = HFClientBuilder::new()
        .endpoint(endpoint)
        .cache_dir(cache_dir.path())
        .build()
        .unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .revision("main")
        .local_dir(local_dir.path())
        .send()
        .await
        .unwrap();

    assert_eq!(std::fs::read(path).unwrap(), body.as_slice());
    assert!(
        ranges
            .lock()
            .unwrap()
            .iter()
            .any(|range| range.as_deref() == Some("bytes=4-"))
    );
}

fn write_incomplete_blob(cache_dir: &Path, bytes: &[u8]) {
    let blob = cache::blob_path(cache_dir, "models--owner--repo", TEST_ETAG);
    let incomplete = cache::incomplete_path(&blob);
    std::fs::create_dir_all(incomplete.parent().unwrap()).unwrap();
    std::fs::write(incomplete, bytes).unwrap();
}

async fn start_http_resume_server(
    body: Arc<Vec<u8>>,
    ranges: Arc<Mutex<Vec<Option<String>>>>,
    invalid_partial: bool,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let body = Arc::clone(&body);
            let ranges = Arc::clone(&ranges);
            tokio::spawn(async move {
                let mut request = vec![0; 4096];
                let Ok(read) = socket.read(&mut request).await else {
                    return;
                };
                let request = String::from_utf8_lossy(&request[..read]);
                let range = request
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("range: ")
                            .or_else(|| line.strip_prefix("Range: "))
                    })
                    .map(str::to_string);
                let is_head = request.starts_with("HEAD ");
                if !is_head {
                    ranges.lock().unwrap().push(range.clone());
                }
                let response = http_response(&body, is_head, range.as_deref(), invalid_partial);
                let _ = socket.write_all(&response).await;
            });
        }
    });
    format!("http://{addr}")
}

fn http_response(
    body: &[u8],
    is_head: bool,
    range: Option<&str>,
    invalid_partial: bool,
) -> Vec<u8> {
    if is_head {
        return response_bytes("200 OK", body.len(), None, &[]);
    }
    if range == Some("bytes=4-") && !invalid_partial {
        return response_bytes(
            "206 Partial Content",
            body.len() - 4,
            Some("bytes 4-9/10"),
            &body[4..],
        );
    }
    if range == Some("bytes=4-") {
        return response_bytes("206 Partial Content", 6, Some("bytes 0-5/10"), b"xxxxxx");
    }
    response_bytes("200 OK", body.len(), None, body)
}

fn response_bytes(
    status: &str,
    content_length: usize,
    content_range: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let content_range = content_range
        .map(|value| format!("Content-Range: {value}\r\n"))
        .unwrap_or_default();
    format!(
        "HTTP/1.1 {status}\r\n\
         ETag: \"{TEST_ETAG}\"\r\n\
         X-Repo-Commit: {TEST_COMMIT}\r\n\
         Content-Length: {content_length}\r\n\
         {content_range}\
         Connection: close\r\n\
         \r\n"
    )
    .into_bytes()
    .into_iter()
    .chain(body.iter().copied())
    .collect()
}
