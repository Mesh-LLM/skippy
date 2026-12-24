use super::super::progress::{PackageFileProgress, PackageProgress};
use super::*;
use hf_hub::progress::{ProgressEvent, ProgressHandler};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, ErrorKind, Write},
    net::TcpListener,
    sync::atomic::{AtomicBool, Ordering},
    thread::JoinHandle,
    time::Duration,
};

const COMMIT: &str = "0123456789012345678901234567890123456789";
mod inspection;

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn write_cached_package_snapshot(snapshot: &Path, layer_sha: String) {
    fs::create_dir_all(snapshot.join("shared")).unwrap();
    fs::create_dir_all(snapshot.join("layers")).unwrap();
    fs::write(snapshot.join("shared/metadata.gguf"), b"metadata").unwrap();
    fs::write(snapshot.join("layers/layer-000.gguf"), b"layer").unwrap();
    fs::write(
        snapshot.join("model-package.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": 1,
            "model_id": "model-a",
            "source_model": {
                "path": "model-a.gguf",
                "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "files": [
                    {
                        "path": "model-a.gguf",
                        "size_bytes": 123,
                        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                    }
                ]
            },
            "format": "layer-package",
            "layer_count": 1,
            "activation_width": 4096,
            "shared": {
                "metadata": {
                    "path": "shared/metadata.gguf",
                    "tensor_count": 1,
                    "tensor_bytes": 1,
                    "artifact_bytes": 8,
                    "sha256": sha256_hex(b"metadata")
                },
                "embeddings": {
                    "path": "shared/metadata.gguf",
                    "tensor_count": 1,
                    "tensor_bytes": 1,
                    "artifact_bytes": 8,
                    "sha256": sha256_hex(b"metadata")
                },
                "output": {
                    "path": "shared/metadata.gguf",
                    "tensor_count": 1,
                    "tensor_bytes": 1,
                    "artifact_bytes": 8,
                    "sha256": sha256_hex(b"metadata")
                }
            },
            "layers": [
                {
                    "layer_index": 0,
                    "path": "layers/layer-000.gguf",
                    "tensor_count": 1,
                    "tensor_bytes": 1,
                    "artifact_bytes": 5,
                    "sha256": layer_sha
                }
            ],
            "skippy_abi_version": "0.1.0",
        }))
        .unwrap(),
    )
    .unwrap();
}

// A bounded local HF endpoint exercises the real sync client/cache and joins on drop.
struct PackageServer {
    endpoint: String,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    requests: Arc<Mutex<Vec<String>>>,
}
impl PackageServer {
    fn new(files: BTreeMap<String, Vec<u8>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let shutdown = stop.clone();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let request_log = requests.clone();
        let tree = serde_json::to_vec(
            &files
                .iter()
                .map(|(path, bytes)| {
                    serde_json::json!({
                        "type": "file", "oid": sha256_hex(bytes), "size": bytes.len(), "path": path
                    })
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let revision_info = serde_json::to_vec(&serde_json::json!({ "sha": COMMIT })).unwrap();
        let worker = std::thread::spawn(move || {
            while !shutdown.load(Ordering::SeqCst) {
                let mut stream = match listener.accept() {
                    Ok((stream, _)) => stream,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(err) => panic!("PackageServer accept failed: {err}"),
                };
                if shutdown.load(Ordering::SeqCst) {
                    break;
                }
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut request = String::new();
                reader.read_line(&mut request).unwrap();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                }
                let path = request.split_whitespace().nth(1).unwrap();
                request_log.lock().unwrap().push(path.to_owned());
                let path = path.split('?').next().unwrap();
                let body = if path == "/api/models/owner/repo/revision/main" {
                    Some(&revision_info)
                } else if path.starts_with("/api/models/owner/repo/tree/") {
                    Some(&tree)
                } else {
                    path.split_once("/resolve/")
                        .and_then(|(_, rest)| rest.split_once('/'))
                        .and_then(|(_, name)| files.get(name))
                };
                if let Some(body) = body {
                    write!(stream, "HTTP/1.1 200 OK\r\nETag: \"{}\"\r\nX-Repo-Commit: {COMMIT}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", sha256_hex(body), body.len()).unwrap();
                    if !request.starts_with("HEAD ") {
                        stream.write_all(body).unwrap();
                    }
                } else {
                    stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                }
            }
        });
        Self {
            endpoint,
            stop,
            worker: Some(worker),
            requests,
        }
    }
}
impl Drop for PackageServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Clone, Default)]
struct RecordingProgress(Arc<Mutex<Vec<String>>>);
impl PackageProgress for RecordingProgress {
    fn batch(&self, _: &str, total: usize) -> Arc<dyn PackageProgress> {
        self.0.lock().unwrap().push(format!("batch:{total}"));
        Arc::new(self.clone())
    }
    fn file(
        &self,
        _: &str,
        file: &str,
        _: Option<u64>,
        completed: usize,
    ) -> Arc<dyn PackageFileProgress> {
        self.0
            .lock()
            .unwrap()
            .push(format!("file:{file}:{completed}"));
        Arc::new(RecordingFile {
            file: file.into(),
            events: self.0.clone(),
        })
    }
}
struct RecordingFile {
    file: String,
    events: Arc<Mutex<Vec<String>>>,
}
impl ProgressHandler for RecordingFile {
    fn on_progress(&self, _: &ProgressEvent) {
        self.events
            .lock()
            .unwrap()
            .push(format!("progress:{}", self.file));
    }
}
impl PackageFileProgress for RecordingFile {
    fn ensuring(&self) {
        self.events
            .lock()
            .unwrap()
            .push(format!("ensuring:{}", self.file));
    }
    fn ready(&self, _: &Path) {
        self.events
            .lock()
            .unwrap()
            .push(format!("ready:{}", self.file));
    }
}
impl Drop for RecordingFile {
    fn drop(&mut self) {
        self.events
            .lock()
            .unwrap()
            .push(format!("drop:{}", self.file));
    }
}

fn fixture_files() -> BTreeMap<String, Vec<u8>> {
    let root = tempfile::tempdir().unwrap();
    write_cached_package_snapshot(root.path(), sha256_hex(b"layer"));
    [
        "model-package.json",
        "shared/metadata.gguf",
        "layers/layer-000.gguf",
    ]
    .into_iter()
    .map(|name| (name.to_string(), fs::read(root.path().join(name)).unwrap()))
    .collect()
}
fn acquisition(cache: &Path, endpoint: &str) -> PackageAcquisition {
    let client_cache = cache.to_path_buf();
    let endpoint = endpoint.to_string();
    PackageAcquisition::new(cache.to_path_buf(), move || {
        let _ = skippy_model_hf::configure_hf_tls_provider();
        hf_hub::HFClientSync::from_inner(
            hf_hub::HFClientBuilder::new()
                .cache_dir(client_cache.clone())
                .endpoint(endpoint.clone())
                .retry_max_attempts(0)
                .build()?,
        )
        .map_err(Into::into)
    })
}

#[test]
fn download_checks_integrity_reports_order_and_reuses_cache_without_client() {
    let server = PackageServer::new(fixture_files());
    let cache = tempfile::tempdir().unwrap();
    let progress = RecordingProgress::default();
    let mut acquisition = acquisition(cache.path(), &server.endpoint);
    acquisition.progress = Arc::new(progress.clone());
    let local = acquisition
        .resolve_hf_package_to_local("hf://owner/repo", 0, 1, false, false)
        .unwrap();
    assert_eq!(
        fs::read(Path::new(&local).join("layers/layer-000.gguf")).unwrap(),
        b"layer"
    );
    let events = progress.0.lock().unwrap().clone();
    assert!(events.contains(&"batch:3".to_string()), "{events:?}");
    for file in [
        "model-package.json",
        "shared/metadata.gguf",
        "layers/layer-000.gguf",
    ] {
        let position = |kind: &str| {
            events
                .iter()
                .position(|event| *event == format!("{kind}:{file}"))
                .unwrap()
        };
        assert!(position("ensuring") < position("ready"));
        assert!(position("ready") < position("drop"));
    }
    assert!(events.iter().any(|event| event.starts_with("progress:")));
    acquisition.build_client = Arc::new(|| panic!("cached resolution constructed a client"));
    let cached = acquisition
        .resolve_hf_package_to_local("hf://owner/repo", 0, 1, false, false)
        .unwrap();
    assert_eq!(cached, local);
    fs::write(Path::new(&local).join("shared/metadata.gguf"), b"metadota").unwrap();
    let error = acquisition
        .resolve_hf_package_to_local("hf://owner/repo", 0, 0, false, false)
        .unwrap_err();
    assert!(error.to_string().contains("checksum mismatch"), "{error:#}");
}

#[test]
fn failed_transfer_drops_observer_without_ready_and_releases_download_lock() {
    let mut files = fixture_files();
    files.remove("shared/metadata.gguf");
    let server = PackageServer::new(files);
    let cache = tempfile::tempdir().unwrap();
    let progress = RecordingProgress::default();
    let mut acquisition = acquisition(cache.path(), &server.endpoint);
    acquisition.progress = Arc::new(progress.clone());
    assert!(
        acquisition
            .resolve_hf_package_to_local("hf://owner/repo", 0, 1, false, false)
            .is_err()
    );
    let events = progress.0.lock().unwrap().clone();
    assert!(events.contains(&"ensuring:shared/metadata.gguf".to_string()));
    assert!(events.contains(&"drop:shared/metadata.gguf".to_string()));
    assert!(!events.contains(&"ready:shared/metadata.gguf".to_string()));
    // A later acquisition can proceed after the failure; no poisoned/stuck lock.
    acquisition.build_client = Arc::new(|| anyhow::bail!("next acquisition reached client"));
    let error = acquisition
        .resolve_hf_package_to_local("hf://owner/repo", 0, 1, false, false)
        .unwrap_err();
    assert_eq!(error.to_string(), "next acquisition reached client");
}

#[test]
fn a_download_larger_than_the_free_disk_is_refused_before_any_request() {
    let dir = tempfile::tempdir().unwrap();
    // u64::MAX, not free + 1: the volume's free count moves between reads.
    let error = ensure_download_fits("org/model@main", u64::MAX, dir.path()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("not enough disk space to download")
    );
    // A needed sum of zero never consults the disk, and a small sum fits.
    ensure_download_fits("org/model@main", 0, dir.path()).unwrap();
    ensure_download_fits("org/model@main", 1, dir.path()).unwrap();
}

/// Through the real resolve path: a manifest whose layer declares more bytes
/// than the disk holds is refused after the manifest fetch and before any
/// package file is requested. Deleting any ensure_download_fits call site
/// turns this into a download (and a different failure), so the guard cannot
/// silently disappear.
#[test]
fn a_package_larger_than_the_free_disk_is_refused_before_any_file_download() {
    let mut files = fixture_files();
    // The layer block is the only manifest entry with artifact_bytes 5.
    let manifest = String::from_utf8(files["model-package.json"].clone())
        .unwrap()
        .replace(
            "\"artifact_bytes\": 5",
            "\"artifact_bytes\": 9223372036854775807",
        );
    assert!(manifest != String::from_utf8(files["model-package.json"].clone()).unwrap());
    files.insert("model-package.json".to_string(), manifest.into_bytes());

    let server = PackageServer::new(files);
    let cache = tempfile::tempdir().unwrap();
    let acquisition = acquisition(cache.path(), &server.endpoint);
    let error = acquisition
        .resolve_hf_package_to_local("hf://owner/repo", 0, 1, false, false)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("not enough disk space to download owner/repo@main"),
        "{error}"
    );
    let requests = server.requests.lock().unwrap().clone();
    assert!(
        requests
            .iter()
            .any(|path| path.ends_with("/resolve/main/model-package.json")),
        "{requests:?}"
    );
    assert!(
        !requests.iter().any(|path| path.contains("layer-000")
            || path.ends_with("/resolve/main/shared/metadata.gguf")),
        "a package file was requested before the refusal: {requests:?}"
    );
}

/// The preflight counts the bytes still to fetch, so an artifact whose
/// `.incomplete` blob already holds all but a few bytes is not refused for
/// space it already occupies. Counting full artifact sizes instead (the
/// review's case) turns this back into the disk refusal.
#[test]
fn a_partially_downloaded_artifact_is_not_refused_for_bytes_it_already_has() {
    let mut files = fixture_files();
    let cache = tempfile::tempdir().unwrap();
    // Declared bigger than any host's free space, so reverting to full-size
    // counting is a refusal everywhere; only the remainder is fetched.
    let declared = skippy_cache::fsinfo::available_bytes(cache.path()).unwrap() + 1099511627776;
    let manifest = String::from_utf8(files["model-package.json"].clone())
        .unwrap()
        .replace(
            "\"artifact_bytes\": 5",
            &format!("\"artifact_bytes\": {declared}"),
        );
    assert!(manifest != String::from_utf8(files["model-package.json"].clone()).unwrap());
    files.insert("model-package.json".to_string(), manifest.into_bytes());

    let server = PackageServer::new(files);
    // A sparse `.incomplete` blob (the HF cache layout cache::blob_path uses)
    // holding all but 5 bytes of the layer, keyed by its sha256.
    let blob_dir = cache.path().join("models--owner--repo/blobs");
    fs::create_dir_all(&blob_dir).unwrap();
    let incomplete = blob_dir.join(format!("{}.incomplete", sha256_hex(b"layer")));
    fs::File::create(&incomplete)
        .unwrap()
        .set_len(declared - 5)
        .unwrap();

    let acquisition = acquisition(cache.path(), &server.endpoint);
    let error = acquisition
        .resolve_hf_package_to_local("hf://owner/repo", 0, 1, false, false)
        .unwrap_err()
        .to_string();
    assert!(!error.contains("not enough disk space"), "{error}");
    // The download ran: the layer was requested and the inflated manifest size
    // then failed verification, not the disk check.
    assert!(error.contains("package part size mismatch"), "{error}");
    let requests = server.requests.lock().unwrap().clone();
    assert!(
        requests.iter().any(|path| path.contains("layer-000")),
        "{requests:?}"
    );
}
