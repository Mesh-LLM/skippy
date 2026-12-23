//! An MTP companion cached beside its model is never taken for the model.

use serial_test::serial;
use skippy_model_hf::store::{delete, installed, local};
use std::path::{Path, PathBuf};

/// A GGUF header of a two-block model, with `nextn` MTP blocks after its trunk.
fn gguf(nextn: u32, tensors: &[&str]) -> Vec<u8> {
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&3u64.to_le_bytes());
    string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    string(&mut bytes, "qwen3moe");
    for (key, value) in [
        ("qwen3moe.block_count", 2 + nextn),
        ("qwen3moe.nextn_predict_layers", nextn),
    ] {
        string(&mut bytes, key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for tensor in tensors {
        string(&mut bytes, tensor);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
    }
    bytes
}

fn model() -> Vec<u8> {
    gguf(0, &["blk.0.attn_norm.weight", "blk.1.attn_norm.weight"])
}

fn companion() -> Vec<u8> {
    gguf(1, &["token_embd.weight", "blk.2.nextn.eh_proj.weight"])
}

struct Cache(tempfile::TempDir);

impl Cache {
    /// Points this process at an empty cache; every test here is `#[serial]`.
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        // SAFETY: the tests of this binary run serially.
        unsafe { std::env::set_var("HF_HUB_CACHE", root.path()) };
        Self(root)
    }

    fn root(&self) -> &Path {
        self.0.path()
    }

    fn add(&self, repo: &str, revision: char, file: &str, bytes: &[u8]) -> PathBuf {
        let path = self
            .root()
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(revision.to_string().repeat(40))
            .join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

#[test]
#[serial]
fn a_reference_without_a_file_name_finds_the_model() {
    let cache = Cache::new();
    let main = cache.add("owner/lookup", 'a', "qwen3-Q4_K_M.gguf", &model());
    let heads = cache.add("owner/lookup", 'a', "mtp-qwen3-Q4_K_M.gguf", &companion());

    // Naming the companion's own path must not claim the model's reference.
    let companion_ref = local::model_ref_for_path(&heads);
    assert_eq!(companion_ref, "owner/lookup:mtp-qwen3-Q4_K_M");

    assert_eq!(local::find_model_path("owner/lookup:Q4_K_M"), main);
    assert_eq!(local::find_model_path("owner/lookup"), main);
    for exact in ["mtp-qwen3-Q4_K_M.gguf", "mtp-qwen3-Q4_K_M"] {
        assert_eq!(
            local::find_model_path(&format!("owner/lookup:{exact}")),
            heads
        );
    }
}

#[test]
#[serial]
fn the_header_decides_over_the_file_name() {
    let cache = Cache::new();
    let main = cache.add("owner/names", 'a', "qwen3-MTP-Q4_K_M.gguf", &model());
    cache.add("owner/names", 'a', "heads-Q4_K_M.gguf", &companion());
    let mtp_model = cache.add("owner/names", 'a', "mtp-tiny-Q8_0.gguf", &model());

    assert_eq!(local::find_model_path("owner/names:Q4_K_M"), main);
    assert_eq!(local::find_model_path("owner/names:Q8_0"), mtp_model);
}

#[test]
#[serial]
fn a_companion_cached_without_its_model_is_a_miss() {
    let cache = Cache::new();
    cache.add("owner/alone", 'a', "mtp-qwen3-Q4_K_M.gguf", &companion());

    assert!(!local::find_model_path("owner/alone:Q4_K_M").exists());
    assert!(!local::find_model_path("owner/alone").exists());
}

#[test]
#[serial]
fn a_draft_reference_finds_a_companion_where_no_model_matches() {
    let cache = Cache::new();
    let heads = cache.add("owner/MTP-ONLY", 'a', "mtp-qwen3-Q4_K_M.gguf", &companion());
    for reference in ["owner/MTP-ONLY:Q4_K_M", "owner/MTP-ONLY"] {
        assert_eq!(local::find_draft_model_path(reference), heads);
    }
    assert!(!local::find_draft_model_path("owner/MTP-ONLY:Q8_0").exists());

    let draft = cache.add("owner/both", 'a', "qwen3-Q4_K_M.gguf", &model());
    cache.add("owner/both", 'a', "mtp-qwen3-Q4_K_M.gguf", &companion());
    assert_eq!(local::find_draft_model_path("owner/both:Q4_K_M"), draft);
}

#[test]
#[serial]
fn listings_hold_the_model_only() {
    let cache = Cache::new();
    let main = cache.add("owner/list", 'a', "qwen3-Q4_K_M.gguf", &model());
    cache.add("owner/list", 'a', "mtp-qwen3-BF16.gguf", &companion());

    assert_eq!(
        local::scan_installed_models_in(cache.root()),
        ["owner/list:Q4_K_M"]
    );
    let artifacts = installed::scan_installed_artifacts_in(cache.root());
    assert_eq!(
        artifacts
            .iter()
            .map(|entry| &entry.path)
            .collect::<Vec<_>>(),
        [&main]
    );
}

#[tokio::test]
#[serial]
async fn deleting_by_quant_deletes_the_model() {
    let cache = Cache::new();
    // The Hub repository moved between the two downloads.
    let heads = cache.add("owner/delete", 'a', "mtp-qwen3-Q4_K_M.gguf", &companion());
    let main = cache.add("owner/delete", 'b', "qwen3-Q4_K_M.gguf", &model());
    let same = |paths: Vec<PathBuf>, expected: &Path| {
        assert_eq!(paths, [expected.canonicalize().unwrap()]);
    };
    let resolve = async |reference: &str| {
        delete::resolve_model_identifier(reference)
            .await
            .unwrap()
            .iter()
            .map(|path| path.canonicalize().unwrap())
            .collect::<Vec<_>>()
    };

    same(resolve("owner/delete:Q4_K_M").await, &main);
    same(resolve("owner/delete:mtp-qwen3-Q4_K_M").await, &heads);
    same(resolve("owner/delete/mtp-qwen3-Q4_K_M.gguf").await, &heads);
}
