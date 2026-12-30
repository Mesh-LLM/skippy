//! An MTP companion cached beside its model is never taken for the model.
#![allow(unsafe_code, reason = "tests mutate process env")]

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

#[test]
#[serial]
fn the_mtp_layer_of_a_package_belongs_to_the_package() {
    let cache = Cache::new();
    // Every file of a layer package carries its source model's header.
    let layer = gguf(1, &["blk.2.nextn.eh_proj.weight"]);
    let layer = cache.add("owner/qwen3-layers", 'a', "layers/layer-00002.gguf", &layer);

    assert_eq!(local::model_ref_for_path(&layer), "owner/qwen3-layers");
}

async fn delete_paths(reference: &str) -> Vec<PathBuf> {
    delete::resolve_model_identifier(reference)
        .await
        .unwrap()
        .iter()
        .map(|path| path.canonicalize().unwrap())
        .collect()
}

#[tokio::test]
#[serial]
async fn deleting_by_quant_deletes_the_model() {
    let cache = Cache::new();
    // The Hub repository moved between the two downloads.
    let heads = cache.add("owner/delete", 'a', "mtp-qwen3-Q4_K_M.gguf", &companion());
    cache.add("owner/delete", 'a', "README.md", b"");
    let main = cache.add("owner/delete", 'b', "qwen3-Q4_K_M.gguf", &model());

    for (reference, expected) in [
        ("owner/delete:Q4_K_M", &main),
        ("owner/delete:mtp-qwen3-Q4_K_M", &heads),
        ("owner/delete/mtp-qwen3-Q4_K_M.gguf", &heads),
    ] {
        let expected = expected.canonicalize().unwrap();
        assert_eq!(delete_paths(reference).await, [expected], "{reference}");
    }
}

#[tokio::test]
#[serial]
async fn a_companion_in_a_folder_is_deleted_by_its_reference() {
    let cache = Cache::new();
    cache.add("owner/folder", 'a', "gguf/qwen3-Q4_K_M.gguf", &model());
    let heads = "gguf/mtp-qwen3-Q4_K_M.gguf";
    let heads = cache.add("owner/folder", 'a', heads, &companion());

    let reference = local::model_ref_for_path(&heads);
    assert_eq!(
        delete_paths(&reference).await,
        [heads.canonicalize().unwrap()]
    );
}

#[tokio::test]
#[serial]
async fn a_model_named_like_a_companion_is_deleted_by_its_reference() {
    let cache = Cache::new();
    cache.add("owner/named", 'a', "qwen3-Q4_K_M.gguf", &model());
    let named = cache.add("owner/named", 'a', "mtp-tiny-Q8_0.gguf", &model());

    let reference = local::model_ref_for_path(&named);
    assert_eq!(reference, "owner/named:Q8_0");
    assert_eq!(
        delete_paths(&reference).await,
        [named.canonicalize().unwrap()]
    );
}

#[tokio::test]
#[serial]
async fn deleting_takes_the_model_that_loading_takes() {
    let cache = Cache::new();
    cache.add("owner/two", 'a', "zeta-Q4_K_M.gguf", &model());
    let named = cache.add("owner/two", 'a', "mtp-a-Q4_K_M.gguf", &model());

    for reference in ["owner/two:Q4_K_M", "owner/two"] {
        assert_eq!(local::find_model_path(reference), named);
        assert_eq!(
            delete_paths(reference).await,
            [named.canonicalize().unwrap()],
            "{reference}"
        );
    }
}

#[tokio::test]
#[serial]
async fn deleting_takes_the_revision_that_loading_takes() {
    let cache = Cache::new();
    let revisions = ['3', 'c', '0', '7', 'f', '8', '1', 'e'];
    for revision in revisions {
        cache.add("owner/many", revision, "qwen3-Q4_K_M.gguf", &model());
    }

    for _ in revisions {
        let loaded = local::find_model_path("owner/many:Q4_K_M");
        assert_eq!(
            delete_paths("owner/many:Q4_K_M").await,
            [loaded.canonicalize().unwrap()]
        );
        std::fs::remove_file(loaded).unwrap();
    }
}

#[tokio::test]
#[serial]
async fn deleting_takes_the_split_model_that_loading_prefers() {
    let cache = Cache::new();
    cache.add("owner/split", '0', "qwen3-Q4_K_M.gguf", &model());
    let shards = [1, 2].map(|part| {
        // A subdirectory named after the other revision must not select it.
        let folder = "0".repeat(40);
        let file = format!("{folder}/qwen3-Q4_K_M-0000{part}-of-00002.gguf");
        cache.add("owner/split", 'f', &file, &model())
    });

    assert_eq!(local::find_model_path("owner/split:Q4_K_M"), shards[0]);
    assert_eq!(
        delete_paths("owner/split:Q4_K_M").await,
        shards.map(|shard| shard.canonicalize().unwrap())
    );
}

#[tokio::test]
#[serial]
async fn companions_that_share_a_file_name_are_told_apart_by_their_path() {
    let cache = Cache::new();
    for folder in ["BF16", "Q8_0"] {
        let file = format!("{folder}/mtp-qwen3.gguf");
        let heads = cache.add("owner/same", 'a', &file, &companion());
        assert_eq!(local::find_model_path(&format!("owner/same:{file}")), heads);
        assert_eq!(
            delete_paths(&format!("owner/same/{file}")).await,
            [heads.canonicalize().unwrap()]
        );
    }
}

#[tokio::test]
#[serial]
async fn deleting_what_was_resolved_leaves_other_revisions_alone() {
    let cache = Cache::new();
    let first = cache.add("owner/moved", 'a', "qwen3-Q4_K_M.gguf", &model());
    let other = cache.add("owner/moved", 'b', "qwen3-Q4_K_M.gguf", &model());
    let resolved = delete::resolve_model_identifier("owner/moved:Q4_K_M")
        .await
        .unwrap();
    let (gone, stays) = if resolved[0].canonicalize().unwrap() == first.canonicalize().unwrap() {
        (first, other)
    } else {
        (other, first)
    };
    // Someone else removes it in the meantime.
    std::fs::remove_file(gone).unwrap();

    // With nothing left to delete, this may be an error.
    let _ = delete::delete_model_files_in(&resolved, cache.root());
    assert!(stays.exists());
}
