//! Revisions of a cached repository share the files that they have in common.
#![cfg(unix)]
#![allow(unsafe_code, reason = "tests mutate process env")]

use serial_test::serial;
use skippy_model_hf::store::delete::{NoDeleteCatalog, delete_model_by_identifier_with_catalog_in};
use skippy_model_hf::store::usage::{plan_model_cleanup_in, track_managed_model_usage_in};
use std::path::PathBuf;

struct Repo(tempfile::TempDir);

impl Repo {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        // SAFETY: the tests of this binary run serially.
        unsafe { std::env::set_var("HF_HUB_CACHE", root.path()) };
        Self(root)
    }

    /// Caches a revision with these files, each as `(name, blob)`, as a download does.
    fn cache<const N: usize>(&self, revision: &str, files: [(&str, &str); N]) -> [PathBuf; N] {
        let repo = self.0.path().join("models--owner--shared");
        let snapshot = repo.join("snapshots").join(revision.repeat(40));
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        let links = files.map(|(name, blob)| {
            std::fs::write(repo.join("blobs").join(blob), "weights").unwrap();
            let link = snapshot.join(name);
            std::os::unix::fs::symlink(format!("../../blobs/{blob}"), &link).unwrap();
            link
        });
        track_managed_model_usage_in(&self.records(), &links[0], &links, "shared", None, "test")
            .unwrap();
        links
    }

    fn records(&self) -> PathBuf {
        self.0.path().join("records")
    }

    /// The bytes that deleting `reference` frees.
    async fn delete(&self, reference: &str) -> anyhow::Result<u64> {
        delete_model_by_identifier_with_catalog_in(reference, &NoDeleteCatalog, &self.records())
            .await
            .map(|deleted| deleted.reclaimed_bytes)
    }
}

#[tokio::test]
#[serial]
async fn deleting_a_model_keeps_the_file_that_another_revision_uses() {
    let repo = Repo::new();
    let [first] = repo.cache("a", [("qwen3-Q8_0.gguf", "blob")]);
    let [second] = repo.cache("b", [("qwen3-Q8_0.gguf", "blob")]);

    assert_eq!(repo.delete("owner/shared:Q8_0").await.unwrap(), 0);
    assert_eq!([first.exists(), second.exists()], [false, true]);
    let plan = plan_model_cleanup_in(&repo.records(), None).unwrap();
    assert_eq!((plan.total_files, plan.total_bytes), (1, 7));

    assert_eq!(repo.delete("owner/shared:Q8_0").await.unwrap(), 7);
    let plan = plan_model_cleanup_in(&repo.records(), None).unwrap();
    assert!(plan.candidates.is_empty());
    assert!(repo.delete("owner/shared:Q8_0").await.is_err());
}

/// Revisions with a shard in common also share a usage record, which names the
/// shards of both.
#[tokio::test]
#[serial]
async fn deleting_a_split_model_keeps_every_shard_of_another_revision() {
    let repo = Repo::new();
    let shards = [
        "qwen3-Q8_0-00001-of-00002.gguf",
        "qwen3-Q8_0-00002-of-00002.gguf",
    ];
    let old = repo.cache("a", [(shards[0], "old-first"), (shards[1], "second")]);
    let new = repo.cache("b", [(shards[0], "new-first"), (shards[1], "second")]);

    let reference = format!("owner/shared@{}:Q8_0", "b".repeat(40));
    assert_eq!(repo.delete(&reference).await.unwrap(), 7);
    assert_eq!(new.map(|link| link.exists()), [false, false]);
    assert_eq!(old.map(|link| link.exists()), [true, true]);
    let plan = plan_model_cleanup_in(&repo.records(), None).unwrap();
    assert_eq!((plan.total_files, plan.total_bytes), (2, 14));
    assert!(plan.candidates[0].primary_path.exists());

    assert_eq!(repo.delete("owner/shared:Q8_0").await.unwrap(), 14);
}
