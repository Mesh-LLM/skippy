#[path = "../ninfer_ptx.rs"]
mod ninfer_ptx;

use ninfer_ptx::{PATH_ENV, SHA_ENV, sha256, verified_bytes};
use std::fs;

#[test]
fn only_bytes_from_the_current_pinned_producer_are_embeddable() {
    let stage = tempfile::tempdir().unwrap();
    let root = stage.path();
    let inputs = [
        ("crates/skippy-specialize/kernels/nvptx/Cargo.lock", "lock"),
        (
            "crates/skippy-specialize/kernels/nvptx/Cargo.toml",
            "manifest",
        ),
        (
            "crates/skippy-specialize/kernels/nvptx/lib.rs",
            "device source",
        ),
        ("scripts/specialize-ptx.sh", "pinned toolchain and target"),
    ];
    let mut records = String::new();
    for (name, contents) in inputs {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
        records.push_str(&format!("{}  {name}\n", sha256(contents.as_bytes())));
    }
    let path = root.join("kernels.ptx");
    let bytes = b".target sm_120a\n";
    let expected = sha256(bytes);
    let validate = |path, expected| verified_bytes(root, path, expected, |_| {});
    assert!(
        validate(None, Some(&expected))
            .unwrap_err()
            .to_string()
            .contains(PATH_ENV)
    );
    assert!(
        validate(Some(&path), None)
            .unwrap_err()
            .to_string()
            .contains(SHA_ENV)
    );
    assert_eq!(
        validate(Some(&path), Some(&expected)).unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
    fs::write(&path, bytes).unwrap();
    let wrong = "0".repeat(64);
    assert!(
        validate(Some(&path), Some(&wrong))
            .unwrap_err()
            .to_string()
            .contains("SHA-256 mismatch")
    );
    fs::write(
        path.with_extension("ptx.receipt"),
        format!("{expected} {}\n", sha256(records.as_bytes())),
    )
    .unwrap();
    assert_eq!(validate(Some(&path), Some(&expected)).unwrap(), bytes);
    fs::write(root.join(inputs[0].0), "updated device lock").unwrap();
    assert!(
        validate(Some(&path), Some(&expected))
            .unwrap_err()
            .to_string()
            .contains("source recipe mismatch")
    );
}
