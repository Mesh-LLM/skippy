//! Build-time verification shared with the offline artifact check.
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, ErrorKind},
    path::Path,
};

pub const PATH_ENV: &str = "SKIPPY_NINFER_PTX";
pub const SHA_ENV: &str = "SKIPPY_NINFER_PTX_SHA256";
const SOURCE: &str = "crates/skippy-specialize/kernels/nvptx";
const RECIPE: &str = "scripts/specialize-ptx.sh";

pub fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn verified_bytes(
    root: &Path,
    path: Option<&Path>,
    expected: Option<&str>,
    mut watch: impl FnMut(&Path),
) -> io::Result<Vec<u8>> {
    let path = path
        .filter(|path| path.is_absolute())
        .ok_or_else(|| invalid(format!("{PATH_ENV} must be an absolute staged path")))?;
    let expected = expected
        .filter(|sha| sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| invalid(format!("{SHA_ENV} must contain the producer's SHA-256")))?;
    let bytes = watched_read(path, &mut watch)?;
    let actual = sha256(&bytes);
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(invalid(format!(
            "NInfer PTX SHA-256 mismatch: expected {expected}, got {actual}"
        )));
    }
    let receipt = path.with_extension("ptx.receipt");
    let recipe = recipe_digest(root, &mut watch)?;
    let receipt = watched_read(&receipt, &mut watch)?;
    if receipt != format!("{actual} {recipe}\n").as_bytes() {
        return Err(invalid(
            "NInfer PTX producer receipt or source recipe mismatch",
        ));
    }
    Ok(bytes)
}

fn recipe_digest(root: &Path, watch: &mut impl FnMut(&Path)) -> io::Result<String> {
    let folder = root.join(SOURCE);
    // Track membership as well as bytes so adding a device source reruns verification.
    watch(&folder);
    // The producer is a shell script, so its records name the files with `/` on every host.
    let mut inputs = vec![
        RECIPE.to_owned(),
        format!("{SOURCE}/Cargo.lock"),
        format!("{SOURCE}/Cargo.toml"),
    ];
    for entry in fs::read_dir(folder)? {
        let name = entry?.file_name();
        if Path::new(&name).extension().is_some_and(|ext| ext == "rs") {
            let name = name
                .to_str()
                .ok_or_else(|| invalid("NInfer PTX source name is not UTF-8"))?;
            inputs.push(format!("{SOURCE}/{name}"));
        }
    }
    inputs.sort_unstable();
    let mut records = Sha256::new();
    for relative in inputs {
        let bytes = watched_read(&root.join(&relative), watch)?;
        records.update(format!("{}  {relative}\n", sha256(&bytes)));
    }
    Ok(hex::encode(records.finalize()))
}

fn watched_read(path: &Path, watch: &mut impl FnMut(&Path)) -> io::Result<Vec<u8>> {
    watch(path);
    fs::read(path)
        .map_err(|error| io::Error::new(error.kind(), format!("read {}: {error}", path.display())))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}
