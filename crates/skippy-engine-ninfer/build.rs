//! Embeds the staged NInfer PTX image in Linux `ninfer-cuda` builds after
//! verifying it against the producer's digest and source-recipe receipt.

#![allow(
    clippy::disallowed_methods,
    reason = "build script reads Cargo/build env"
)]

mod ninfer_ptx;

use std::{env, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if env::var_os("CARGO_FEATURE_NINFER_CUDA").is_none()
        || env::var("CARGO_CFG_TARGET_OS")?.as_str() != "linux"
    {
        return Ok(());
    }
    for name in [ninfer_ptx::PATH_ENV, ninfer_ptx::SHA_ENV] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let path = env::var_os(ninfer_ptx::PATH_ENV).map(PathBuf::from);
    let expected = env::var(ninfer_ptx::SHA_ENV).ok();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bytes = ninfer_ptx::verified_bytes(&root, path.as_deref(), expected.as_deref(), |p| {
        println!("cargo:rerun-if-changed={}", p.display());
    })?;
    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("Cargo did not provide OUT_DIR")?);
    fs::write(out.join("ninfer.ptx"), &bytes)?;
    println!(
        "cargo:rustc-env=SKIPPY_EMBEDDED_NINFER_PTX_SHA256={}",
        ninfer_ptx::sha256(&bytes)
    );
    Ok(())
}
