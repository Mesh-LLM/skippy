#![allow(
    clippy::disallowed_methods,
    reason = "build script reads Cargo/build env"
)]

use std::fs;
use std::path::Path;

fn main() {
    watch_path(Path::new("proto"));
    compile_proto();
}

fn watch_path(path: &Path) {
    println!("cargo:rerun-if-changed={}", path.display());

    let Ok(meta) = fs::metadata(path) else {
        return;
    };

    if meta.is_dir() {
        let Ok(entries) = fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            watch_path(&entry.path());
        }
    }
}

#[expect(
    unsafe_code,
    reason = "single-threaded build script sets vendored PROTOC env"
)]
fn compile_proto() {
    // A PROTOC set by the builder, such as a distribution's own protoc, wins;
    // otherwise use the vendored one, so no protoc needs to be installed.
    println!("cargo:rerun-if-env-changed=PROTOC");
    if std::env::var_os("PROTOC").is_none() {
        let protoc = protoc_bin_vendored::protoc_bin_path().expect("vendored protoc");
        // SAFETY: Cargo runs this build script in its own process before crate code
        // starts; no application threads can observe this environment mutation.
        unsafe { std::env::set_var("PROTOC", protoc) };
    }

    let mut config = prost_build::Config::new();
    config.enum_attribute(
        ".skippy.stage.v1.StageControlResponse.response",
        "#[allow(clippy::large_enum_variant, reason = \"prost oneof variant size\")]",
    );
    config
        .compile_protos(&["proto/stage.proto"], &["proto"])
        .expect("compile skippy stage proto");
}
