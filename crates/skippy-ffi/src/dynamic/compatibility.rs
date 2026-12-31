use std::ffi::c_int;

use libloading::Library;

use crate::cpu_features::{CpuFeature, this_cpu};
use crate::{
    ABI_VERSION_MAJOR, ABI_VERSION_MINOR, ABI_VERSION_PATCH, AbiVersion, NativeRuntimeLoadError,
    runtime_abi_supported,
};

pub(super) fn check(libraries: &[Library]) -> Result<(), NativeRuntimeLoadError> {
    check_cpu_features(libraries, &this_cpu())?;
    check_runtime_abi(libraries)
}

/// Runs before any other call into the runtime. Opening the libraries is safe:
/// only ggml's CPU backend is compiled for these features, and it has no
/// load-time code.
fn check_cpu_features(
    libraries: &[Library],
    cpu: &[CpuFeature],
) -> Result<(), NativeRuntimeLoadError> {
    crate::cpu_features::check(cpu, |query| {
        libraries.iter().any(|library| {
            // SAFETY: each query takes nothing and returns a compile-time constant.
            unsafe { library.get::<unsafe extern "C" fn() -> c_int>(query) }
                .is_ok_and(|compiled_for| unsafe { compiled_for() } != 0)
        })
    })
}

type SkippyAbiVersionFn = unsafe extern "C" fn() -> AbiVersion;

fn check_runtime_abi(libraries: &[Library]) -> Result<(), NativeRuntimeLoadError> {
    let mut abi_version = None;
    for library in libraries.iter().rev() {
        if let Ok(symbol) = unsafe { library.get::<SkippyAbiVersionFn>(b"skippy_abi_version\0") } {
            abi_version = Some(unsafe { symbol() });
            break;
        }
    }
    let Some(version) = abi_version else {
        return Err(NativeRuntimeLoadError::Load(
            "native runtime symbol not found: skippy_abi_version".to_string(),
        ));
    };
    if !runtime_abi_supported(version) {
        return Err(NativeRuntimeLoadError::Load(format!(
            "native runtime ABI {}.{}.{} is not compatible with required ABI {}.{}.{}",
            version.major,
            version.minor,
            version.patch,
            ABI_VERSION_MAJOR,
            ABI_VERSION_MINOR,
            ABI_VERSION_PATCH,
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CpuFeature, check_cpu_features};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const SANDY_BRIDGE: [CpuFeature; 2] = [
        ("AVX", b"ggml_cpu_has_avx\0", true),
        ("AVX2", b"ggml_cpu_has_avx2\0", false),
    ];

    /// Compiles `source` to a shared library called `name` in `dir`.
    fn build(dir: &Path, name: &str, source: &str, linked: Option<&Path>) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(format!(
            "{}{name}{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        ));
        std::fs::write(dir.join("source.rs"), source).unwrap();
        let mut rustc = Command::new(std::env::var_os("RUSTC").unwrap_or("rustc".into()));
        rustc.args([
            "--edition=2024",
            "--crate-type=cdylib",
            "--crate-name=stand_in",
            "-o",
        ]);
        rustc.arg(&path).arg(dir.join("source.rs"));
        if let Some(linked) = linked {
            rustc.arg("-L").arg(linked);
            rustc.arg(format!("-Clink-arg=-Wl,-rpath,{}", linked.display()));
        }
        let output = rustc.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        path
    }

    /// A stand-in for ggml's CPU library that says what it's compiled for.
    fn cpu_library(dir: &Path, avx2: i32) -> PathBuf {
        let source = format!(
            r#"#[unsafe(no_mangle)] pub extern "C" fn ggml_cpu_has_avx() -> i32 {{ 1 }}
            #[unsafe(no_mangle)] pub extern "C" fn ggml_cpu_has_avx2() -> i32 {{ {avx2} }}"#
        );
        build(dir, "ggml-cpu", &source, None)
    }

    fn on_sandy_bridge(paths: &[&Path]) -> Result<(), String> {
        // SAFETY: the libraries are the stand-ins of this test.
        let open = |path: &&Path| unsafe { crate::dynamic_library::load(path) }.unwrap();
        let libraries: Vec<_> = paths.iter().map(open).collect();
        check_cpu_features(&libraries, &SANDY_BRIDGE).map_err(|error| error.to_string())
    }

    #[test]
    fn the_opened_copy_of_the_cpu_library_decides_and_not_its_folder() {
        let root =
            std::env::temp_dir().join(format!("skippy-ffi-cpu-copies-{}", std::process::id()));
        let normal = cpu_library(&root.join("lib"), 1);
        let avx = cpu_library(&root.join("cpu-avx"), 0);
        let mislabeled = cpu_library(&root.join("mislabeled").join("cpu-avx"), 1);

        assert_eq!(on_sandy_bridge(&[&avx]), Ok(()));
        for wrong in [vec![&*mislabeled], vec![&avx, &normal], vec![&normal, &avx]] {
            let refused = on_sandy_bridge(&wrong).expect_err("an AVX2 copy is open");
            assert!(refused.contains("lacks: AVX2"), "{refused}");
        }
        // Windows looks in the opened library only, not in those it links.
        #[cfg(unix)]
        {
            let source = r#"#[link(name = "ggml-cpu")] unsafe extern "C" { fn ggml_cpu_has_avx2() -> i32; }
            #[unsafe(no_mangle)] pub extern "C" fn llama() -> i32 { unsafe { ggml_cpu_has_avx2() } }"#;
            let primary = build(&root.join("primary"), "llama", source, normal.parent());
            let refused =
                on_sandy_bridge(&[&avx, &primary]).expect_err("llama opened the AVX2 copy");
            assert!(refused.contains("lacks: AVX2"), "{refused}");
        }
        // Windows can't delete a library that is still open.
        let _ = std::fs::remove_dir_all(root);
    }
}
