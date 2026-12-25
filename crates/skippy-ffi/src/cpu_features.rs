//! Whether this CPU can run a native runtime. ggml doesn't check: its first
//! call would end the process with an illegal instruction.

use crate::NativeRuntimeLoadError;

/// An instruction set, the ggml function that says whether the runtime is
/// compiled for it, and whether this CPU has it.
pub(crate) type CpuFeature = (&'static str, &'static [u8], bool);

/// Refuses a runtime compiled for instruction sets this CPU lacks. One without
/// a ggml function counts as not compiled for it, so `tests.rs` links them all.
pub(crate) fn check(
    features: &[CpuFeature],
    compiled_for: impl Fn(&[u8]) -> bool,
) -> Result<(), NativeRuntimeLoadError> {
    let missing: Vec<_> = features
        .iter()
        .filter(|(_, query, cpu_has)| compiled_for(query) && !cpu_has)
        .map(|(name, ..)| *name)
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(NativeRuntimeLoadError::CpuFeaturesMissing(missing))
}

/// ggml has no function for SSE4.2, but every CPU with AVX has it.
#[cfg(target_arch = "x86_64")]
pub(crate) fn this_cpu() -> Vec<CpuFeature> {
    use std::arch::is_x86_feature_detected as cpu_has;
    vec![
        ("AVX", b"ggml_cpu_has_avx\0", cpu_has!("avx")),
        ("AVX2", b"ggml_cpu_has_avx2\0", cpu_has!("avx2")),
        ("AVX512F", b"ggml_cpu_has_avx512\0", cpu_has!("avx512f")),
        ("BMI2", b"ggml_cpu_has_bmi2\0", cpu_has!("bmi2")),
        ("F16C", b"ggml_cpu_has_f16c\0", cpu_has!("f16c")),
        ("FMA", b"ggml_cpu_has_fma\0", cpu_has!("fma")),
    ]
}

/// shortcut: only x86-64 is checked, add another architecture when a runtime
/// released for it needs more than the oldest CPU it should run on.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn this_cpu() -> Vec<CpuFeature> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::{CpuFeature, NativeRuntimeLoadError, check};

    const SANDY_BRIDGE: [CpuFeature; 4] = [
        ("AVX", b"avx", true),
        ("AVX2", b"avx2", false),
        ("AVX512F", b"avx512", false),
        ("FMA", b"fma", false),
    ];

    #[test]
    fn a_runtime_for_a_newer_cpu_is_refused_by_the_features_it_needs() {
        let refusal = check(&SANDY_BRIDGE, |query| query != b"avx512").unwrap_err();

        assert_eq!(
            refusal,
            NativeRuntimeLoadError::CpuFeaturesMissing(vec!["AVX2", "FMA"])
        );
        assert_eq!(
            refusal.to_string(),
            "the native runtime is compiled for CPU features this machine lacks: AVX2, FMA"
        );
    }

    #[test]
    fn a_runtime_for_this_cpu_or_an_older_one_loads() {
        assert_eq!(check(&SANDY_BRIDGE, |query| query == b"avx"), Ok(()));
        assert_eq!(check(&SANDY_BRIDGE, |_| false), Ok(()));
    }
}
