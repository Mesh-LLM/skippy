//! Whether an audit covers the Metal GPU, prefill kernel and macOS of a stage.
//!
//! A receipt names only `MTL0`, and the auditor checks its matrix products
//! against measured rounding. So a Metal stage issues receipts only on a
//! combination of GPU, prefill kernel and release of macOS that passed the
//! qualification: the kernel capture and the served audits and rechecks
//! on that kernel, and on that GPU the control that rejects a lower
//! quantization (RECEIPTS_MEASUREMENTS.md, the "Metal 2026-12-02" and
//! "Metal 2026-12-03" sections). [`QUALIFIED`] lists them. Every other Metal
//! stage serves without receipts, however close its GPU is to a listed one.
//!
//! llama.cpp has two prefill kernels for Metal and picks one when it opens
//! the GPU (`ggml-metal-device.m`, `has_tensor`), from the name of the GPU
//! and two environment variables. [`kernel`] follows the same rule, and
//! must follow a llama.cpp upgrade that changes it:
//!
//! - **The older kernel.** Its precision is written in llama.cpp's own
//!   shader: weights and activations in half precision, summed in f32.
//! - **The tensor API kernel**, the default on a GPU whose name contains
//!   `M5` or `M6`. Its rounding is Apple's and ships with macOS.
//!   `GGML_METAL_TENSOR_ENABLE` turns it on for an older GPU, where it
//!   rounds differently and has no profile.

/// A prefill kernel of llama.cpp's Metal backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    /// llama.cpp's own shader.
    Older,
    /// Apple's tensor API.
    TensorApi,
}

impl Kernel {
    fn name(self) -> &'static str {
        match self {
            Self::Older => "older",
            Self::TensorApi => "tensor API",
        }
    }
}

/// A combination that passed the qualification.
struct Qualified {
    /// The description of the GPU, as Metal names it.
    gpu: &'static str,
    kernel: Kernel,
    /// The release of macOS.
    macos: &'static str,
}

const fn qualified(gpu: &'static str, kernel: Kernel, macos: &'static str) -> Qualified {
    Qualified { gpu, kernel, macos }
}

/// The combinations that passed the qualification. Add one only with its
/// record in RECEIPTS_MEASUREMENTS.md.
const QUALIFIED: &[Qualified] = &[
    qualified("Apple M1", Kernel::Older, "27.2.1"),
    qualified("Apple M1 Ultra", Kernel::Older, "27.2.1"),
    qualified("Apple M2", Kernel::Older, "27.2.1"),
    qualified("Apple M3 Ultra", Kernel::Older, "27.2.1"),
    qualified("Apple M4", Kernel::Older, "26.5.2"),
    qualified("Apple M5 Pro", Kernel::Older, "27.2.1"),
    qualified("Apple M5 Pro", Kernel::TensorApi, "27.2.1"),
    qualified("Apple M5 Max", Kernel::Older, "27.2.1"),
    qualified("Apple M5 Max", Kernel::TensorApi, "27.2.1"),
    qualified("Apple M6", Kernel::Older, "27.2.1"),
    qualified("Apple M6", Kernel::TensorApi, "27.2.1"),
];

/// What `GGML_METAL_TENSOR_DISABLE` and `GGML_METAL_TENSOR_ENABLE` ask of
/// llama.cpp. Each counts when set, to any value, and the first wins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TensorApi {
    /// Neither is set: the name of the GPU decides.
    ByChip,
    /// `GGML_METAL_TENSOR_DISABLE`: every GPU runs the older kernel.
    Disabled,
    /// `GGML_METAL_TENSOR_ENABLE`: every GPU that can runs the tensor API
    /// kernel.
    Forced,
}

/// What decides the prefill kernel of a Metal stage besides its GPU, and
/// the release of macOS the stage runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Host {
    pub(super) tensor_api: TensorApi,
    /// The release of macOS, such as `27.2.1`, when the host reports one.
    pub(super) macos: Option<String>,
}

impl Host {
    /// The host this process runs on.
    pub(super) fn current() -> Self {
        let set = |name: &str| std::env::var_os(name).is_some();
        let tensor_api = if set("GGML_METAL_TENSOR_DISABLE") {
            TensorApi::Disabled
        } else if set("GGML_METAL_TENSOR_ENABLE") {
            TensorApi::Forced
        } else {
            TensorApi::ByChip
        };
        Self {
            tensor_api,
            macos: macos_release(),
        }
    }
}

/// The prefill kernel llama.cpp runs on the GPU `gpu`.
fn kernel(gpu: &str, tensor_api: TensorApi) -> Kernel {
    // as llama.cpp chooses: by a substring of the name, unless a variable is set
    let tensor = match tensor_api {
        TensorApi::Disabled => false,
        TensorApi::ByChip => gpu.contains("M5") || gpu.contains("M6"),
        TensorApi::Forced => true,
    };
    if tensor {
        Kernel::TensorApi
    } else {
        Kernel::Older
    }
}

fn is_qualified(gpu: &str, kernel: Kernel, macos: &str) -> bool {
    QUALIFIED
        .iter()
        .any(|entry| entry.gpu == gpu && entry.kernel == kernel && entry.macos == macos)
}

/// Why a Metal stage on the GPU `description` of `host` issues no receipts,
/// when it issues none.
pub(super) fn unaudited(description: Option<&str>, host: &Host) -> Option<String> {
    let gpu = description.unwrap_or("unknown");
    let macos = host.macos.as_deref().unwrap_or("unknown");
    let kernel = kernel(gpu, host.tensor_api);
    if is_qualified(gpu, kernel, macos) {
        return None;
    }
    let mut reason = format!(
        "the stage runs the {} prefill kernel on Metal GPU {gpu} on macOS {macos}, and an \
         audit covers Metal only on a GPU, kernel and macOS that passed the qualification",
        kernel.name()
    );
    if host.tensor_api == TensorApi::Forced && is_qualified(gpu, Kernel::Older, macos) {
        reason.push_str("; unset GGML_METAL_TENSOR_ENABLE to issue receipts");
    }
    Some(reason)
}

/// The release of macOS this process runs on, such as `27.2.1`.
#[cfg(target_os = "macos")]
fn macos_release() -> Option<String> {
    let mut value = [0_u8; 64];
    let mut len = value.len();
    // SAFETY: sysctlbyname writes at most `len` bytes into `value`.
    let status = unsafe {
        libc::sysctlbyname(
            c"kern.osproductversion".as_ptr(),
            value.as_mut_ptr().cast::<std::ffi::c_void>(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return None;
    }
    let release = std::ffi::CStr::from_bytes_until_nul(value.get(..len)?)
        .ok()?
        .to_str()
        .ok()?;
    (!release.is_empty()).then(|| release.to_string())
}

/// Metal runs on macOS alone.
#[cfg(not(target_os = "macos"))]
fn macos_release() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::{Host, Kernel, QUALIFIED, TensorApi, kernel, unaudited};

    fn host(tensor_api: TensorApi, macos: Option<&str>) -> Host {
        Host {
            tensor_api,
            macos: macos.map(str::to_string),
        }
    }

    /// Why a stage on `gpu` and `macos` with neither variable set issues
    /// no receipts.
    fn by_chip(gpu: &str, macos: &str) -> Option<String> {
        unaudited(Some(gpu), &host(TensorApi::ByChip, Some(macos)))
    }

    #[test]
    fn the_kernel_follows_llama_cpp() {
        use TensorApi::{ByChip, Disabled, Forced};
        for gpu in ["Apple M1", "Apple M3 Ultra", "Apple M4 Max"] {
            assert_eq!(kernel(gpu, ByChip), Kernel::Older, "{gpu}");
            assert_eq!(kernel(gpu, Disabled), Kernel::Older, "{gpu}");
            assert_eq!(kernel(gpu, Forced), Kernel::TensorApi, "{gpu}");
        }
        for gpu in ["Apple M5", "Apple M5 Pro", "Apple M6 Max"] {
            assert_eq!(kernel(gpu, ByChip), Kernel::TensorApi, "{gpu}");
            assert_eq!(kernel(gpu, Disabled), Kernel::Older, "{gpu}");
            assert_eq!(kernel(gpu, Forced), Kernel::TensorApi, "{gpu}");
        }
    }

    #[test]
    fn every_qualified_combination_gets_receipts() {
        for entry in QUALIFIED {
            let tensor_api = match entry.kernel {
                Kernel::Older => TensorApi::Disabled,
                Kernel::TensorApi => TensorApi::Forced,
            };
            let host = host(tensor_api, Some(entry.macos));
            assert_eq!(unaudited(Some(entry.gpu), &host), None, "{}", entry.gpu);
        }
        // the kernel each measured GPU selects with neither variable set
        for (gpu, macos) in [
            ("Apple M1", "27.2.1"),
            ("Apple M1 Ultra", "27.2.1"),
            ("Apple M2", "27.2.1"),
            ("Apple M3 Ultra", "27.2.1"),
            ("Apple M4", "26.5.2"),
            ("Apple M5 Pro", "27.2.1"),
            ("Apple M5 Max", "27.2.1"),
            ("Apple M6", "27.2.1"),
        ] {
            assert_eq!(by_chip(gpu, macos), None, "{gpu} {macos}");
        }
    }

    #[test]
    fn an_unmeasured_gpu_gets_no_receipts() {
        for gpu in [
            "Apple M1 Pro",
            "Apple M1 Max",
            "Apple M2 Ultra",
            "Apple M3",
            "Apple M4 Pro",
            "Apple M4 Max",
            "Apple M5",
            "Apple M6 Max",
            "Apple M7",
            "Apple A18 Pro",
            "Apple Paravirtual device",
            "AMD Radeon Pro 5500M",
            "Intel(R) UHD Graphics 630",
            "apple m4",
            "Apple M",
            "",
        ] {
            for macos in ["26.5.2", "27.2.1"] {
                let reason = by_chip(gpu, macos).unwrap();
                assert!(reason.contains("passed the qualification"), "{reason}");
                assert!(reason.contains(&format!("Metal GPU {gpu} on")), "{reason}");
            }
        }
        let unknown = unaudited(None, &host(TensorApi::ByChip, Some("27.2.1"))).unwrap();
        assert!(unknown.contains("Metal GPU unknown"), "{unknown}");
    }

    #[test]
    fn an_unmeasured_macos_gets_no_receipts() {
        for (gpu, macos) in [
            ("Apple M5 Max", "27.2"),
            ("Apple M5 Max", "27.2.2"),
            ("Apple M6", "27.3"),
            ("Apple M6", "26.5.2"),
            // each of these ran on the other release alone
            ("Apple M4", "27.2.1"),
            ("Apple M1", "26.5.2"),
        ] {
            let reason = by_chip(gpu, macos).unwrap();
            assert!(reason.contains(&format!("on macOS {macos},")), "{reason}");
        }
        // nor does the older kernel of an M5 or M6 on such a release
        let disabled = host(TensorApi::Disabled, Some("27.3"));
        let reason = unaudited(Some("Apple M6"), &disabled).unwrap();
        assert!(reason.contains("the older prefill kernel"), "{reason}");
        let unknown = unaudited(Some("Apple M6"), &host(TensorApi::ByChip, None)).unwrap();
        assert!(unknown.contains("on macOS unknown,"), "{unknown}");
    }

    #[test]
    fn a_forced_tensor_kernel_on_an_older_gpu_gets_no_receipts() {
        for (gpu, macos) in [("Apple M1", "27.2.1"), ("Apple M4", "26.5.2")] {
            let reason = unaudited(Some(gpu), &host(TensorApi::Forced, Some(macos))).unwrap();
            assert!(reason.contains("the tensor API prefill kernel"), "{reason}");
            assert!(
                reason.contains("unset GGML_METAL_TENSOR_ENABLE"),
                "{reason}"
            );
        }
        // no hint where the older kernel is not qualified either
        let forced = host(TensorApi::Forced, Some("27.2.1"));
        let reason = unaudited(Some("Apple M4 Max"), &forced).unwrap();
        assert!(!reason.contains("unset"), "{reason}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn this_mac_reports_its_release() {
        let release = super::macos_release().expect("kern.osproductversion");
        let mut parts = release.split('.');
        assert!(
            parts.clone().count() >= 2 && parts.all(|part| part.parse::<u32>().is_ok()),
            "{release}"
        );
    }
}
