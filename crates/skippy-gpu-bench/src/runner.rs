use crate::BenchmarkOutput;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkBackend {
    Metal,
    Cuda,
    Hip,
    Intel,
}

impl BenchmarkBackend {
    pub fn has_native_helper(self) -> bool {
        matches!(self, Self::Metal | Self::Cuda | Self::Hip)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkRunner {
    pub backend: BenchmarkBackend,
}

pub fn runner_for(
    os: &str,
    gpu_count: u8,
    gpu_name: Option<&str>,
    is_soc: bool,
) -> Option<BenchmarkRunner> {
    if gpu_count == 0 {
        tracing::debug!("no GPUs detected; skipping benchmark");
        return None;
    }

    if os == "macos" && is_soc {
        return Some(BenchmarkRunner {
            backend: BenchmarkBackend::Metal,
        });
    }

    if matches!(os, "linux" | "windows") {
        match benchmark_gpu_vendor(gpu_name.unwrap_or("")) {
            Some(BenchmarkBackend::Intel) => {
                tracing::info!(
                    "Intel GPU benchmark is not supported in standard Skippy builds; skipping"
                );
                return None;
            }
            Some(backend) => return Some(BenchmarkRunner { backend }),
            None if os == "linux" && is_soc => {
                tracing::warn!("Jetson benchmark is unvalidated for ARM CUDA; attempting");
                return Some(BenchmarkRunner {
                    backend: BenchmarkBackend::Cuda,
                });
            }
            None => {}
        }
    }

    tracing::warn!("could not identify benchmark runner for GPU platform: {gpu_name:?}");
    None
}

fn benchmark_gpu_vendor(gpu_name: &str) -> Option<BenchmarkBackend> {
    let name = gpu_name.to_uppercase();
    [
        (
            BenchmarkBackend::Cuda,
            ["NVIDIA", "ORIN", "NVGPU", "TEGRA"].as_slice(),
        ),
        (BenchmarkBackend::Hip, ["AMD", "RADEON"].as_slice()),
        (BenchmarkBackend::Intel, ["INTEL", "ARC"].as_slice()),
    ]
    .into_iter()
    .find(|(_, aliases)| aliases.iter().any(|alias| name.contains(alias)))
    .map(|(backend, _)| backend)
}

pub fn parse_benchmark_output(stdout: &[u8]) -> Option<Vec<BenchmarkOutput>> {
    match serde_json::from_slice::<Vec<BenchmarkOutput>>(stdout) {
        Ok(outputs) if !outputs.is_empty() => Some(outputs),
        Ok(_) => {
            tracing::debug!("benchmark returned empty device list");
            None
        }
        Err(err) => {
            report_benchmark_parse_error(stdout, &err);
            None
        }
    }
}

fn report_benchmark_parse_error(stdout: &[u8], error: &serde_json::Error) {
    let json = serde_json::from_slice::<serde_json::Value>(stdout).ok();
    let message = json.as_ref().and_then(|value| value.get("error")?.as_str());
    if let Some(message) = message {
        tracing::warn!("benchmark reported error: {message}");
    } else {
        tracing::warn!("failed to parse benchmark output: {error}");
    }
}
