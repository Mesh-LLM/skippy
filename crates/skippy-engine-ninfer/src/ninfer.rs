//! The resident engine: one model on one GPU, owned by a worker thread.

use std::{num::NonZeroUsize, path::PathBuf, sync::Arc};

use skippy_engine::BackendState;
use skippy_inference_api::backend::InferenceBackend;

#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod admission;
#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod backend;
#[cfg(all(target_os = "linux", feature = "ninfer-cuda"))]
mod cuda;
#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod job;
#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod qualification;
#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod request;
#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod tokenizer;
#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod transport;
#[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
mod worker;

pub const MODEL_ID: &str = "qwen3.8-27b:text:ninfer-v3-control-v1";
pub const WEIGHTS_ID: &str =
    "sha256:74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";

/// How the engine makes tokens, by the name that a load asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// Verify up to four tokens at a time from the model's MTP block. The default.
    Mtp4,
    /// Decode one token at a time.
    Ordinary,
    /// [`Self::Mtp4`], with the first token sent before the MTP block reads the prompt. If
    /// that then fails, the stream ends with an error after its first token.
    Mtp4Early,
    /// [`Self::Mtp4Early`], with full verifies replayed from captured CUDA graphs. Startup
    /// fails on a driver without the graph functions.
    Mtp4EarlyGraph,
}

impl Profile {
    pub const ALL: [Self; 4] = [
        Self::Mtp4,
        Self::Ordinary,
        Self::Mtp4Early,
        Self::Mtp4EarlyGraph,
    ];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Mtp4 => "mtp4",
            Self::Ordinary => "ordinary",
            Self::Mtp4Early => "mtp4-early",
            Self::Mtp4EarlyGraph => "mtp4-early-graph",
        }
    }

    #[must_use]
    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|profile| profile.id() == id)
    }
}

/// The one product the engine worker is qualified on.
pub const ENGINE_DEVICE_NAME: &str = "NVIDIA GeForce RTX 5090";
/// Least free device memory, whatever the profile and context. A long context can need more.
pub const ENGINE_MEMORY_FLOOR_BYTES: u64 = 27_013_878_752;
/// Oldest driver API that the engine is qualified with.
pub const MIN_DRIVER_API_VERSION: u32 = 13_050;
/// Largest resident capacity the CUDA owner admits.
pub const MAX_CONTEXT: u32 = 40_960;
/// Largest explicit `max_tokens` a request may ask for.
pub const MAX_OUTPUT_TOKENS: u32 = 513;

/// One engine to start.
#[derive(Clone, Debug)]
pub struct Config {
    pub profile: Profile,
    pub bundle: PathBuf,
    pub model_id: String,
    pub weights_id: String,
    /// Ordinal in the process's CUDA visibility mask, not the host's PCI order.
    pub cuda_ordinal: i32,
    /// The device at `cuda_ordinal` must have this UUID.
    pub cuda_uuid: String,
    /// Tokens of a request's prompt and output together.
    pub capacity: NonZeroUsize,
    /// Set only on a private qualification endpoint. Raw completion requests
    /// with a frontend request ID write exact IDs here and ignore EOS.
    /// Leave unset for ordinary serving. The directory must be private.
    pub qualification_directory: Option<PathBuf>,
}

#[derive(Debug, thiserror::Error)]
pub enum StartupError {
    #[error("NInfer bundle identity is not supported")]
    Identity,
    #[error("NInfer requires a Linux build with the ninfer-cuda feature")]
    Unavailable,
    #[error("NInfer startup failed: {0:#}")]
    Worker(#[source] anyhow::Error),
}

/// Verify the model file, check the device and load the engine. Run on a blocking thread.
pub fn start(config: Config) -> Result<Running, StartupError> {
    config.check_identity()?;
    open(config)
}

impl Config {
    fn check_identity(&self) -> Result<(), StartupError> {
        if self.model_id == MODEL_ID && self.weights_id == WEIGHTS_ID {
            Ok(())
        } else {
            Err(StartupError::Identity)
        }
    }
}

#[cfg(all(target_os = "linux", feature = "ninfer-cuda"))]
fn open(config: Config) -> Result<Running, StartupError> {
    worker::spawn(move |worker, ready| cuda::run(config, worker, ready))
        .map_err(StartupError::Worker)
}

#[cfg(not(all(target_os = "linux", feature = "ninfer-cuda")))]
fn open(_: Config) -> Result<Running, StartupError> {
    Err(StartupError::Unavailable)
}

/// The backend and shutdown handle for one resident model. Keep this handle
/// alive as long as the backend is in use; dropping it closes and joins the worker.
pub struct Running {
    #[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
    backend: Arc<backend::Backend>,
    #[cfg(not(any(test, all(target_os = "linux", feature = "ninfer-cuda"))))]
    backend: Arc<dyn InferenceBackend>,
    ready: Ready,
    #[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
    owner: worker::Owner,
}

/// The opened model and device, measured before anything was uploaded.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Ready {
    pub model_id: &'static str,
    pub weights_id: &'static str,
    pub cuda_ordinal: i32,
    pub cuda_uuid: String,
    pub driver_api_version: u32,
    pub total_bytes: u64,
    pub free_bytes: u64,
    /// Free bytes that the engine asked for: the higher of [`ENGINE_MEMORY_FLOOR_BYTES`] and
    /// what the profile and context need.
    pub memory_floor_bytes: u64,
    pub ptx_sha256: &'static str,
    /// Product name of the opened device.
    #[serde(skip)]
    pub device_name: String,
    /// `sm_` and the opened context's compute capability digits.
    #[serde(skip)]
    pub architecture: String,
}

impl Running {
    pub fn backend(&self) -> Arc<dyn InferenceBackend> {
        self.backend.clone()
    }

    pub const fn ready(&self) -> &Ready {
        &self.ready
    }

    /// Whether the resident owner still admits requests. A failed CUDA drain
    /// or a panic ends the owner for good, and a request that fails or is
    /// cancelled does not. The failure is visible before a failed drain's
    /// terminal reply reaches the caller. Returns at once.
    #[must_use]
    pub fn owner_state(&self) -> BackendState {
        #[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
        return self.owner.state();

        // This build cannot start an owner.
        #[cfg(not(any(test, all(target_os = "linux", feature = "ninfer-cuda"))))]
        BackendState::Failed
    }

    /// Close admission, cancel work, and report retirement after joining.
    /// Run on a blocking thread, as with startup and `Drop`.
    pub fn shutdown(self) -> anyhow::Result<()> {
        #[cfg(any(test, all(target_os = "linux", feature = "ninfer-cuda")))]
        return self.owner.shutdown();

        #[cfg(not(any(test, all(target_os = "linux", feature = "ninfer-cuda"))))]
        Err(anyhow::Error::new(StartupError::Unavailable))
    }
}

#[cfg(test)]
mod tests;
