use super::{Ready, tokenizer::BundleTokenizer};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use skippy_inference_api::{InferenceErrorKind, InferenceResult, RequestId};
use skippy_specialize::trace::GenerationTrace;
use skippy_tokenizer::Tokenizer;
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::PathBuf,
    time::Instant,
};

pub(super) struct Sink {
    directory: PathBuf,
    binary_sha256: String,
    clock: Instant,
}

#[derive(Serialize)]
pub(super) struct Record<'a> {
    pub input_ids: &'a [u32],
    pub output_ids: &'a [u32],
    pub observation: GenerationTrace,
    pub queue_wait_ns: u64,
    pub admitted_ns: u64,
    pub first_selection_ns: Option<u64>,
    /// Same clock as `first_selection_ns`; written once a second ID is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub second_selection_ns: Option<u64>,
    pub owner_released_ns: Option<u64>,
    pub owner_available: bool,
}

pub(super) struct Witness<'a> {
    sink: &'a Sink,
    file: File,
    id: RequestId,
    admitted_ns: u64,
}

impl Sink {
    pub fn new(directory: PathBuf) -> Result<Self> {
        let meta = directory
            .metadata()
            .context("open NInfer qualification directory")?;
        ensure!(
            meta.is_dir(),
            "NInfer qualification storage must be a directory"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            ensure!(
                meta.permissions().mode() & 0o077 == 0,
                "NInfer qualification directory must be private"
            );
        }
        // On Linux this descriptor identifies the running executable even if
        // the filename used to launch it has since been replaced.
        #[cfg(target_os = "linux")]
        let executable = PathBuf::from("/proc/self/exe");
        #[cfg(not(target_os = "linux"))]
        let executable = std::env::current_exe()?;
        let mut digest = Sha256::new();
        let mut file = File::open(executable)?;
        let mut buffer = [0; 16 * 1024];
        loop {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
        Ok(Self {
            directory,
            binary_sha256: hex::encode(digest.finalize()),
            clock: Instant::now(),
        })
    }

    pub fn now_ns(&self) -> u64 {
        nanos(self.clock.elapsed())
    }

    pub fn begin(&self, id: RequestId) -> Result<Witness<'_>> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options
            .open(
                self.directory
                    .join(format!("{}.json", id.as_ref().hyphenated())),
            )
            .context("create private NInfer qualification witness")?;
        Ok(Witness {
            sink: self,
            file,
            id,
            admitted_ns: self.now_ns(),
        })
    }
}

impl Witness<'_> {
    pub fn admitted_ns(&self) -> u64 {
        self.admitted_ns
    }

    pub fn now_ns(&self) -> u64 {
        self.sink.now_ns()
    }

    pub fn finish<T>(
        mut self,
        ready: &Ready,
        tokenizer: &BundleTokenizer,
        result: &InferenceResult<T>,
        record: Record<'_>,
    ) -> Result<()> {
        let status = match result {
            Ok(_) => "completed",
            Err(error) if error.kind() == InferenceErrorKind::Cancelled => "cancelled",
            Err(_) => "failed",
        };
        serde_json::to_writer(
            &mut self.file,
            &serde_json::json!({
                "schema_version": 1,
                "request_id": self.id.as_ref().hyphenated().to_string(),
                "mode": "fixed_count_greedy",
                "status": status,
                "identity": ready,
                "tokenizer_id": tokenizer.identity().tokenizer_id,
                "chat_template_sha256": tokenizer.template_sha256,
                "binary_sha256": self.sink.binary_sha256,
                "request": record,
            }),
        )?;
        self.file.write_all(b"\n")?;
        self.file.sync_all()?;
        Ok(())
    }
}

pub(super) fn nanos(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}
