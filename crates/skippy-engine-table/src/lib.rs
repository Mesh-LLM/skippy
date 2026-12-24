//! A worked CPU example of a Skippy engine worker.
//!
//! The engine serves one tiny deterministic model: an `sktbl1` lookup table
//! from prompt to response (see [`table`]). [`TableAdapter`] supplies the
//! descriptor and loads the table into a [`TableBackend`]; the binary hands
//! the adapter to [`skippy_engine::run`].

mod backend;
mod request;
pub mod table;

use std::sync::Arc;

use skippy_engine::{
    Adapter, BackendOwner, BackendState, Descriptor, DescriptorError, ErrorKind, Load, LoadFailure,
    Loaded, Ready, ShutdownFailure, WeightsId,
};

pub use backend::TableBackend;
use table::{Table, TableError};

/// The descriptor printed for `--describe` and shipped as `engine.json`.
pub const DESCRIPTOR_JSON: &str = include_str!("../fixtures/descriptor.json");

pub struct TableAdapter {
    descriptor: Descriptor,
}

impl TableAdapter {
    /// Parses the built-in descriptor. Touches no file or device.
    pub fn new() -> Result<Self, DescriptorError> {
        let descriptor = Descriptor::from_json(DESCRIPTOR_JSON.trim_end().as_bytes())?;
        Ok(Self { descriptor })
    }
}

/// The table lives in memory, so nothing can fail for good and there is no
/// thread to join. An engine with a device reports a lost context or an ended
/// owner thread here, and joins that thread in `close`.
struct TableOwner;

impl BackendOwner for TableOwner {
    fn state(&self) -> BackendState {
        BackendState::Serving
    }

    fn close(self: Box<Self>) -> Result<(), ShutdownFailure> {
        Ok(())
    }
}

fn table_failure(error: TableError) -> LoadFailure {
    let kind = match error {
        TableError::Open => ErrorKind::NotFound,
        TableError::Read => ErrorKind::Unavailable,
        TableError::TooLarge => ErrorKind::TooLarge,
        _ => ErrorKind::InvalidRequest,
    };
    LoadFailure::new(kind, error.to_string())
}

fn invalid(message: &str) -> LoadFailure {
    LoadFailure::new(ErrorKind::InvalidRequest, message)
}

impl Adapter for TableAdapter {
    fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    fn load(&mut self, load: &Load) -> Result<Loaded, LoadFailure> {
        // This engine writes no token witnesses, so it cannot be qualified.
        if load.qualification_directory.is_some() {
            return Err(LoadFailure::new(
                ErrorKind::Unsupported,
                "qualification is not supported by this engine",
            ));
        }
        let file = table::read_file(load.model_path.as_path()).map_err(table_failure)?;
        if !self.descriptor.format().magic_hex.matches(&file.bytes) {
            return Err(table_failure(TableError::Magic));
        }
        // The ready reply reports the digest of the bytes actually read.
        let weights_id = WeightsId::parse(&format!("sha256:{}", file.sha256))
            .map_err(|_| invalid("table digest is malformed"))?;
        if weights_id != load.weights_id {
            return Err(invalid("table file does not match weights_id"));
        }
        let model = self
            .descriptor
            .model_for_weights(&weights_id)
            .ok_or_else(|| invalid("table file is not served by this engine"))?
            .clone();
        let profile = self
            .descriptor
            .profile(load.profile.as_str())
            .ok_or_else(|| invalid("profile is not offered by this engine"))?
            .clone();
        let table = Table::parse(&file.bytes).map_err(table_failure)?;
        let context = load.context.min(self.descriptor.max_context());
        let backend = TableBackend::new(
            model.model_id.to_string(),
            table,
            context,
            self.descriptor.max_output_tokens(),
        );
        let ready = Ready {
            protocol_version: skippy_engine::PROTOCOL_VERSION,
            engine_id: self.descriptor.id().clone(),
            profile,
            model_id: model.model_id,
            weights_id,
            context,
            device: None,
            image_sha256: None,
        };
        Ok(Loaded::new(ready, Arc::new(backend), TableOwner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_round_trips_exactly() {
        let adapter = TableAdapter::new().unwrap();
        let json = adapter.descriptor().to_json().unwrap();
        assert_eq!(
            Descriptor::from_json(json.as_bytes()).unwrap(),
            adapter.descriptor
        );
        let written: serde_json::Value = serde_json::from_str(&json).unwrap();
        let source: serde_json::Value = serde_json::from_str(DESCRIPTOR_JSON).unwrap();
        assert_eq!(written, source);
        assert_eq!(adapter.descriptor().priority(), 0);
    }

    #[test]
    fn descriptor_names_the_fixture_digest() {
        let adapter = TableAdapter::new().unwrap();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/english.sktbl");
        let file = table::read_file(&path).unwrap();
        let [model] = adapter.descriptor().models() else {
            panic!("expected one model");
        };
        assert_eq!(model.weights_id.hex_digest(), file.sha256);
        assert_eq!(model.model_id.to_string(), "table-example");
    }
}
