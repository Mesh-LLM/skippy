//! Direct pinned NInfer source with verified canonical runtime views.
//! No intermediate artifact is written, and no executable object claims a
//! physical source offset. Copies always use the original open descriptor.
use self::canonical::{HashWriter, canonical_directory, copy_view};
use super::{
    native_mtp_views::NativeMtpViews,
    native_views::{self, View},
};
use crate::artifact::{
    ninfer::NinferArtifact,
    schema::{Directory, ModelIdentity},
};
use anyhow::{Context, Result, ensure};
use std::{io::Write, path::Path};

pub(crate) const SOURCE_REPOSITORY: &str = "Neroued/ninfer:artifact";
const RECIPE_NAME: &str = "native-view-recipe.json";
const TOKENIZER_SHA256: &str = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3";
const MAX_TOKENIZER_BYTES: u64 = 32 * 1024 * 1024;
const CHAT_TEMPLATE_SHA256: &str =
    "a497db9e663941e6f7a05307c2bafa8374c12e142ad1fbea6229888d41f1ab16";
const GENERATION_CONFIG_SHA256: &str =
    "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e";

mod canonical;
mod mtp;

#[cfg(test)]
mod tests;

/// Pinned model bytes and a virtual logical inventory. Opening streams two full
/// file hashes plus all canonical view bytes; it does not allocate a full model.
pub struct NativeModelSource {
    source: NinferArtifact,
    directory: Directory,
    views: Vec<View>,
    recipe: Vec<u8>,
    mtp: mtp::VerifiedMtp,
    dirty: bool,
}

impl NativeModelSource {
    fn open(path: &Path) -> Result<Self> {
        let mut source = NinferArtifact::open(path)?;
        ensure!(
            source.file_bytes() == native_views::SOURCE_BYTES,
            "native source byte count differs from pinned artifact"
        );
        validate_source_pin(source.file_bytes(), &source.file_sha256()?)?;
        let views = native_views::plan(source.directory())?;
        let mtp = mtp::VerifiedMtp::resolve(&mut source)?;
        let recipe = recipe_bytes(source.directory_json())?;
        let directory = canonical_directory(&mut source, &views, &recipe)?;
        // Catch in-place changes while view hashes and permutations were computed.
        validate_source_pin(source.file_bytes(), &source.file_sha256()?)?;
        Ok(Self {
            source,
            directory,
            views,
            recipe,
            mtp,
            dirty: false,
        })
    }

    /// Open the pinned file and require that it holds the model `expected` names.
    pub fn open_for_identity(path: &Path, expected: &ModelIdentity) -> Result<Self> {
        expected.validate()?;
        let source = Self::open(path)?;
        ensure!(
            source.identity() == expected,
            "model source identity is not supported"
        );
        Ok(source)
    }

    pub const fn identity(&self) -> &ModelIdentity {
        &self.directory.identity
    }

    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    /// Read the pinned tokenizer from the original descriptor. The artifact
    /// format has no object checksum, so recheck the pinned SHA.
    pub fn tokenizer_json(&mut self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.copy_resource(
            "tokenizer.json",
            MAX_TOKENIZER_BYTES,
            TOKENIZER_SHA256,
            &mut bytes,
        )?;
        Ok(bytes)
    }

    pub fn chat_template(&mut self) -> Result<String> {
        let mut bytes = Vec::new();
        self.copy_resource(
            "chat_template.jinja",
            16 * 1024,
            CHAT_TEMPLATE_SHA256,
            &mut bytes,
        )?;
        Ok(String::from_utf8(bytes)?)
    }

    pub fn eos_ids(&mut self) -> Result<Vec<u32>> {
        #[derive(serde::Deserialize)]
        struct GenerationConfig {
            eos_token_id: Vec<u32>,
        }
        let mut bytes = Vec::new();
        self.copy_resource(
            "generation_config.json",
            4096,
            GENERATION_CONFIG_SHA256,
            &mut bytes,
        )?;
        Ok(serde_json::from_slice::<GenerationConfig>(&bytes)?.eos_token_id)
    }

    /// Resource keys from the verified text directory, not the tensor inventory.
    fn text_resources(&self) -> Result<&serde_json::Map<String, serde_json::Value>> {
        self.source
            .directory()
            .components
            .get("text")
            .and_then(|text| text.get("resources"))
            .and_then(serde_json::Value::as_object)
            .context("native text resources are missing")
    }

    fn copy_resource(
        &mut self,
        name: &str,
        bound: u64,
        digest: &str,
        destination: &mut impl Write,
    ) -> Result<()> {
        ensure!(!self.dirty, "native source is dirty after a failed copy");
        let result = self.check_resource(name, bound, digest, destination);
        if result.is_err() {
            self.dirty = true;
        }
        result
    }

    fn check_resource(
        &mut self,
        name: &str,
        bound: u64,
        digest: &str,
        destination: &mut impl Write,
    ) -> Result<()> {
        let id = self
            .text_resources()?
            .get(name)
            .and_then(serde_json::Value::as_str)
            .with_context(|| format!("native text resource {name} is missing"))?;
        let object = self
            .source
            .directory()
            .objects
            .iter()
            .find(|object| object.id == id && object.kind == "resource")
            .with_context(|| format!("native text resource {name} does not resolve"))?;
        let (id, bytes) = (object.id.clone(), object.bytes);
        ensure!(
            (1..=bound).contains(&bytes),
            "native resource {name} exceeds its byte bound or is empty"
        );
        let mut checked = HashWriter::new(destination);
        self.source.copy_object(&id, &mut checked)?;
        checked.finish(bytes, Some(digest))?;
        Ok(())
    }

    /// Draft metadata, checked against the pinned source before open returns.
    pub fn native_mtp_views(&self) -> Result<&NativeMtpViews> {
        ensure!(!self.dirty, "native source is dirty after a failed copy");
        Ok(&self.mtp.views)
    }

    /// Selected physical parents and their byte extents, in object-ID order.
    pub fn native_mtp_parents(&self) -> impl Iterator<Item = (&str, u64)> {
        self.mtp.parents()
    }

    /// Copy a selected physical parent, checking the digest saved at intake.
    /// Discard the destination and this source if the copy fails.
    pub fn copy_native_mtp_parent(
        &mut self,
        object_id: &str,
        destination: &mut impl Write,
    ) -> Result<u64> {
        ensure!(!self.dirty, "native source is dirty after a failed copy");
        let result = self
            .mtp
            .copy_parent(&mut self.source, object_id, destination);
        if result.is_err() {
            self.dirty = true;
        }
        result
    }

    /// Rehash canonical output during transfer. Error means that any destination
    /// bytes are invalid and must be discarded without execution. Further copies
    /// fail closed, even when the original error was a destination-write failure.
    pub fn copy_object(&mut self, name: &str, destination: &mut impl Write) -> Result<u64> {
        ensure!(!self.dirty, "native source is dirty after a failed copy");
        let result = self.copy_verified(name, destination);
        if result.is_err() {
            self.dirty = true;
        }
        result
    }

    fn copy_verified(&mut self, name: &str, destination: &mut impl Write) -> Result<u64> {
        let index = self
            .directory
            .objects
            .binary_search_by(|o| o.name.as_str().cmp(name))
            .map_err(|_| anyhow::anyhow!("native canonical object not found: {name}"))?;
        let object = &self.directory.objects[index];
        if name == RECIPE_NAME {
            let mut checked = HashWriter::new(destination);
            checked.write_all(&self.recipe)?;
            checked.finish(object.length, Some(&object.sha256))?;
        } else {
            let index = self
                .views
                .binary_search_by(|v| v.name.as_str().cmp(name))
                .map_err(|_| anyhow::anyhow!("native canonical view missing: {name}"))?;
            copy_view(
                &mut self.source,
                &self.views[index],
                destination,
                Some(&object.sha256),
            )?;
        }
        Ok(object.length)
    }
}

fn validate_source_pin(bytes: u64, digest: &str) -> Result<()> {
    ensure!(
        bytes == native_views::SOURCE_BYTES,
        "native source byte count differs from pinned artifact"
    );
    ensure!(
        digest == native_views::SOURCE_SHA256,
        "native source SHA256 differs from pinned artifact"
    );
    Ok(())
}

fn recipe_bytes(raw_directory: &[u8]) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&serde_json::json!({
        "schema_version": 1,
        "mapping_contract": native_views::MODEL_ID,
        "tensor_abi": native_views::LAYOUT,
        "source_sha256": native_views::SOURCE_SHA256,
        "source_bytes": native_views::SOURCE_BYTES,
        "raw_directory_json": std::str::from_utf8(raw_directory)?,
        "transform_contract": "copy; fused-row-split",
        "target": "text-only; no MTP; no synthetic KV scales",
    }))?)
}
