use super::super::native_views::{self, Transform, View};
use super::{RECIPE_NAME, SOURCE_REPOSITORY};
use crate::artifact::{
    ninfer::NinferArtifact,
    schema::{DType, Directory, ModelIdentity, Object, ObjectKind, SourceCheckpoint, align_up},
};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

pub(super) const MAX_TRANSFORM_BYTES: u64 = 128 * 1024 * 1024;

pub(super) fn canonical_directory(
    source: &mut NinferArtifact,
    views: &[View],
    recipe: &[u8],
) -> Result<Directory> {
    let recipe_sha256 = hex::encode(Sha256::digest(recipe));
    let mut objects = Vec::with_capacity(views.len() + 1);
    objects.push(Object {
        name: RECIPE_NAME.into(),
        kind: ObjectKind::Recipe,
        dtype: DType::U8,
        shape: vec![recipe.len() as u64],
        layout: "raw-v1".into(),
        offset: 0,
        length: recipe.len() as u64,
        sha256: recipe_sha256.clone(),
    });
    for view in views {
        let digest = copy_view(source, view, &mut io::sink(), None)?;
        objects.push(view.object(0, digest));
    }
    objects.sort_by(|a, b| a.name.cmp(&b.name));
    let mut end = 0;
    for object in &mut objects {
        object.offset = align_up(end)?;
        end = object
            .offset
            .checked_add(object.length)
            .context("virtual object extent overflow")?;
    }
    let directory = Directory {
        schema_version: 1,
        identity: ModelIdentity {
            model_id: native_views::MODEL_ID.into(),
            weights_id: format!("sha256:{}", native_views::SOURCE_SHA256),
        },
        recipe_sha256,
        source: SourceCheckpoint {
            repository: SOURCE_REPOSITORY.into(),
            revision: native_views::SOURCE_SHA256.into(),
        },
        objects,
    };
    // Placement validation applies to the virtual inventory only. Its identity
    // binds the whole native source.
    directory.validate(end)?;
    Ok(directory)
}

pub(super) fn copy_view(
    source: &mut NinferArtifact,
    view: &View,
    destination: &mut impl Write,
    expected: Option<&str>,
) -> Result<String> {
    let mut checked = HashWriter::new(destination);
    if matches!(view.transform, Transform::Copy) {
        ensure!(
            view.source_bytes == view.bytes,
            "native copy view extent mismatch"
        );
        let copied = source.read_object_range(
            &view.storage,
            view.offset,
            view.source_bytes,
            &mut checked,
        )?;
        ensure!(
            copied == view.source_bytes,
            "native copy source returned a short range"
        );
    } else {
        ensure!(
            view.source_bytes <= MAX_TRANSFORM_BYTES && view.bytes <= MAX_TRANSFORM_BYTES,
            "native transform exceeds bounded allocation limit"
        );
        let mut input = Vec::with_capacity(usize::try_from(view.source_bytes)?);
        let copied =
            source.read_object_range(&view.storage, view.offset, view.source_bytes, &mut input)?;
        ensure!(
            copied == view.source_bytes,
            "native transform source returned a short range"
        );
        let output = view.materialize(&input)?;
        checked.write_all(&output)?;
    }
    checked.finish(view.bytes, expected)
}

pub(super) struct HashWriter<'a, W> {
    destination: &'a mut W,
    digest: Sha256,
    bytes: u64,
}

impl<'a, W: Write> HashWriter<'a, W> {
    pub(super) fn new(destination: &'a mut W) -> Self {
        Self {
            destination,
            digest: Sha256::new(),
            bytes: 0,
        }
    }

    pub(super) fn finish(self, length: u64, expected: Option<&str>) -> Result<String> {
        ensure!(self.bytes == length, "native canonical byte count mismatch");
        let digest = hex::encode(self.digest.finalize());
        if let Some(expected) = expected {
            ensure!(
                digest == expected,
                "native canonical checksum mismatch; discard partial weights"
            );
        }
        Ok(digest)
    }
}

impl<W: Write> Write for HashWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.destination.write(bytes)?;
        self.digest.update(&bytes[..written]);
        self.bytes = self
            .bytes
            .checked_add(written as u64)
            .ok_or_else(|| io::Error::other("native hash byte count overflow"))?;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.destination.flush()
    }
}
