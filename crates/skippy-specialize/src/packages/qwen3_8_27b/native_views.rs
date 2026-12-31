//! Checked canonical views of the pinned native artifact. No numeric conversion.
//! File framing and source integrity belong to the independent artifact reader.

mod mapping;
mod quant;
#[cfg(test)]
mod tests;
mod transforms;

use crate::artifact::ninfer::{Binding, Directory, Use};
use crate::artifact::schema::{DType, Object, ObjectKind};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

pub const MODEL_ID: &str = "qwen3.8-27b:text:ninfer-v3-control-v1";
pub const SOURCE_SHA256: &str = "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
pub const SOURCE_BYTES: u64 = 23_719_715_844;
pub const TEXT_TENSORS: usize = 1_589;
pub const TEXT_BYTES: u64 = 20_375_588_160;
pub const LAYOUT: &str = "safetensors-row-major-v1"; // Historical row-major consumer ABI, not provenance.

#[derive(Clone, Debug)]
pub(crate) enum Transform {
    Copy,
    Rows { row_bytes: usize, order: Vec<usize> },
}

#[derive(Clone, Debug)]
pub(crate) struct View {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub storage: String,
    pub offset: u64,
    pub source_bytes: u64,
    pub bytes: u64,
    pub transform: Transform,
}

impl View {
    pub fn object(&self, offset: u64, sha256: String) -> Object {
        Object {
            name: self.name.clone(),
            kind: ObjectKind::Tensor,
            dtype: self.dtype.clone(),
            shape: self.shape.clone(),
            layout: LAYOUT.into(),
            offset,
            length: self.bytes,
            sha256,
        }
    }

    pub fn materialize(&self, source: &[u8]) -> Result<Vec<u8>> {
        ensure!(
            source.len() as u64 == self.source_bytes,
            "native view source extent mismatch"
        );
        let bytes = transforms::forward(&self.transform, source)?;
        ensure!(
            bytes.len() as u64 == self.bytes,
            "native view output extent mismatch"
        );
        // All nontrivial permutations are verified against their inverse, byte for byte.
        transforms::verify_inverse(&self.transform, source, &bytes)?;
        Ok(bytes)
    }
}

#[derive(Clone, Debug)]
struct Storage {
    id: String,
    format: String,
    layout: String,
    shape: Vec<usize>,
    bytes: u64,
}

#[derive(Clone, Debug)]
struct Span {
    object: Storage,
    first: usize,
    end: usize,
}

struct Builder<'a> {
    bindings: &'a BTreeMap<String, Binding>,
    uses: &'a [Use],
    objects: BTreeMap<String, Storage>,
    used: BTreeSet<String>,
    views: Vec<View>,
}

pub(crate) fn plan(directory: &Directory) -> Result<Vec<View>> {
    let text = directory
        .components
        .get("text")
        .context("native text component missing")?;
    mapping::validate_config(&text["config"])?;
    let mut builder = Builder::new(directory)?;
    mapping::build(&mut builder)?;
    let text_names = directory
        .bindings
        .keys()
        .filter(|n| n.starts_with("text/"))
        .cloned()
        .collect::<BTreeSet<_>>();
    ensure!(
        builder.used == text_names,
        "native text binding coverage mismatch"
    );
    builder.views.sort_by(|a, b| a.name.cmp(&b.name));
    ensure!(
        builder.views.windows(2).all(|w| w[0].name != w[1].name),
        "duplicate canonical view"
    );
    ensure!(
        builder.views.len() == TEXT_TENSORS,
        "native canonical tensor count mismatch"
    );
    let bytes = builder.views.iter().try_fold(0_u64, |sum, v| {
        sum.checked_add(v.bytes).context("native total overflow")
    })?;
    ensure!(bytes == TEXT_BYTES, "native canonical byte count mismatch");
    Ok(builder.views)
}

impl Builder<'_> {
    fn new(directory: &Directory) -> Result<Builder<'_>> {
        let mut objects = BTreeMap::new();
        for item in directory
            .objects
            .iter()
            .filter(|item| item.kind == "tensor")
        {
            let shape = item
                .shape
                .iter()
                .copied()
                .map(usize::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            objects.insert(
                item.id.clone(),
                Storage {
                    id: item.id.clone(),
                    format: item
                        .format
                        .clone()
                        .context("native tensor format missing")?,
                    layout: item
                        .layout
                        .clone()
                        .context("native tensor layout missing")?,
                    shape,
                    bytes: item.bytes,
                },
            );
        }
        Ok(Builder {
            bindings: &directory.bindings,
            uses: &directory.uses,
            objects,
            used: BTreeSet::new(),
            views: Vec::new(),
        })
    }

    fn span(&mut self, name: &str) -> Result<Span> {
        let binding = self
            .bindings
            .get(name)
            .with_context(|| format!("missing native binding {name}"))?;
        self.used.insert(name.into());
        self.binding_span(binding)
    }

    fn binding_span(&self, binding: &Binding) -> Result<Span> {
        let (id, range) = match binding {
            Binding::Object { object } => (object, None),
            Binding::Parts { parts } => {
                let [part] = parts.as_slice() else {
                    anyhow::bail!("this model requires one parent per source binding");
                };
                (&part.object, Some(part.range))
            }
        };
        let object = self
            .objects
            .get(id)
            .context("binding references absent tensor")?
            .clone();
        let elements = product(&object.shape)?;
        let (first, end) = match range {
            Some([first, end]) => (usize::try_from(first)?, usize::try_from(end)?),
            None => (0, elements),
        };
        ensure!(
            first < end && end <= elements,
            "native element range out of bounds"
        );
        Ok(Span { object, first, end })
    }

    fn push(
        &mut self,
        name: &str,
        dtype: DType,
        shape: Vec<u64>,
        storage: &Storage,
        source: std::ops::Range<u64>,
        transform: Transform,
    ) -> Result<()> {
        ensure!(
            source.start < source.end && source.end <= storage.bytes,
            "native byte range out of bounds"
        );
        let word = match dtype {
            DType::Bf16 => 2,
            DType::F32 => 4,
            DType::Fp8E4m3 | DType::U8 => 1,
            _ => anyhow::bail!("unsupported canonical dtype"),
        };
        let elements = shape.iter().try_fold(1_u64, |p, &d| {
            p.checked_mul(d).context("view shape overflow")
        })?;
        let bytes = elements.checked_mul(word).context("view byte overflow")?;
        self.views.push(View {
            name: format!("tensors/{name}"),
            dtype,
            shape,
            storage: storage.id.clone(),
            offset: source.start,
            source_bytes: source.end - source.start,
            bytes,
            transform,
        });
        Ok(())
    }

    fn direct(&mut self, source: &str, name: &str, dtype: DType, shape: &[u64]) -> Result<()> {
        let span = self.span(source)?;
        let (format, word) = match dtype {
            DType::Bf16 => ("bf16", 2),
            DType::F32 => ("fp32", 4),
            _ => anyhow::bail!("invalid direct dtype"),
        };
        ensure!(
            span.object.format == format && span.object.layout == "contiguous_le_v1",
            "direct format mismatch for {source}"
        );
        let expected = shape.iter().try_fold(1_u64, |p, &d| {
            p.checked_mul(d).context("direct shape overflow")
        })?;
        ensure!(
            (span.end - span.first) as u64 == expected,
            "direct shape mismatch for {source}"
        );
        ensure!(
            span.object.bytes == product(&span.object.shape)? as u64 * word,
            "direct storage extent mismatch"
        );
        self.push(
            name,
            dtype,
            shape.to_vec(),
            &span.object,
            span.first as u64 * word..span.end as u64 * word,
            Transform::Copy,
        )
    }
}

fn product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |p, &d| {
        p.checked_mul(d).context("native shape overflow")
    })
}
fn aligned(x: u64) -> Result<u64> {
    x.checked_add(255)
        .map(|v| v / 256 * 256)
        .context("native alignment overflow")
}
