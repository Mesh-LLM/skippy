use super::{add, align, identifier, multiply};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::json;

const TENSOR_ALIGNMENT: u64 = 256;

/// Physical source record. Tensor offsets are payload-relative, not absolute.
/// Resource records have no shape/format/layout; their exposed shape is empty.
/// For tensors an empty shape is a valid scalar containing exactly one element.
#[derive(Clone, Debug)]
pub struct Object {
    pub id: String,
    pub kind: String,
    pub format: Option<String>,
    pub layout: Option<String>,
    pub shape: Vec<u64>,
    pub encoding: Option<String>,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum WireObject {
    #[serde(rename = "tensor")]
    Tensor {
        id: String,
        format: String,
        layout: String,
        shape: Vec<u64>,
        offset: u64,
        bytes: u64,
    },
    #[serde(rename = "resource")]
    Resource {
        id: String,
        encoding: String,
        offset: u64,
        bytes: u64,
    },
}

impl<'de> Deserialize<'de> for Object {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Ok(match WireObject::deserialize(deserializer)? {
            WireObject::Tensor {
                id,
                format,
                layout,
                shape,
                offset,
                bytes,
            } => Self {
                id,
                kind: "tensor".to_owned(),
                format: Some(format),
                layout: Some(layout),
                shape,
                encoding: None,
                offset,
                bytes,
            },
            WireObject::Resource {
                id,
                encoding,
                offset,
                bytes,
            } => Self {
                id,
                kind: "resource".to_owned(),
                format: None,
                layout: None,
                shape: Vec::new(),
                encoding: Some(encoding),
                offset,
                bytes,
            },
        })
    }
}

impl Serialize for Object {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut value =
            json!({"id": self.id, "kind": self.kind, "offset": self.offset, "bytes": self.bytes});
        if self.kind == "tensor" {
            value["shape"] = json!(self.shape);
            value["format"] = json!(self.format);
            value["layout"] = json!(self.layout);
        } else {
            value["encoding"] = json!(self.encoding);
        }
        value.serialize(serializer)
    }
}

fn elements(shape: &[u64]) -> Result<u64> {
    ensure!(shape.len() <= 16, "NInfer tensor rank exceeds 16");
    shape.iter().try_fold(1, |product, &dimension| {
        ensure!(dimension > 0, "NInfer shape dimensions must be positive");
        multiply(product, dimension)
    })
}

impl Object {
    pub fn logical_elements(&self) -> Result<u64> {
        ensure!(
            self.kind == "tensor",
            "resource objects have no logical tensor elements"
        );
        elements(&self.shape)
    }

    /// Whether this reader recognizes AND validates the byte representation.
    /// This is not model/kernel qualification. Unknown formats/layouts/encodings
    /// remain inspectable metadata but MUST NOT be executed by assuming a codec.
    pub fn encoding_supported(&self) -> bool {
        self.require_supported_encoding().is_ok()
    }

    pub fn require_supported_encoding(&self) -> Result<()> {
        if self.kind == "resource" {
            ensure!(
                self.encoding.as_deref() == Some("raw_bytes_v1"),
                "unsupported NInfer resource encoding"
            );
            return Ok(());
        }
        let expected = self
            .encoded_size()?
            .context("unsupported NInfer tensor format/layout; metadata-only object")?;
        ensure!(
            self.bytes == expected,
            "NInfer object {} encoded length mismatch: expected {expected}, got {}",
            self.id,
            self.bytes
        );
        ensure!(
            self.offset.is_multiple_of(TENSOR_ALIGNMENT),
            "NInfer tensor {} is not 256-byte aligned",
            self.id
        );
        Ok(())
    }

    pub(super) fn validate(&self) -> Result<()> {
        identifier(&self.id)?;
        ensure!(self.bytes > 0, "NInfer object {} is empty", self.id);
        add(self.offset, self.bytes)?;
        if self.kind == "resource" {
            identifier(
                self.encoding
                    .as_deref()
                    .context("missing resource encoding")?,
            )?;
            return Ok(());
        }
        self.logical_elements()?;
        identifier(self.format.as_deref().context("missing tensor format")?)?;
        identifier(self.layout.as_deref().context("missing tensor layout")?)?;
        if known_layout(self.layout.as_deref().unwrap_or_default()) {
            ensure!(
                self.offset.is_multiple_of(TENSOR_ALIGNMENT),
                "NInfer tensor {} is not 256-byte aligned",
                self.id
            );
        }
        if let Some(expected) = self.encoded_size()? {
            ensure!(
                self.bytes == expected,
                "NInfer object {} encoded length mismatch: expected {expected}, got {}",
                self.id,
                self.bytes
            );
        }
        Ok(())
    }

    fn encoded_size(&self) -> Result<Option<u64>> {
        let format = self.format.as_deref().context("missing tensor format")?;
        let layout = self.layout.as_deref().context("missing tensor layout")?;
        // Future codecs can be retained for diagnostics; neither a familiar
        // layout name nor format name by itself grants executable support.
        if !known_layout(layout) || !known_format(format) {
            return Ok(None);
        }
        let count = self.logical_elements()?;
        let size = match (layout, format) {
            ("contiguous_le_v1", "bf16") => multiply(count, 2)?,
            ("contiguous_le_v1", "fp32" | "int32") => multiply(count, 4)?,
            ("row_scale_v1", "fp8_e4m3fn_row_bf16") => {
                let [n, _] = self.matrix()?;
                add(align(count, 256)?, multiply(n, 2)?)?
            }
            ("block_scale_k16_m128x4_v1", "nvfp4") => {
                let [n, k] = self.matrix()?;
                ensure!(
                    n % 128 == 0 && k % 64 == 0,
                    "NVFP4 requires N divisible by 128 and K by 64"
                );
                add(add(align(count / 2, 256)?, count / 16)?, 4)?
            }
            ("row_split_k128_v1", "q4_g64_fp16") => self.row_split_size(4, 64)?,
            ("row_split_k128_v1", "q5_g64_fp16") => self.row_split_size(5, 64)?,
            ("row_split_k128_v1", "q6_g64_fp16") => self.row_split_size(6, 64)?,
            ("row_split_k128_v1", "q8_g32_fp16") => self.row_split_size(8, 32)?,
            _ => bail!("NInfer known format {format} is incompatible with layout {layout}"),
        };
        Ok(Some(size))
    }

    fn matrix(&self) -> Result<[u64; 2]> {
        self.shape
            .as_slice()
            .try_into()
            .context("NInfer packed layout requires rank two")
    }

    fn row_split_size(&self, bits: u64, group: u64) -> Result<u64> {
        let [n, k] = self.matrix()?;
        let padded_elements = multiply(n, align(k, 128)?)?;
        let base = if bits == 8 {
            padded_elements
        } else {
            padded_elements / 2
        };
        let high = match bits {
            5 => padded_elements / 8,
            6 => padded_elements / 4,
            _ => 0,
        };
        let scales = multiply(padded_elements / group, 2)?;
        add(add(align(base, 256)?, align(high, 256)?)?, scales)
    }
}

fn known_layout(layout: &str) -> bool {
    matches!(
        layout,
        "contiguous_le_v1" | "row_scale_v1" | "block_scale_k16_m128x4_v1" | "row_split_k128_v1"
    )
}

fn known_format(format: &str) -> bool {
    matches!(
        format,
        "bf16"
            | "fp32"
            | "int32"
            | "fp8_e4m3fn_row_bf16"
            | "nvfp4"
            | "q4_g64_fp16"
            | "q5_g64_fp16"
            | "q6_g64_fp16"
            | "q8_g32_fp16"
    )
}
