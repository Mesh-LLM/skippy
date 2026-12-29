//! Direct row reads and streaming projection over mapped GGUF weight matrices.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
#[cfg(any(target_os = "macos", test))]
use half::f16;
use runtimed_gguf::quant::dequant::dequant_tensor;
use runtimed_gguf::{GgmlDtype, GgufFile};

fn check_projection_cancel(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        bail!("ANE DFlash output head projection cancelled");
    }
    Ok(())
}

/// Projects ANE `draft_hidden` states `[rows, width]` to token IDs using the
/// target vocabulary matrix without duplicating `lm_head` inside Core ML.
pub trait OutputHeadProjector: Send + Sync {
    /// Returns one greedy token ID per row in `hidden` (`rows * width`, row-major).
    fn project_argmax(&self, hidden: &[f32], rows: usize, width: usize) -> Result<Vec<i32>>;

    /// Variant of [`OutputHeadProjector::project_argmax`] that honours cooperative
    /// cancellation before scheduling or executing device work.
    fn project_argmax_cancellable(
        &self,
        hidden: &[f32],
        rows: usize,
        width: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<i32>> {
        check_projection_cancel(cancel)?;
        self.project_argmax(hidden, rows, width)
    }
}

/// Memory-mapped GGUF 2D matrix `[rows, cols]` (`GGML` dims `[cols, rows]`) supporting
/// single-row dequantisation without materialising the full tensor.
pub(crate) struct GgufRowMatrix {
    gguf: GgufFile,
    tensor_name: String,
    rows: usize,
    cols: usize,
    dtype: GgmlDtype,
    row_bytes: usize,
    #[cfg(any(target_os = "macos", test))]
    scale: f32,
}

impl GgufRowMatrix {
    /// Searches both files for each tensor name before trying the next name.
    pub(crate) fn open_from_pair(
        primary: &Path,
        fallback: &Path,
        tensor_names: &[&str],
        expected_rows: usize,
        expected_cols: usize,
        scale: f32,
    ) -> Result<Self> {
        let primary_gguf =
            GgufFile::open(primary).with_context(|| format!("open GGUF {}", primary.display()))?;
        if let Some(&name) = tensor_names.first()
            && primary_gguf.tensor(name).is_some()
        {
            return Self::from_gguf(primary_gguf, name, expected_rows, expected_cols, scale);
        }
        let fallback_gguf = GgufFile::open(fallback)
            .with_context(|| format!("open GGUF {}", fallback.display()))?;
        for &name in tensor_names {
            if primary_gguf.tensor(name).is_some() {
                return Self::from_gguf(primary_gguf, name, expected_rows, expected_cols, scale);
            }
            if fallback_gguf.tensor(name).is_some() {
                return Self::from_gguf(fallback_gguf, name, expected_rows, expected_cols, scale);
            }
        }
        bail!(
            "neither {} nor {} contains {:?}",
            primary.display(),
            fallback.display(),
            tensor_names
        )
    }

    pub(crate) fn from_gguf(
        gguf: GgufFile,
        tensor_name: &str,
        expected_rows: usize,
        expected_cols: usize,
        scale: f32,
    ) -> Result<Self> {
        #[cfg(not(any(target_os = "macos", test)))]
        let _ = scale; // Only the embedding reader applies a per-row scale.
        if expected_rows == 0 || expected_cols == 0 {
            bail!("GGUF matrix dimensions must be non-zero");
        }
        let info = gguf
            .tensor(tensor_name)
            .with_context(|| format!("missing GGUF tensor {tensor_name}"))?;
        let expected_dims = [expected_cols as u64, expected_rows as u64];
        if info.dims != expected_dims {
            bail!(
                "GGUF tensor {tensor_name} shape {:?} != {:?}",
                info.dims,
                expected_dims
            );
        }
        let (block_elems, block_bytes) = info
            .dtype
            .block()
            .with_context(|| format!("unsupported GGUF tensor dtype {:?}", info.dtype))?;
        if !expected_cols.is_multiple_of(block_elems) {
            bail!(
                "GGUF tensor {tensor_name} width {expected_cols} is not aligned to dtype block size {block_elems}"
            );
        }
        let row_bytes = (expected_cols / block_elems)
            .checked_mul(block_bytes)
            .context("GGUF row byte size overflow")?;
        let total_bytes = expected_rows
            .checked_mul(row_bytes)
            .context("GGUF matrix byte size overflow")?;
        let raw_len = gguf
            .tensor_bytes(info)
            .with_context(|| format!("validate GGUF tensor {tensor_name} bounds"))?
            .len();
        if raw_len != total_bytes {
            bail!("GGUF tensor {tensor_name} byte length {raw_len} != expected {total_bytes}");
        }
        Ok(Self {
            dtype: info.dtype,
            tensor_name: tensor_name.to_owned(),
            gguf,
            rows: expected_rows,
            cols: expected_cols,
            row_bytes,
            #[cfg(any(target_os = "macos", test))]
            scale,
        })
    }

    #[cfg(any(target_os = "macos", feature = "conversion", test))]
    pub(crate) fn read_row_f32_from_file(
        gguf: &GgufFile,
        tensor_name: &str,
        row: usize,
        expected_rows: usize,
        expected_cols: usize,
        scale: f32,
    ) -> Result<Vec<f32>> {
        let info = gguf
            .tensor(tensor_name)
            .with_context(|| format!("missing GGUF tensor {tensor_name}"))?;
        let expected_dims = [expected_cols as u64, expected_rows as u64];
        if info.dims != expected_dims {
            bail!(
                "GGUF tensor {tensor_name} shape {:?} != {:?}",
                info.dims,
                expected_dims
            );
        }
        if row >= expected_rows {
            bail!("GGUF tensor {tensor_name} row {row} >= {expected_rows}");
        }
        let (block_elems, block_bytes) = info
            .dtype
            .block()
            .with_context(|| format!("unsupported GGUF tensor dtype {:?}", info.dtype))?;
        if !expected_cols.is_multiple_of(block_elems) {
            bail!(
                "GGUF tensor {tensor_name} width {expected_cols} is not aligned to dtype block size {block_elems}"
            );
        }
        let row_bytes = (expected_cols / block_elems)
            .checked_mul(block_bytes)
            .context("GGUF row byte size overflow")?;
        let start = row
            .checked_mul(row_bytes)
            .context("GGUF row offset overflow")?;
        let end = start
            .checked_add(row_bytes)
            .context("GGUF row range overflow")?;
        let slice = gguf
            .tensor_bytes(info)?
            .get(start..end)
            .with_context(|| format!("GGUF tensor {tensor_name} row {row} out of bounds"))?;
        let mut values = dequant_tensor(info.dtype, slice, expected_cols)
            .with_context(|| format!("dequantize GGUF row {row} of {tensor_name}"))?;
        if scale != 1.0 {
            for value in &mut values {
                *value *= scale;
            }
        }
        Ok(values)
    }

    #[cfg(any(target_os = "macos", test))]
    /// Reads and dequantises one row into `f32`, touching only that row's mapped pages.
    pub(crate) fn read_row_f32(&self, row: usize) -> Result<Vec<f32>> {
        Self::read_row_f32_from_file(
            &self.gguf,
            &self.tensor_name,
            row,
            self.rows,
            self.cols,
            self.scale,
        )
    }

    #[cfg(any(target_os = "macos", test))]
    /// Reads and dequantises one row directly into IEEE FP16 values.
    pub(crate) fn read_row_fp16(&self, row: usize, dst: &mut [f16]) -> Result<()> {
        if dst.len() != self.cols {
            bail!(
                "GGUF row destination length {} != width {}",
                dst.len(),
                self.cols
            );
        }
        let values = self.read_row_f32(row)?;
        for (slot, value) in dst.iter_mut().zip(values) {
            *slot = f16::from_f32(value);
        }
        Ok(())
    }

    fn tensor_bytes(&self) -> Result<&[u8]> {
        let info = self
            .gguf
            .tensor(&self.tensor_name)
            .with_context(|| format!("missing GGUF tensor {}", self.tensor_name))?;
        Ok(self.gguf.tensor_bytes(info)?)
    }
}

/// CPU streaming `OutputHeadProjector` reading target `output.weight` (or tied
/// `token_embd.weight`) directly from the memory-mapped GGUF in bounded chunks.
pub struct GgufOutputHeadProjector {
    matrix: GgufRowMatrix,
}

impl GgufOutputHeadProjector {
    /// Body-only packages use the resident target head, including on CPU fallback.
    pub fn from_target_path(target: &Path, vocabulary: usize, width: usize) -> Result<Self> {
        let gguf =
            GgufFile::open(target).with_context(|| format!("open GGUF {}", target.display()))?;
        let name = if gguf.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let matrix = GgufRowMatrix::from_gguf(gguf, name, vocabulary, width, 1.0)?;
        Ok(Self { matrix })
    }

    /// Opens `output.weight` on `draft`, falling back to `target` `output.weight`
    /// and then tied `token_embd.weight`.
    pub fn from_pair_paths(
        draft: &Path,
        target: &Path,
        vocabulary: usize,
        width: usize,
    ) -> Result<Self> {
        let matrix = GgufRowMatrix::open_from_pair(
            draft,
            target,
            &["output.weight", "token_embd.weight"],
            vocabulary,
            width,
            1.0,
        )?;
        Ok(Self { matrix })
    }
}

impl OutputHeadProjector for GgufOutputHeadProjector {
    fn project_argmax(&self, hidden: &[f32], rows: usize, width: usize) -> Result<Vec<i32>> {
        self.project_argmax_cancellable(hidden, rows, width, None)
    }

    fn project_argmax_cancellable(
        &self,
        hidden: &[f32],
        rows: usize,
        width: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<i32>> {
        self.project_chunks(hidden, rows, width, || check_projection_cancel(cancel))
    }
}

impl GgufOutputHeadProjector {
    fn project_chunks(
        &self,
        hidden: &[f32],
        rows: usize,
        width: usize,
        mut check_cancel: impl FnMut() -> Result<()>,
    ) -> Result<Vec<i32>> {
        const CHUNK_ROWS: usize = 64;
        check_cancel()?;
        if width != self.matrix.cols {
            bail!(
                "output head width {width} != mapped GGUF width {}",
                self.matrix.cols
            );
        }
        let expected_hidden = rows
            .checked_mul(width)
            .context("output head hidden buffer overflow")?;
        if hidden.len() != expected_hidden {
            bail!(
                "output head hidden buffer length {} != {}",
                hidden.len(),
                expected_hidden
            );
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let raw = self.matrix.tensor_bytes()?;
        let mut best_scores = vec![f32::NEG_INFINITY; rows];
        let mut best_tokens = vec![0i32; rows];
        let mut token_base = 0usize;
        while token_base < self.matrix.rows {
            let chunk_rows = (self.matrix.rows - token_base).min(CHUNK_ROWS);
            let byte_start = token_base * self.matrix.row_bytes;
            let byte_end = byte_start + chunk_rows * self.matrix.row_bytes;
            let decoded = dequant_tensor(
                self.matrix.dtype,
                &raw[byte_start..byte_end],
                chunk_rows * width,
            )
            .context("dequantize GGUF output head chunk")?;
            for (local_row, w_row) in decoded.chunks_exact(width).enumerate() {
                let token_id = i32::try_from(token_base + local_row)
                    .context("vocabulary index exceeds i32")?;
                for r in 0..rows {
                    let h_row = &hidden[r * width..(r + 1) * width];
                    let score: f32 = h_row.iter().zip(w_row).map(|(&h, &w)| h * w).sum();
                    if score.is_nan() {
                        bail!("non-finite logit produced by GGUF output head projection");
                    }
                    if score > best_scores[r] {
                        best_scores[r] = score;
                        best_tokens[r] = token_id;
                    }
                }
            }
            check_cancel()?;
            token_base += chunk_rows;
        }
        if best_scores.iter().any(|score| !score.is_finite()) {
            bail!("non-finite winning logit produced by GGUF output head projection");
        }
        Ok(best_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_gguf(
        path: &Path,
        tensor_name: &str,
        dtype_id: u32,
        shape: &[usize],
        payload: &[u8],
    ) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(tensor_name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(tensor_name.as_bytes());
        bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            bytes.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&dtype_id.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(payload);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn single_row_f32_and_q8_0_lookup_apply_scale_and_reject_invalid_tokens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let f32_path = dir.path().join("f32.gguf");
        let vocab = 3usize;
        let width = 4usize;
        let mut f32_payload = Vec::new();
        for row in 0..vocab {
            for col in 0..width {
                let value = (row * 10 + col) as f32 + 0.5;
                f32_payload.extend_from_slice(&value.to_le_bytes());
            }
        }
        write_test_gguf(
            &f32_path,
            "token_embd.weight",
            0,
            &[vocab, width],
            &f32_payload,
        );

        let gguf = GgufFile::open(&f32_path)?;
        let mat = GgufRowMatrix::from_gguf(gguf, "token_embd.weight", vocab, width, 2.0)?;
        let mut values = vec![f16::ZERO; width];
        mat.read_row_fp16(2, &mut values)?;
        let expected: Vec<f16> = [41.0f32, 43.0, 45.0, 47.0]
            .into_iter()
            .map(f16::from_f32)
            .collect();
        assert_eq!(values, expected);
        assert!(mat.read_row_f32(vocab).is_err());

        // Q8_0 (dtype = 8): 1 block of 32 elements = f16 scale (2 bytes) + 32 i8 values.
        let q8_path = dir.path().join("q8.gguf");
        let mut q8_payload = Vec::new();
        for row in 0..2 {
            q8_payload.extend_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
            for col in 0..32u8 {
                let q = ((row as i8) + 1) * ((col % 5) as i8 - 2);
                q8_payload.push(q as u8);
            }
        }
        write_test_gguf(&q8_path, "token_embd.weight", 8, &[2, 32], &q8_payload);
        let q8_gguf = GgufFile::open(&q8_path)?;
        let q8_mat = GgufRowMatrix::from_gguf(q8_gguf, "token_embd.weight", 2, 32, 1.0)?;
        let row1 = q8_mat.read_row_f32(1)?;
        assert_eq!(row1[0], -2.0);
        assert_eq!(row1[3], 1.0);
        Ok(())
    }

    #[test]
    fn projection_prefers_explicit_heads_and_body_only_uses_target() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let draft = dir.path().join("draft.gguf");
        let target = dir.path().join("target.gguf");
        let weights = |values: [f32; 4]| {
            values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let draft_weights = weights([1., 0., 0., 0.]);
        let target_weights = weights([0., 0., 1., 0.]);
        write_test_gguf(&target, "output.weight", 0, &[2, 2], &target_weights);
        for (name, expected) in [("token_embd.weight", 1), ("output.weight", 0)] {
            write_test_gguf(&draft, name, 0, &[2, 2], &draft_weights);
            let pair = GgufOutputHeadProjector::from_pair_paths(&draft, &target, 2, 2)?;
            let body = GgufOutputHeadProjector::from_target_path(&target, 2, 2)?;
            assert_eq!(pair.project_argmax(&[1., 0.], 1, 2)?, [expected]);
            assert_eq!(body.project_argmax(&[1., 0.], 1, 2)?, [1]);
        }
        Ok(())
    }

    #[test]
    fn gguf_projection_respects_cancellation_across_chunks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target = dir.path().join("target.gguf");
        let weights: Vec<_> = (0..65).flat_map(|i| (i as f32).to_le_bytes()).collect();
        write_test_gguf(&target, "output.weight", 0, &[65, 1], &weights);
        let projector = GgufOutputHeadProjector::from_target_path(&target, 65, 1)?;
        let flag = AtomicBool::new(false);
        let project = || projector.project_argmax_cancellable(&[1.0], 1, 1, Some(&flag));
        assert_eq!(project()?, [64]);
        for stop in [2, 3] {
            let mut checks = 0;
            let interrupted = projector.project_chunks(&[1.0], 1, 1, || {
                checks += 1;
                flag.store(checks == stop, Ordering::Relaxed);
                check_projection_cancel(Some(&flag))
            });
            assert!(interrupted.unwrap_err().to_string().contains("cancelled"));
            assert_eq!(checks, stop);
        }
        flag.store(true, Ordering::Relaxed);
        assert!(project().unwrap_err().to_string().contains("cancelled"));
        Ok(())
    }

    #[test]
    fn projection_accepts_only_losing_negative_infinity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target = dir.path().join("target.gguf");
        let weights: Vec<_> = [-1e25f32, 0., 0., 1e25]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        write_test_gguf(&target, "token_embd.weight", 0, &[2, 2], &weights);
        let projector = GgufOutputHeadProjector::from_target_path(&target, 2, 2)?;
        assert_eq!(projector.project_argmax(&[1e25, 0.], 1, 2)?, [1]);
        for row in [[1e25, -1e25], [-1e25, 0.], [f32::NAN, 0.]] {
            assert!(projector.project_argmax(&row, 1, 2).is_err());
        }
        Ok(())
    }

    #[test]
    fn gguf_head_projector_matches_dense_argmax_and_falls_back_to_tied_embeddings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let draft = dir.path().join("draft.gguf");
        let target = dir.path().join("target.gguf");
        let vocab = 5usize;
        let width = 4usize;

        // Draft has only dummy fc tensor so lookup falls back to target's tied embeddings.
        write_test_gguf(
            &draft,
            "fc.weight",
            0,
            &[width, width],
            &vec![0u8; width * width * 4],
        );

        let weights: [[f32; 4]; 5] = [
            [-1.0, 0.0, 0.0, 0.0],
            [0.2, 1.5, 0.0, 0.0],
            [2.0, -0.5, 0.5, 0.0],
            [0.0, 0.0, 3.0, -1.0],
            [0.1, 0.1, 0.1, 4.0],
        ];
        let mut target_payload = Vec::new();
        for row in weights {
            for val in row {
                target_payload.extend_from_slice(&val.to_le_bytes());
            }
        }
        write_test_gguf(
            &target,
            "token_embd.weight",
            0,
            &[vocab, width],
            &target_payload,
        );

        let projector = GgufOutputHeadProjector::from_pair_paths(&draft, &target, vocab, width)?;
        let hidden = vec![
            0.0, 0.0, 1.0, 0.1, // strongest on token 3
            1.0, 0.0, 0.0, 0.0, // strongest on token 2
            0.0, 0.0, 0.0, 1.0, // strongest on token 4
        ];
        let tokens = projector.project_argmax(&hidden, 3, width)?;
        assert_eq!(tokens, vec![3, 2, 4]);
        Ok(())
    }
}
