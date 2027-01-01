use super::{Builder, Storage, Transform, aligned, product};
use crate::artifact::schema::DType;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;

impl Builder<'_> {
    pub(super) fn fp8(&mut self, sources: &[String], name: &str, n: usize, k: usize) -> Result<()> {
        let spans = sources
            .iter()
            .map(|s| self.span(s))
            .collect::<Result<Vec<_>>>()?;
        let first = spans.first().context("empty FP8 sources")?;
        let parent = &first.object;
        ensure!(
            parent.format == "fp8_e4m3fn_row_bf16" && parent.layout == "row_scale_v1",
            "FP8 storage format mismatch"
        );
        ensure!(
            parent.shape.len() == 2 && parent.shape[1] == k,
            "FP8 parent geometry mismatch"
        );
        let mut rows = Vec::new();
        for span in &spans {
            ensure!(
                span.object.id == parent.id && span.first % k == 0 && span.end % k == 0,
                "FP8 views must cover complete rows of one parent"
            );
            let range = span.first / k..span.end / k;
            ensure!(
                range.len() <= n - rows.len(),
                "FP8 row count exceeds expected geometry"
            );
            rows.extend(range);
        }
        ensure!(rows.len() == n, "FP8 row count mismatch");
        let codes = product(&parent.shape)? as u64;
        let scales = aligned(codes)?;
        let expected_bytes = scales
            .checked_add(
                (parent.shape[0] as u64)
                    .checked_mul(2)
                    .context("FP8 scale size overflow")?,
            )
            .context("FP8 parent size overflow")?;
        ensure!(parent.bytes == expected_bytes, "FP8 parent size mismatch");
        self.row_view(
            &format!("{name}.weight"),
            DType::Fp8E4m3,
            vec![n as u64, k as u64],
            parent,
            (0, k),
            &rows,
        )?;
        self.row_view(
            &format!("{name}.weight_scale"),
            DType::Bf16,
            vec![n as u64, 1],
            parent,
            (scales, 2),
            &rows,
        )
    }

    fn row_view(
        &mut self,
        name: &str,
        dtype: DType,
        shape: Vec<u64>,
        parent: &Storage,
        plane: (u64, usize),
        rows: &[usize],
    ) -> Result<()> {
        let (base, row_bytes) = plane;
        ensure!(
            rows.iter().copied().collect::<BTreeSet<_>>().len() == rows.len(),
            "duplicate native row selection"
        );
        let lo = *rows.iter().min().context("no rows")?;
        let hi = rows.iter().max().context("no rows")? + 1;
        ensure!(hi <= parent.shape[0], "row selection outside parent");
        let contiguous = rows.iter().enumerate().all(|(i, &r)| r == lo + i);
        let transform = if contiguous {
            Transform::Copy
        } else {
            Transform::Rows {
                row_bytes,
                order: rows.iter().map(|r| r - lo).collect(),
            }
        };
        self.push(
            name,
            dtype,
            shape,
            parent,
            base + (lo * row_bytes) as u64..base + (hi * row_bytes) as u64,
            transform,
        )
    }

    pub(super) fn nvfp4(
        &mut self,
        source: &str,
        name: &str,
        n: usize,
        k: usize,
        input: &str,
    ) -> Result<()> {
        let span = self.span(source)?;
        let p = &span.object;
        ensure!(
            p.format == "nvfp4" && p.layout == "block_scale_k16_m128x4_v1",
            "NVFP4 representation mismatch"
        );
        ensure!(
            p.shape.len() == 2
                && p.shape[1] == k
                && p.shape[0].is_multiple_of(128)
                && k.is_multiple_of(64),
            "NVFP4 parent geometry mismatch"
        );
        ensure!(
            span.first % k == 0 && span.end % k == 0 && span.end - span.first == n * k,
            "NVFP4 child geometry mismatch"
        );
        let first = span.first / k;
        ensure!(
            first.is_multiple_of(128) && n.is_multiple_of(128),
            "NVFP4 child must cover complete scale tiles"
        );
        let codes = product(&p.shape)? as u64 / 2;
        let scales = aligned(codes)?;
        let divisor = scales + (product(&p.shape)? / 16) as u64;
        ensure!(p.bytes == divisor + 4, "NVFP4 parent size mismatch");
        self.push(
            &format!("{name}.weight_packed"),
            DType::U8,
            vec![n as u64, (k / 2) as u64],
            p,
            (span.first / 2) as u64..(span.end / 2) as u64,
            Transform::Copy,
        )?;
        self.push(
            &format!("{name}.weight_scale"),
            DType::Fp8E4m3,
            vec![n as u64, (k / 16) as u64],
            p,
            scales + (span.first / 16) as u64..scales + (span.end / 16) as u64,
            // NInfer's M128x4 swizzled scale tiles, uploaded unchanged; kernels index them.
            Transform::Copy,
        )?;
        self.push(
            &format!("{name}.weight_global_scale"),
            DType::F32,
            vec![1],
            p,
            divisor..divisor + 4,
            Transform::Copy,
        )?;
        let usage = self
            .uses
            .iter()
            .find(|usage| usage.parameter == source && usage.input == input)
            .context("missing NVFP4 use")?;
        ensure!(
            usage.activation_policy.as_deref() == Some("AllowA4"),
            "invalid NVFP4 activation policy"
        );
        let aux = self.binding_span(
            usage
                .auxiliaries
                .get("activation_input_divisor")
                .context("missing NVFP4 activation divisor")?,
        )?;
        ensure!(
            aux.object.format == "fp32"
                && aux.object.layout == "contiguous_le_v1"
                && aux.object.bytes == 4
                && aux.first == 0
                && aux.end == 1,
            "invalid activation divisor"
        );
        self.push(
            &format!("{name}.input_global_scale"),
            DType::F32,
            vec![1],
            &aux.object,
            0..4,
            Transform::Copy,
        )
    }
}
