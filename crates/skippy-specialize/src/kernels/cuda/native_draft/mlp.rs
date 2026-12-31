//! The draft's MLP matrices: the stored Q8 ones, and Q4 copies that forwards from the
//! draft's own row multiply by.
use super::{
    Buffer, Context, HeadRole, NativeDraft, Region, project::Projection as Q8Projection,
    weights::Parents,
};
use crate::{
    kernels::{
        cuda::resident::launch::Enqueue,
        entry::Entry,
        resident::draft::{
            Plane, Q8Launch,
            mlp::{PACKED_BYTES, Projection, pack::Staging},
        },
    },
    packages::qwen3_8_27b::native_mtp_views::Q8MatrixView,
};
use anyhow::{Result, ensure};

/// The Q4 copies of both matrices.
pub(super) struct Packed<'ctx>(Buffer<'ctx>);

impl<'ctx> Packed<'ctx> {
    /// Pack the uploaded gate/up and down matrices of `views`.
    pub(super) fn new(
        context: &'ctx Context,
        parents: &Parents<'ctx>,
        views: [&Q8MatrixView; 2],
    ) -> Result<Self> {
        let packed = Self(Buffer::new(context, PACKED_BYTES)?);
        let mut staging = Staging::new();
        for (matrix, view) in [Projection::GateUp, Projection::Down]
            .into_iter()
            .zip(views)
        {
            packed.pack(
                matrix,
                parents,
                parents.region(&view.object_id)?,
                &mut staging,
            )?;
        }
        Ok(packed)
    }

    pub(super) fn bytes(&self) -> usize {
        self.0.bytes()
    }

    /// Pack one matrix in batches and check each batch against what the device holds.
    fn pack(
        &self,
        matrix: Projection,
        parents: &Parents<'_>,
        parent: Region,
        staging: &mut Staging,
    ) -> Result<()> {
        let region = matrix.region()?;
        let groups = matrix.groups();
        ensure!(
            parent.bytes() == matrix.source_bytes() && groups.is_multiple_of(Staging::GROUPS),
            "the draft's MLP matrices have other extents"
        );
        let source = parents.arena();
        for first in (0..groups).step_by(Staging::GROUPS) {
            source.download_at(parent.offset() + first * 64, &mut staging.q8)?;
            source.download_at(
                parent.offset() + groups * 64 + first * 4,
                &mut staging.q8_scales,
            )?;
            staging.pack()?;
            let codes = region.offset() + first * 32;
            let scales = region.offset() + matrix.code_bytes() + first * 2;
            self.0.upload_at(codes, &staging.q4)?;
            self.0.upload_at(scales, &staging.q4_scales)?;
            // The Q8 buffers are free until the next batch.
            let held = &mut staging.q8[..staging.q4.len()];
            let held_scales = &mut staging.q8_scales[..staging.q4_scales.len()];
            self.0.download_at(codes, held)?;
            self.0.download_at(scales, held_scales)?;
            ensure!(
                held == staging.q4 && held_scales == staging.q4_scales,
                "the device holds other packed draft MLP bytes"
            );
        }
        Ok(())
    }
}

impl NativeDraft<'_> {
    pub(super) fn project_mlp(
        &self,
        e: &Enqueue<'_, '_, '_>,
        launch: Q8Launch,
        role: HeadRole,
        matrix: Projection,
    ) -> Result<()> {
        if role == HeadRole::Recursive {
            return self.project_packed(e, matrix);
        }
        let (row, windows, weights) = match matrix {
            Projection::GateUp => (Entry::Q8MlpC4, Entry::Q8MlpC8, self.gate_up),
            Projection::Down => (Entry::Q8DownC4, Entry::Q8DownC8, self.down),
        };
        let [n, k] = matrix.shape();
        let [input, output] = matrix.planes();
        Q8Projection {
            row,
            windows,
            weights,
            widths: [k, n],
        }
        .enqueue(e, launch, [self.narrow.p(input)?, self.narrow.p(output)?])
    }

    /// Project the draft's own row on the entry of its head. The proposal before this
    /// forward was already read, so `HeadRaw` is free until this forward's head.
    fn project_packed(&self, e: &Enqueue<'_, '_, '_>, matrix: Projection) -> Result<()> {
        ensure!(e.rows == 1, "packed draft projections take one row");
        let planes = &self.narrow;
        let [n, k] = matrix.shape();
        let [input, output] = matrix.planes();
        e.run(
            Entry::Q4Head,
            n / 4,
            &[
                planes.p(input)?,
                self.recursive_mlp.0.address(matrix.region()?)?,
                planes.p(Plane::Identity)?,
                planes.p(Plane::HeadRaw)?,
                planes.p(output)?,
            ],
            &[
                u32::try_from(n)?,
                u32::try_from(k)?,
                u32::try_from(k)?,
                u32::try_from(matrix.code_bytes())?,
            ],
        )
    }
}
