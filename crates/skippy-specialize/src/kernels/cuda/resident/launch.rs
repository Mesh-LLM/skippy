//! Kernel launches on one stream, over one layer's weights and scratch planes.
use super::{
    super::{
        driver::{Buffer, Context, Function, FunctionHandle, Module, Stream, TensorMaps},
        resident_gdn::GdnRecord,
    },
    scratch::{Scratch, Slot},
    weights::Weights,
};
use crate::kernels::{
    entry::Entry,
    launch::Launch,
    resident::layout::*,
    silu_table::{TABLE_BYTES, TABLE_GRID},
};
use anyhow::{Context as _, Result, ensure};
use std::ffi::c_void;

/// A module's entries and the device tables that their launches share.
pub(in crate::kernels::cuda) struct Program<'m, 'ctx> {
    /// One function for each of [`Entry::ALL`], in that order.
    functions: Vec<Function<'m, 'ctx>>,
    silu_table: Buffer<'ctx>,
    /// Tensor maps of the TMA entries, kept until this program drops, after its drains.
    pub(in crate::kernels::cuda) maps: TensorMaps<'ctx>,
}

impl<'m, 'ctx> Program<'m, 'ctx> {
    pub(in crate::kernels::cuda) fn bind(module: &'m Module<'ctx>) -> Result<Self> {
        let functions = Entry::ALL
            .iter()
            .map(|&entry| {
                module
                    .function(entry)
                    .with_context(|| format!("bind {}", entry.name()))
            })
            .collect::<Result<Vec<_>>>()?;
        let silu_table = silu_table(&functions[Entry::SiluTableFill as usize], module.context())?;
        Ok(Self {
            functions,
            silu_table,
            maps: TensorMaps::new(module.context()),
        })
    }

    pub(in crate::kernels::cuda) fn handle_of(&self, entry: Entry) -> FunctionHandle {
        self.function(entry).handle()
    }

    pub(in crate::kernels::cuda) fn silu_table(&self) -> u64 {
        self.silu_table.pointer()
    }

    fn function(&self, entry: Entry) -> &Function<'m, 'ctx> {
        &self.functions[entry as usize]
    }
}

/// The SiLU of every BF16 word, computed once on the device by `fill`.
fn silu_table<'ctx>(fill: &Function<'_, 'ctx>, context: &'ctx Context) -> Result<Buffer<'ctx>> {
    let table = Buffer::new(context, TABLE_BYTES)?;
    let mut pointer = table.pointer();
    let mut args = [std::ptr::from_mut(&mut pointer).cast()];
    // SAFETY: the grid covers every BF16 word once. The argument points to an aligned,
    // exclusive allocation that is held through the synchronization.
    let work = unsafe { fill.launch(TABLE_GRID, &mut args) };
    complete(work, context.synchronize())?;
    Ok(table)
}

/// The result of launches and of the drain that followed them.
pub(in crate::kernels::cuda) fn complete(work: Result<()>, drain: Result<()>) -> Result<()> {
    match (work, drain) {
        (Ok(()), completion) => completion,
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(drain)) => {
            Err(error.context(format!("stream also failed to drain: {drain:#}")))
        }
    }
}

/// The rows that one enqueue covers.
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) enum Chunk<'a, 'ctx> {
    /// Up to 2,048 prompt rows.
    Prompt,
    /// One decoded row, or launches that name their own rows.
    Step,
    /// A pending token and its proposals. The record restores the state after any
    /// prefix of them.
    Verify(&'a GdnRecord<'ctx>),
}

#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct Enqueue<'a, 'm, 'ctx> {
    pub(in crate::kernels::cuda) program: &'a Program<'m, 'ctx>,
    pub(in crate::kernels::cuda) stream: &'a Stream<'ctx>,
    pub(in crate::kernels::cuda) weights: &'a Weights<'ctx>,
    pub(in crate::kernels::cuda) scratch: &'a Scratch<'ctx>,
    pub(in crate::kernels::cuda) rows: usize,
    pub(in crate::kernels::cuda) layer: usize,
    pub(in crate::kernels::cuda) chunk: Chunk<'a, 'ctx>,
}

impl Enqueue<'_, '_, '_> {
    pub(in crate::kernels::cuda) fn p(&self, slot: Slot) -> Result<u64> {
        self.scratch.ptr(slot)
    }

    /// The scratch allocation and `slot`'s offset in it, for copies.
    pub(in crate::kernels::cuda) fn scratch_at(&self, slot: Slot) -> Result<(&Buffer<'_>, usize)> {
        Ok((&self.scratch.buffer, self.scratch.region(slot)?.offset()))
    }

    pub(in crate::kernels::cuda) fn w(&self, tensor: Tensor) -> Result<u64> {
        self.weights.ptr_at(self.layer, tensor)
    }

    pub(in crate::kernels::cuda) fn run(
        &self,
        entry: Entry,
        blocks: usize,
        ptrs: &[u64],
        scalars: &[u32],
    ) -> Result<()> {
        self.run_grid(entry, [blocks, 1], ptrs, scalars)
    }

    pub(in crate::kernels::cuda) fn run_grid(
        &self,
        entry: Entry,
        grid: [usize; 2],
        ptrs: &[u64],
        scalars: &[u32],
    ) -> Result<()> {
        self.run_with_maps(entry, grid, ptrs, scalars, &[])
    }

    pub(in crate::kernels::cuda) fn submit(&self, launch: &Launch) -> Result<()> {
        self.launch(
            launch.entry,
            launch.grid,
            &launch.ptrs,
            &launch.scalars,
            &[],
        )
    }

    /// `maps` are the tensor maps and table that follow the scalars.
    pub(super) fn run_with_maps(
        &self,
        entry: Entry,
        [x, y]: [usize; 2],
        ptrs: &[u64],
        scalars: &[u32],
        maps: &[u64],
    ) -> Result<()> {
        self.launch(entry, [x, y, 1], ptrs, scalars, maps)
    }

    /// `trailing` holds the 64-bit parameters that follow the scalars.
    pub(in crate::kernels::cuda) fn launch(
        &self,
        entry: Entry,
        [x, y, z]: [usize; 3],
        ptrs: &[u64],
        scalars: &[u32],
        trailing: &[u64],
    ) -> Result<()> {
        let function = self.program.function(entry);
        ensure!(
            entry.parameters() == [ptrs.len(), scalars.len(), trailing.len()],
            "launch arguments do not match {}",
            entry.name()
        );
        let mut args: Vec<*mut c_void> = ptrs
            .iter()
            .map(|v| std::ptr::from_ref(v).cast_mut().cast())
            .chain(
                scalars
                    .iter()
                    .map(|v| std::ptr::from_ref(v).cast_mut().cast()),
            )
            .chain(
                trailing
                    .iter()
                    .map(|v| std::ptr::from_ref(v).cast_mut().cast()),
            )
            .collect();
        // SAFETY: the private call sites pack the checked PTX ABI in order and use only
        // pinned tensor ranges and disjoint scratch/state planes at checked row geometry.
        // The caller drains before any borrowed allocation or module can drop.
        unsafe {
            function.launch_eager(
                self.stream,
                [u32::try_from(x)?, u32::try_from(y)?, u32::try_from(z)?],
                &mut args,
            )
        }
        .with_context(|| format!("launch {}", entry.name()))
    }

    /// Embed the uploaded tokens into the hidden rows.
    pub(in crate::kernels::cuda) fn gather(&self) -> Result<()> {
        self.run(
            Entry::Embed,
            self.rows,
            &[
                self.w(Tensor::Embed)?,
                self.w(Tensor::EmbedScale)?,
                self.p(Slot::Token)?,
                self.p(Slot::Embed)?,
            ],
            &[HIDDEN as u32],
        )
    }
}
