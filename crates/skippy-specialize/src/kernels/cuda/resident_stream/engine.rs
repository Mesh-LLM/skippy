//! The thread that owns a resident engine: its admission, its start and its requests.
use super::{Forward, mtp::Mtp, request::Observer};
use crate::{
    drafting::Drafting,
    kernels::{
        cuda::{
            driver::{Context, DeviceInfo, Module},
            resident::{launch::complete, weights::Weights},
            resident_attention::state::Rope,
            resident_gdn::GdnRecord,
        },
        resident::{
            arena::{ArenaPlan, MAX_ROWS},
            draft::DRAFT_ROWS,
            layout::WeightsLayout,
            memory,
            request::{Outcome, Request, Termination},
            state::MAX_CAPACITY,
        },
    },
    packages::qwen3_8_27b::native_source::NativeModelSource,
    trace::GenerationTrace,
};
use anyhow::{Context as _, Result, ensure};
use std::num::NonZeroUsize;

pub struct ResidentLaunch<'a> {
    pub ordinal: i32,
    /// Rows of every request's state.
    pub capacity: NonZeroUsize,
    pub ptx: &'a str,
    /// `None` to decode one token at a time.
    pub drafting: Option<Drafting>,
}

/// The device memory that an engine needs, and what the device has.
pub struct ResidentMemory {
    pub floor_bytes: u64,
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// Start an engine on this thread and lend it to `serve`. `admit` sees the opened device
/// before anything is compiled or uploaded; its result goes to `serve`.
pub fn with_qwen_resident<T>(
    mut source: NativeModelSource,
    launch: ResidentLaunch<'_>,
    admit: impl FnOnce(&DeviceInfo, ResidentMemory) -> Result<T>,
    serve: impl FnOnce(&QwenResident<'_, '_>, T) -> Result<()>,
) -> Result<()> {
    let capacity = launch.capacity;
    ensure!(
        capacity.get() <= MAX_CAPACITY,
        "NInfer capacity exceeds {MAX_CAPACITY}"
    );
    let context = Context::new(launch.ordinal)
        .with_context(|| format!("open CUDA ordinal {}", launch.ordinal))?;
    let mut max_rows = capacity.get().min(MAX_ROWS);
    let (plan, mtp_bytes) = if launch.drafting.is_some() {
        max_rows = max_rows.max(DRAFT_ROWS);
        let bytes = memory::mtp_bytes(
            source.native_mtp_parents().map(|(_, bytes)| bytes),
            GdnRecord::allocation_bytes()?,
            capacity,
        )?;
        (ArenaPlan::recorded(max_rows, capacity)?, Some(bytes))
    } else {
        (ArenaPlan::ordinary(max_rows, capacity)?, None)
    };
    let (free, total) = context.memory()?;
    let admitted = admit(
        context.info(),
        ResidentMemory {
            floor_bytes: memory::floor(
                WeightsLayout::model(&source.directory().objects)?.bytes,
                capacity,
                &plan,
                Rope::allocation_bytes(capacity)?,
                mtp_bytes,
            )?,
            free_bytes: u64::try_from(free)?,
            total_bytes: u64::try_from(total)?,
        },
    )?;
    let module = Module::load(&context, launch.ptx).context("JIT NInfer PTX")?;
    let weights = Weights::model(&context, &mut source).context("bind NInfer weights")?;
    let mut forward = Forward::new(&context, &module, weights, capacity, (max_rows, plan))?;
    if let Some(drafting) = launch.drafting {
        forward.mtp = Some(Mtp::new(&context, &mut source, capacity, drafting)?);
    }
    drop(source);
    ensure!(
        forward.mtp.as_ref().map(Mtp::bytes) == mtp_bytes,
        "NInfer draft allocations differ from the admitted plan"
    );
    let result = serve(&QwenResident { forward, capacity }, admitted);
    complete(result, context.retire())
}

/// A started engine. It serves one request at a time.
pub struct QwenResident<'m, 'ctx> {
    forward: Forward<'m, 'ctx>,
    capacity: NonZeroUsize,
}

impl QwenResident<'_, '_> {
    pub fn request<'a>(
        &self,
        prompt: &'a [u32],
        output_limit: NonZeroUsize,
        termination: Termination<'a>,
    ) -> Result<Request<'a>> {
        Request::new(prompt, output_limit.get(), Some(self.capacity), termination)
    }

    /// Serve `request` greedily. `selected` gets every output token in order, including the
    /// last, and returns whether to stop there. However the request ends, the device is
    /// done with it on return.
    pub fn generate(
        &self,
        request: Request<'_>,
        cancelled: &dyn Fn() -> bool,
        selected: &mut dyn FnMut(u32) -> Result<bool>,
        trace: &mut GenerationTrace,
    ) -> Result<Outcome> {
        *trace = GenerationTrace::default();
        ensure!(
            request.capacity() == self.capacity,
            "NInfer request capacity mismatch"
        );
        self.forward.execute(
            request,
            Observer {
                cancelled,
                selected,
                trace,
            },
        )
    }

    /// Whether the engine can take another request. A failed drain or an uncertain CUDA
    /// context closes it for good.
    pub fn available(&self) -> bool {
        self.forward.lane.available() && self.forward.context.can_release_children()
    }
}
