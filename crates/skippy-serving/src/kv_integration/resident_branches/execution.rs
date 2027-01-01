//! A branch owns the whole target lane. Its scheduler never admits unrelated
//! sessions or inserts private sequence IDs into the public prefix radix.
use super::*;
use crate::frontend::iteration_scheduler::IterationScheduler;
use crate::telemetry::{Telemetry, TelemetryLevel};
use skippy_runtime::{DFlashDraftOptions, DFlashVariant};
use std::{path::Path, sync::Mutex};

const DRAFT_TOKENS: usize = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Verification {
    Batched,
    Sequential,
}

impl Verification {
    pub(super) fn for_stage(config: &StageConfig) -> Self {
        // Multi-row verification diverged after a relocated ROCm restore.
        // Unknown placement also takes the conservative single-row path.
        if cfg!(target_os = "macos") || export::cuda_kv(config) {
            Self::Batched
        } else {
            Self::Sequential
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Mode<'a> {
    Inline,
    Scheduled(Option<&'a Path>),
}

impl Mode<'_> {
    pub(super) fn overrides(self) -> RuntimeLaunchOverrides {
        let mut overrides = RuntimeLaunchOverrides::default();
        if let Self::Scheduled(Some(_)) = self {
            overrides.recurrent_rollback_tokens = (DRAFT_TOKENS + 1) as u32;
        }
        overrides
    }

    pub(super) fn attach(
        self,
        config: &StageConfig,
        overrides: &RuntimeLaunchOverrides,
        rt: &mut RuntimeState,
    ) -> Result<()> {
        if let Self::Scheduled(Some(path)) = self {
            let target = runtime_config_from_stage_config(config, overrides)?;
            let info = rt.model.attach_dflash_draft(
                path,
                &DFlashDraftOptions {
                    max_draft_tokens: Some(DRAFT_TOKENS),
                    n_gpu_layers: Some(config.n_gpu_layers),
                    device: None,
                },
                &target,
            )?;
            ensure!(
                info.variant == DFlashVariant::DFlash2,
                "expected a DFlash2 draft"
            );
        }
        Ok(())
    }

    pub(super) fn owner(
        self,
        config: &StageConfig,
        runtime: RuntimeState,
    ) -> Result<BranchRuntime> {
        match self {
            Self::Inline => Ok(BranchRuntime::Inline(Box::new(runtime))),
            Self::Scheduled(_) => {
                let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
                let scheduler = IterationScheduler::new(
                    Arc::new(Mutex::new(runtime)),
                    config,
                    8,
                    true,
                    None,
                    telemetry,
                )?;
                Ok(BranchRuntime::Scheduled(scheduler))
            }
        }
    }
}

pub(super) enum BranchRuntime {
    Inline(Box<RuntimeState>),
    Scheduled(IterationScheduler),
}

impl BranchRuntime {
    pub(super) fn run<T: Send + 'static>(
        &mut self,
        label: &'static str,
        action: impl FnOnce(&mut RuntimeState) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        match self {
            Self::Inline(rt) => action(rt),
            Self::Scheduled(scheduler) => scheduler
                .execute_global_mutation(label, move |worker| Ok(action(worker.runtime_mut())))?,
        }
    }

    pub(super) fn append(&mut self, suffix: &[i32]) -> Result<i32> {
        if let Self::Inline(rt) = self {
            return rt.prefill_chunked_sampled(SESSION, suffix, None);
        }
        let input = suffix.to_vec();
        self.run("branch-append", move |rt| {
            rt.prefill_chunked_sampled(SESSION, &input, None)
        })
    }

    pub(super) fn used(&mut self) -> Result<u64> {
        self.run("branch-occupancy", |rt| rt.memory_used_cells(SESSION))
    }

    #[cfg(test)]
    pub(super) fn inline(&mut self) -> &mut RuntimeState {
        let Self::Inline(rt) = self else {
            panic!("expected the inline control")
        };
        rt
    }
}

/// Committed inputs and the next prediction. Only the inputs have entered KV.
#[derive(Debug)]
pub struct BranchBlock {
    pub inputs: Vec<i32>,
    pub next: i32,
    pub proposed: usize,
}

impl ResidentLane {
    /// Consume one pending token and at most seven additional greedy tokens.
    /// The caller retains the pending prediction alongside its branch handle.
    pub fn decode_block(
        &mut self,
        anchor: i32,
        limit: std::num::NonZeroUsize,
    ) -> Result<BranchBlock> {
        self.collect()?;
        ensure!(
            anchor >= 0 && (anchor as usize) < self.vocabulary,
            "token outside the model vocabulary"
        );
        let free = self.pool_tokens.saturating_sub(self.runtime.used()?);
        let width = limit
            .get()
            .min(self.context.saturating_sub(self.history.len()))
            .min(usize::try_from(free)?)
            .min(self.verify_limit)
            .min(DRAFT_TOKENS + 1);
        ensure!(width > 0, "insufficient resident branch capacity");
        let base = self.history.len() as u64;
        // A rejected verify may have to restore shared sliding-window rows
        // into fresh cells. Leave space before touching either target or draft.
        let verification = self.verification;
        let width = if verification == Verification::Batched
            && width > 1
            && base > 0
            && free < base + width as u64
        {
            self.runtime.run("branch-admission", move |rt| {
                if !rt.dflash_drafts() {
                    return Ok(1);
                }
                let layout = rt.kv_page_layout(SESSION, 0, base)?;
                let rollback = layout
                    .component_page(skippy_runtime::KvPageComponentRole::Swa)
                    .map_or(base, |window| window.token_count);
                Ok(admitted_width(free, rollback, width))
            })?
        } else {
            width
        };
        self.current = Weak::new();
        self.failed = true;
        let block = self.runtime.run("branch-decode", move |rt| {
            decode(rt, base, anchor, width, verification)
        })?;
        self.history.extend_from_slice(&block.inputs);
        self.check_position()?;
        self.failed = false;
        Ok(block)
    }
}

fn admitted_width(free: u64, rollback: u64, width: usize) -> usize {
    width.min(free.saturating_sub(rollback).max(1) as usize)
}

fn decode(
    rt: &mut RuntimeState,
    base: u64,
    anchor: i32,
    width: usize,
    verification: Verification,
) -> Result<BranchBlock> {
    ensure!(
        rt.canonical_session_position(SESSION)? == base,
        "stale branch cursor"
    );
    let mut inputs = vec![anchor];
    if width > 1
        && rt.dflash_drafts()
        && let Some(draft) = rt.dflash_propose(SESSION, anchor, width - 1)?
    {
        inputs.extend(draft.tokens.into_iter().take(width - 1));
    }
    let proposed = inputs.len() - 1;
    if proposed == 0 || verification == Verification::Sequential {
        // No rejected token enters KV, so no repair or verification checkpoint
        // is needed even when the first proposal misses.
        let mut next = rt.prefill_chunked_sampled(SESSION, &inputs[..1], None)?;
        let mut committed = 1;
        for token in &inputs[1..] {
            if *token != next {
                break;
            }
            next = rt.prefill_chunked_sampled(SESSION, std::slice::from_ref(token), None)?;
            committed += 1;
        }
        inputs.truncate(committed);
        return Ok(BranchBlock {
            inputs,
            next,
            proposed,
        });
    }
    // No yield between verification and repair. A branch must never capture
    // rejected target rows or a draft anchored beyond the committed cursor.
    let predictions = rt.verify_tokens_sampled(SESSION, &inputs, None)?;
    // The sampler may stop returning rows at the first mismatch. That row
    // still supplies the next anchor, even though the target ran the full block.
    let (accepted, next) = verified_boundary(&inputs[1..], &predictions)?;
    if accepted == proposed {
        rt.retire_verify_checkpoint(SESSION, base, inputs.len() as u64)?;
    } else {
        inputs.truncate(accepted + 1);
        rt.trim_session(SESSION, base + inputs.len() as u64)?;
    }
    Ok(BranchBlock {
        inputs,
        next,
        proposed,
    })
}

fn verified_boundary(drafts: &[i32], predictions: &[i32]) -> Result<(usize, i32)> {
    let accepted = drafts
        .iter()
        .zip(predictions)
        .take_while(|(a, b)| a == b)
        .count();
    let next = *predictions
        .get(accepted)
        .context("missing verification boundary")?;
    Ok((accepted, next))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_requires_the_first_unconsumed_prediction() {
        assert_eq!(verified_boundary(&[2, 3, 4], &[2, 9]).unwrap(), (1, 9));
        assert_eq!(verified_boundary(&[2, 3], &[2, 3, 9]).unwrap(), (2, 9));
        assert!(verified_boundary(&[2, 3], &[2, 3]).is_err());
        assert!(verified_boundary(&[2], &[]).is_err());
    }

    #[test]
    fn crowded_pool_uses_target_only_before_risking_rollback() {
        assert_eq!(admitted_width(1, 128, 1), 1);
        assert_eq!(admitted_width(128, 128, 8), 1);
        assert_eq!(admitted_width(131, 128, 8), 3);
        assert_eq!(admitted_width(136, 128, 8), 8);
    }
}
