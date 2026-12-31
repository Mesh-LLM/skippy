//! Single-owner, token-only continuations for an embedded one-lane runtime.
//! Local handles belong to one owner. Only an explicitly exported image
//! can be attached on a compatible runtime.
use std::sync::{Arc, Weak};

use anyhow::{Context, Result, ensure};
use skippy_cache::{ExactStatePayload, L2Tier, L3CacheManager};
use skippy_protocol::StageConfig;
mod background;
pub use background::{BackgroundPrefill, Foreground, PrefillProgress};
mod capture;
mod execution;
mod export;
pub use execution::BranchBlock;
use execution::BranchRuntime;
mod storage;
pub use storage::{BranchImage, PreparedBranch};
use storage::{Origin, Staged};

use super::{KvStageIntegration, StagePrefixCachePayload, lock_resident_sequences};
use crate::runtime_state::{
    RuntimeLaunchOverrides, RuntimeState, load_runtime_with_overrides,
    runtime_config_from_stage_config,
};

const SESSION: &str = "resident-branch";
const PARKED: usize = 2;

/// A private immutable target boundary. Clones share the same backing at every tier.
/// Request state (including a sampled but unevaluated token) stays with the caller.
#[derive(Clone)]
pub struct FrozenBranch(Arc<Boundary>);

struct Boundary {
    parent: Origin,
    origin: Origin,
    tokens: Arc<[i32]>,
}

struct Slot {
    owner: Weak<Boundary>,
    state: Backing,
}

enum Backing {
    Resident { sequence: i32, bytes: u64 },
    Stored(BranchImage),
}

enum Restore {
    Resident(i32),
    Stored(Box<Staged>, super::exact_state::SnapshotReservation),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchTier {
    Resident,
    Host,
    Disk,
}

/// A dedicated execution lane for serialized, independent token continuations.
/// Dropping the lane releases the model and invalidates all outstanding handles.
pub struct ResidentLane {
    cache: Arc<KvStageIntegration>,
    runtime: BranchRuntime,
    vocabulary: usize,
    verify_limit: usize,
    verification: execution::Verification,
    pool_tokens: u64,
    context: usize,
    slots: Vec<Slot>,
    host: L2Tier,
    export_buffer: Option<Vec<u8>>,
    history: Vec<i32>,
    current: Weak<Boundary>,
    ancestor: Origin,
    failed: bool,
}

impl ResidentLane {
    /// Opens one private stage. Pinned branches never enter the public radix.
    pub fn open(config: &StageConfig) -> Result<Self> {
        Self::open_with_store(config, None, execution::Mode::Inline)
    }

    /// Enable write-through offload with the configured host mirror budget.
    pub fn open_tiered(config: &StageConfig, manager: L3CacheManager) -> Result<Self> {
        Self::open_with_store(config, Some(manager), execution::Mode::Inline)
    }

    /// Execute all native mutations on one iteration worker. A draft, when
    /// supplied, is attached before creating the first target session.
    pub fn open_scheduled(
        config: &StageConfig,
        manager: Option<L3CacheManager>,
        draft: Option<&std::path::Path>,
    ) -> Result<Self> {
        Self::open_with_store(config, manager, execution::Mode::Scheduled(draft))
    }

    fn open_with_store(
        config: &StageConfig,
        manager: Option<L3CacheManager>,
        mode: execution::Mode<'_>,
    ) -> Result<Self> {
        ensure!(
            config.lane_count == 1
                && config.stage_index == 0
                && config.downstream.is_none()
                && config.upstream.is_none()
                && config.layer_start == 0
                && config.kv_unified == Some(true)
                && config.swa_full == Some(true)
                && config.projector_path.is_none()
                && !config.native_mtp_enabled,
            "resident branches require one local text lane, unified KV, full SWA and no native MTP"
        );
        let overrides = mode.overrides();
        let runtime = load_runtime_with_overrides(config, &overrides, None)?
            .context("missing resident branch model")?;
        let tiered = manager.is_some();
        let cache =
            KvStageIntegration::from_runtime_with_l3_manager(config, &runtime, manager, None)?
                .context("resident caching is disabled")?;
        ensure!(
            cache.records_resident_prefixes(),
            "loaded graph lacks resident state coverage"
        );
        ensure!(
            !tiered
                || (cache.l3.is_some()
                    && cache.native_payload_is_complete(
                        skippy_cache::ExactStatePayloadKind::KvRecurrent
                    )),
            "branch offload requires a verified model identity and durable state coverage"
        );
        let host = L2Tier::new(config.kv_cache.as_ref().map_or(0, |c| c.l2_max_bytes));
        let mut runtime = Arc::try_unwrap(runtime)
            .map_err(|_| anyhow::anyhow!("shared branch runtime"))?
            .into_inner()
            .map_err(|_| anyhow::anyhow!("poisoned branch runtime"))?;
        ensure!(
            runtime.input_activation_boundary().is_none()
                && runtime.output_activation_boundary().is_none()
                && runtime.workload_info()?.kind == skippy_runtime::ModelWorkload::CausalGeneration
                && !runtime.serves_system_one(),
            "branching requires a complete causal generation model"
        );
        mode.attach(config, &overrides, &mut runtime)?;
        runtime.ensure_session_active(SESSION)?;
        let vocabulary = runtime.model.reader().vocabulary_size()? as usize;
        let pool_tokens = u64::from(runtime.kv_pool_tokens());
        let context = runtime.context_tokens_per_lane() as usize;
        Ok(Self {
            cache: Arc::new(cache),
            runtime: mode.owner(config, runtime)?,
            vocabulary,
            verification: execution::Verification::for_stage(config),
            verify_limit: config
                .n_batch
                .into_iter()
                .chain(config.n_ubatch)
                .min()
                .unwrap_or(u32::MAX) as usize,
            pool_tokens,
            context,
            slots: Vec::new(),
            host,
            export_buffer: (tiered && export::cuda_kv(config)).then(Vec::new),
            history: Vec::new(),
            current: Weak::new(),
            ancestor: Origin::default(),
            failed: false,
        })
    }

    #[must_use]
    pub fn tokens(&self) -> &[i32] {
        &self.history
    }

    fn validate_suffix(&self, suffix: &[i32]) -> Result<()> {
        ensure!(!suffix.is_empty(), "a continuation requires a new input");
        let vocabulary = self.vocabulary;
        ensure!(
            suffix
                .iter()
                .all(|&id| id >= 0 && (id as usize) < vocabulary),
            "token outside the model vocabulary"
        );
        Ok(())
    }

    /// Consume a known suffix and return the greedy next input without
    /// inserting it into the branch. No logits survive a switch.
    pub fn append(&mut self, suffix: &[i32]) -> Result<i32> {
        self.collect()?;
        self.validate_suffix(suffix)?;
        let used = self.runtime.used()?;
        let growth = u64::try_from(suffix.len())?;
        ensure!(
            used.saturating_add(growth) <= self.pool_tokens
                && self.history.len().saturating_add(suffix.len()) <= self.context,
            "insufficient resident branch capacity"
        );
        self.current = Weak::new();
        // A failed chunked forward can leave a partial native suffix.
        self.failed = true;
        let predicted = self.runtime.append(suffix)?;
        self.history.extend_from_slice(suffix);
        self.check_position()?;
        self.failed = false;
        Ok(predicted)
    }

    /// Retain the parent. The live lane continues as its child, without an import.
    pub fn fork(&mut self) -> Result<FrozenBranch> {
        self.freeze(PARKED)
    }

    /// Publish the current logical state without a separate local handle.
    /// Retain the returned image to share its windows with later checkpoints.
    /// The first capture of a path, or a path without a surviving ancestor,
    /// is a whole image. This call can block on the store.
    pub fn checkpoint(&mut self) -> Result<BranchImage> {
        ensure!(self.cache.l3.is_some(), "no branch store");
        self.collect()?;
        self.check_position()?;
        if let Some(image) = self.ancestor.image()
            && &*image.tokens() == self.tokens()
        {
            return Ok(image);
        }
        let branch = self.fork()?;
        let result = self.offload(&branch);
        self.release(branch)?;
        result
    }

    fn check_position(&mut self) -> Result<()> {
        ensure!(
            self.runtime.run("branch-position", |rt| rt
                .canonical_session_position(SESSION))?
                == self.history.len() as u64,
            "branch history and native cursor differ"
        );
        Ok(())
    }

    fn freeze(&mut self, limit: usize) -> Result<FrozenBranch> {
        self.collect()?;
        self.check_position()?;
        ensure!(!self.history.is_empty(), "empty branch");
        if let Some(current) = self.current.upgrade() {
            return Ok(FrozenBranch(current));
        }
        ensure!(
            self.resident_count() < limit.min(self.cache.resident_config.max_entries),
            "no free branch slot"
        );
        let count = self.history.len() as u64;
        let retained = self
            .slots
            .iter()
            .map(|s| match s.state {
                Backing::Resident { bytes, .. } => bytes,
                Backing::Stored(_) => 0,
            })
            .sum::<u64>();
        let cache = self.cache.clone();
        let available = cache.resident_checkpoint_max_bytes.saturating_sub(retained);
        let reservation = self.runtime.run("branch-reserve", move |rt| {
            let recurrent = if cache.resident_requires_checkpoint() {
                rt.recurrent_state_size(SESSION)?
            } else {
                0
            };
            ensure!(
                recurrent.saturating_add(count * 8) <= available,
                "branch checkpoint budget exhausted"
            );
            cache
                .reserve_snapshot_host_memory(
                    rt,
                    SESSION,
                    StagePrefixCachePayload::ResidentKv,
                    count,
                    None,
                )
                .context("insufficient host memory for branch")
        })?;
        let sequence = lock_resident_sequences(&self.cache.resident_sequences).allocate()?;
        let result = self.runtime.run("branch-pin", move |rt| {
            let _reservation = reservation;
            rt.save_resident_prefix(SESSION, sequence, count)?;
            let bytes = rt
                .resident_prefix_bytes(SESSION, sequence)?
                .saturating_add(count * 4);
            ensure!(
                bytes <= available,
                "native checkpoint exceeded branch budget"
            );
            rt.reanchor_branch_draft(SESSION, count)?;
            Ok(bytes)
        });
        let bytes = match result {
            Ok(bytes) => bytes,
            Err(error) => {
                self.release_sequence(sequence)?;
                return Err(error);
            }
        };
        let boundary = Arc::new(Boundary {
            parent: self.ancestor.clone(),
            origin: Origin::default(),
            tokens: Arc::from(self.history.as_slice()),
        });
        self.ancestor = boundary.origin.clone();
        self.current = Arc::downgrade(&boundary);
        self.slots.push(Slot {
            owner: self.current.clone(),
            state: Backing::Resident { sequence, bytes },
        });
        Ok(FrozenBranch(boundary))
    }

    fn resident_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s.state, Backing::Resident { .. }))
            .count()
    }

    fn index(&self, branch: &FrozenBranch) -> Result<usize> {
        let owner = Arc::downgrade(&branch.0);
        self.slots
            .iter()
            .position(|slot| slot.owner.ptr_eq(&owner))
            .context("foreign branch")
    }

    pub fn tier(&self, branch: &FrozenBranch) -> Result<BranchTier> {
        Ok(match &self.slots[self.index(branch)?].state {
            Backing::Resident { .. } => BranchTier::Resident,
            Backing::Stored(image) if self.host.peek(image.key()).is_some() => BranchTier::Host,
            Backing::Stored(_) => BranchTier::Disk,
        })
    }

    /// Commit one immutable image before releasing any native ownership.
    /// Repeated offloads return another reference without recapturing bytes.
    pub fn offload(&mut self, branch: &FrozenBranch) -> Result<BranchImage> {
        self.collect()?;
        let index = self.index(branch)?;
        let sequence = match &self.slots[index].state {
            Backing::Stored(image) => return Ok(image.clone()),
            Backing::Resident { sequence, .. } => *sequence,
        };
        let disk = self.cache.l3.clone().context("no branch store")?;
        let tokens = &branch.0.tokens;
        let count = tokens.len() as u64;
        let recurrent = self.cache.resident_requires_checkpoint();
        let (desc, size) = self.runtime.run("branch-export-size", move |rt| {
            let desc = rt.branch_page_desc(SESSION, sequence, count)?;
            let size = if recurrent {
                rt.resident_recurrent_state_bytes(SESSION, sequence)?
            } else {
                0
            };
            Ok((desc, size))
        })?;
        let (plan, parent) = capture::Capture::plan(branch, &desc);
        let bytes = plan.bytes(&desc)?;
        ensure!(
            self.cache
                .native_components_are_complete(desc.payload_bytes, size as u64, true),
            "incomplete branch export"
        );
        let capacity = export::capacity(bytes, self.export_buffer.as_mut());
        let reservation = self
            .cache
            .reserve_branch_bytes((capacity as u64).saturating_add(size as u64), count);
        if reservation.is_err() {
            self.discard_buffer();
        }
        let _reservation = reservation?;
        let destination = export::take(bytes, capacity, self.export_buffer.as_mut());
        let staged = self.runtime.run("branch-export", move |rt| {
            let (kv, from) = plan.read(rt, sequence, &desc, destination)?;
            ensure!(kv.len() == bytes, "incomplete branch page");
            let mut recurrent = vec![0; size];
            if size > 0 {
                rt.copy_resident_recurrent_range(SESSION, sequence, 0, &mut recurrent)?;
            }
            Ok(Staged {
                desc,
                payload: match from {
                    Some(start) => ExactStatePayload::kv_recurrent_range(start, kv, recurrent),
                    None => ExactStatePayload::kv_recurrent(kv, recurrent),
                },
            })
        })?;
        let image =
            BranchImage::publish(disk, tokens.clone(), &staged, &self.host, parent.as_ref())?;
        self.release_sequence(sequence)?;
        if let Some(spare) = &mut self.export_buffer {
            let stats = self.host.stats();
            export::recycle(
                spare,
                staged.payload,
                stats.budget_bytes.saturating_sub(stats.bytes),
            );
        }
        branch.0.origin.record(&image);
        self.slots[index].state = Backing::Stored(image.clone());
        Ok(image)
    }

    /// Evict disposable RAM copies without affecting logical handles.
    pub fn trim_host(&mut self, bytes: u64) {
        self.discard_buffer();
        self.host.shrink_to(bytes);
    }

    fn discard_buffer(&mut self) {
        if let Some(spare) = &mut self.export_buffer {
            *spare = Vec::new();
        }
    }

    /// Attach a pinned checkpoint without reading its data or allocating KV.
    pub fn attach(&mut self, image: &BranchImage) -> Result<FrozenBranch> {
        self.collect()?;
        ensure!(
            image.compatible(self.cache.l3.as_deref().context("no branch store")?),
            "incompatible branch store or model"
        );
        let tokens = image.tokens();
        ensure!(tokens.len() <= self.context, "branch exceeds context");
        let handle = Arc::new(Boundary {
            tokens,
            parent: Origin::default(),
            origin: Origin::from_image(image),
        });
        self.slots.push(Slot {
            owner: Arc::downgrade(&handle),
            state: Backing::Stored(image.clone()),
        });
        Ok(FrozenBranch(handle))
    }

    fn admit_import(&mut self, count: usize) -> Result<()> {
        // reset_for_branch releases the live cells. Count them unless rollback
        // already has durable backing and no resident sibling can pin them.
        let reusable = self.resident_count() == 0 && self.current.strong_count() != 0;
        let held = if reusable { 0 } else { self.runtime.used()? };
        ensure!(
            held.saturating_add(count as u64) <= self.pool_tokens,
            "insufficient space for branch import and rollback"
        );
        Ok(())
    }

    fn stage(&mut self, branch: &FrozenBranch) -> Result<Restore> {
        match &self.slots[self.index(branch)?].state {
            Backing::Resident { sequence, .. } => Ok(Restore::Resident(*sequence)),
            Backing::Stored(image) => {
                let image = image.clone();
                self.admit_import(branch.0.tokens.len())?;
                // A disk fill can consume the whole mirror budget.
                if let Some(spare) = &mut self.export_buffer {
                    *spare = Vec::new();
                }
                let reservation = self
                    .cache
                    .reserve_branch_bytes(image.size(), branch.0.tokens.len() as u64)?;
                Ok(Restore::Stored(
                    Box::new(image.stage(&self.host)?),
                    reservation,
                ))
            }
        }
    }

    /// Activate a checkpoint on a fresh lane without manufacturing an empty branch.
    pub fn start(&mut self, branch: &FrozenBranch) -> Result<()> {
        self.collect()?;
        ensure!(self.history.is_empty(), "lane already started");
        let staged = self.stage(branch)?;
        self.failed = true;
        self.restore(branch, staged)?;
        self.failed = false;
        Ok(())
    }

    /// Exchange the live branch with a parked one. Stage cold bytes before
    /// mutation and keep the outgoing checkpoint until the import commits.
    pub fn switch(&mut self, parked: &mut FrozenBranch) -> Result<()> {
        self.collect()?;
        let index = self.index(parked)?;
        if self.current.ptr_eq(&self.slots[index].owner) {
            return Ok(());
        }
        if self.resident_count() == PARKED
            && self.current.strong_count() == 0
            && (Arc::strong_count(&parked.0) > 1
                || matches!(self.slots[index].state, Backing::Stored(_)))
        {
            anyhow::bail!("switch would retain too many resident branches");
        }
        // Hold an existing boundary through admission even if its last
        // external handle is dropped concurrently.
        let _current = self.current.upgrade();
        let staged = self.stage(parked)?;
        let outgoing = self.freeze(PARKED + 1)?;
        // A still-current branch may itself have been offloaded. Validate
        // both images before mutation so rollback never depends on disk I/O.
        let rollback = self.stage(&outgoing)?;
        self.commit_switch(parked, staged, outgoing, rollback)
    }

    /// Swap two explicitly offloaded boundaries without reading the store on
    /// this thread. Keep the live boundary's handle until the exchange commits.
    pub fn switch_prepared(
        &mut self,
        parked: &mut FrozenBranch,
        incoming: PreparedBranch,
        rollback: PreparedBranch,
    ) -> Result<()> {
        self.collect()?;
        self.check_position()?;
        let outgoing = FrozenBranch(self.current.upgrade().context("live branch changed")?);
        let staged = self.check_prepared(parked, incoming)?;
        let rollback = self.check_prepared(&outgoing, rollback)?;
        self.commit_switch(parked, staged, outgoing, rollback)
    }

    fn check_prepared(&mut self, branch: &FrozenBranch, ready: PreparedBranch) -> Result<Restore> {
        self.admit_import(branch.0.tokens.len())?;
        let Backing::Stored(image) = &self.slots[self.index(branch)?].state else {
            anyhow::bail!("branch is still resident");
        };
        ready.checked(image)
    }

    fn commit_switch(
        &mut self,
        parked: &mut FrozenBranch,
        staged: Restore,
        outgoing: FrozenBranch,
        rollback: Restore,
    ) -> Result<()> {
        self.failed = true;
        if let Err(error) = self.restore(parked, staged) {
            self.restore(&outgoing, rollback)
                .context("branch rollback failed, discard lane")?;
            self.failed = false;
            return Err(error);
        }
        self.failed = false;
        *parked = outgoing;
        self.collect()
    }

    fn restore(&mut self, snapshot: &FrozenBranch, staged: Restore) -> Result<()> {
        let tokens = snapshot.0.tokens.clone();
        let cache = self.cache.clone();
        self.runtime.run("branch-load", move |rt| {
            match staged {
                Restore::Resident(sequence) => {
                    rt.restore_resident_prefix(SESSION, sequence, &tokens)?
                }
                Restore::Stored(image, _reservation) => {
                    cache.import_branch(rt, SESSION, &tokens, &image.payload, image.desc)?
                }
            }
            Ok(())
        })?;
        let tokens = &snapshot.0.tokens;
        self.history.clear();
        self.history.extend_from_slice(tokens);
        self.check_position()?;
        self.ancestor = snapshot.0.origin.clone();
        self.current = Arc::downgrade(&snapshot.0);
        Ok(())
    }

    /// Reclaim on the runtime owner, never on the thread dropping a handle.
    pub fn release(&mut self, snapshot: FrozenBranch) -> Result<()> {
        ensure!(
            self.slots
                .iter()
                .any(|slot| slot.owner.ptr_eq(&Arc::downgrade(&snapshot.0))),
            "foreign branch"
        );
        drop(snapshot);
        self.collect()
    }

    fn collect(&mut self) -> Result<()> {
        ensure!(!self.failed, "branch lane requires reload");
        while let Some(index) = self
            .slots
            .iter()
            .position(|slot| slot.owner.strong_count() == 0)
        {
            let slot = self.slots.swap_remove(index);
            match slot.state {
                Backing::Resident { sequence, .. } => self.release_sequence(sequence)?,
                Backing::Stored(image) => {
                    if !self.slots.iter().any(|s| matches!(&s.state, Backing::Stored(other) if other.key() == image.key())) {
                        self.host.remove(image.key());
                        if self.host.is_empty() {
                            self.discard_buffer();
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn release_sequence(&mut self, sequence: i32) -> Result<()> {
        let dropped = self.runtime.run("branch-release", move |rt| {
            rt.drop_resident_prefix_sequence(SESSION, sequence)
        });
        let mut pool = lock_resident_sequences(&self.cache.resident_sequences);
        if let Err(error) = dropped {
            self.failed = true;
            pool.quarantine(sequence)?;
            return Err(error);
        }
        pool.release(sequence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::{FlashAttentionType, LoadMode};

    #[test]
    fn rejects_split_execution_before_loading_weights() {
        let config = StageConfig {
            lane_count: 2,
            swa_full: Some(true),
            ..StageConfig::default()
        };
        assert!(
            ResidentLane::open(&config)
                .err()
                .unwrap()
                .to_string()
                .contains("one local text lane")
        );
    }

    #[test]
    #[ignore = "requires SKIPPY_BRANCH_MODEL pointing at Inkling 2 Mini"]
    fn one_lane_diverges_restores_and_reclaims() -> Result<()> {
        skippy_runtime::test_support::require_native_runtime();
        let config = model_config()?;
        let mut lane = ResidentLane::open(&config)?;
        assert!(lane.fork().is_err());
        assert!(lane.append(&[-1]).is_err());
        assert!(lane.append(&[i32::MAX]).is_err());
        let prefix = [1, 7, 3, 9, 4, 12, 5, 2];
        lane.append(&prefix)?;
        let mut parent = lane.fork()?;
        let duplicate = lane.fork()?;
        assert!(Arc::ptr_eq(&parent.0, &duplicate.0));
        lane.release(duplicate)?;
        lane.append(&[12, 13])?;
        lane.switch(&mut parent)?;
        assert_eq!(lane.tokens(), prefix);
        lane.append(&[14, 15])?;
        let mut other = lane.fork()?;
        lane.append(&[7])?;
        assert!(lane.fork().is_err());
        let duplicate = parent.clone();
        assert!(lane.switch(&mut parent).is_err());
        assert_eq!(lane.tokens().last(), Some(&7));
        lane.release(duplicate)?;
        lane.switch(&mut parent)?;
        assert_eq!(lane.tokens(), [1, 7, 3, 9, 4, 12, 5, 2, 12, 13]);
        lane.switch(&mut other)?;
        assert_eq!(lane.tokens(), [1, 7, 3, 9, 4, 12, 5, 2, 14, 15]);
        lane.release(parent)?;
        lane.release(other)?;
        assert_eq!(lane.runtime.used()?, 10);
        assert!(lane.slots.is_empty());
        assert!(lane.append(&vec![1; 65536]).is_err());
        lane.append(&[7])?;
        assert_eq!(lane.tokens().len(), 11);
        let mut base = lane.fork()?;
        let predict = |lane: &mut ResidentLane| -> Result<Vec<i32>> {
            (1..=32).map(|i| lane.append(&[i * 3])).collect()
        };
        let reference = predict(&mut lane)?;
        lane.switch(&mut base)?;
        lane.release(base)?;
        let resumed = predict(&mut lane)?;
        eprintln!("REFERENCE {reference:?}");
        eprintln!("RESUMED {resumed:?}");
        assert_eq!(reference, resumed);
        check_failed_switch(&mut lane)?;
        if std::env::var_os("SKIPPY_BRANCH_TIMING").is_some() {
            time_forks(&mut lane)?;
        }
        Ok(())
    }

    fn model_config() -> Result<StageConfig> {
        Ok(StageConfig {
            model_path: Some(std::env::var("SKIPPY_BRANCH_MODEL")?),
            model_id: "resident-test".into(),
            layer_end: 24,
            ctx_size: 65536,
            lane_count: 1,
            n_batch: Some(2048),
            n_ubatch: Some(2048),
            n_gpu_layers: 99,
            kv_offload: Some(true),
            kv_unified: Some(true),
            cache_type_k: "q8_0".into(),
            cache_type_v: "q8_0".into(),
            flash_attn_type: FlashAttentionType::Enabled,
            swa_full: Some(true),
            native_mtp_enabled: false,
            load_mode: LoadMode::RuntimeSlice,
            kv_cache: Some(serde_json::from_str(
                r#"{"mode":"lookup-record","max_entries":8}"#,
            )?),
            ..StageConfig::default()
        })
    }

    mod scheduled;
    mod tiered;
    mod warm;

    fn check_failed_switch(lane: &mut ResidentLane) -> Result<()> {
        let mut missing = lane.fork()?;
        let mut impostor = FrozenBranch(Arc::new(Boundary {
            parent: Origin::default(),
            origin: Origin::default(),
            tokens: missing.0.tokens.clone(),
        }));
        lane.append(&[42])?;
        let expected = lane.tokens().to_owned();
        assert!(lane.switch(&mut impostor).is_err());
        // Remove just the destination behind the handle to force native rejection.
        let Restore::Resident(sequence) = lane.stage(&missing)? else {
            unreachable!()
        };
        lane.runtime.run("test-drop", move |rt| {
            rt.drop_resident_prefix_sequence(SESSION, sequence)
        })?;
        assert!(lane.switch(&mut missing).is_err());
        assert_eq!(lane.tokens(), expected);
        lane.release(missing)?;
        assert!(lane.slots.is_empty());
        lane.append(&[43])?;
        Ok(())
    }

    fn time_forks(lane: &mut ResidentLane) -> Result<()> {
        for depth in [8192, 32768, 46779, 64512] {
            let suffix: Vec<_> = (lane.tokens().len()..depth)
                .map(|i| 1 + ((i * 17) % 131) as i32)
                .collect();
            lane.append(&suffix)?;
            for trial in -2..100 {
                let start = std::time::Instant::now();
                let frozen = lane.fork()?;
                let duration = start.elapsed();
                lane.release(frozen)?;
                if trial >= 0 {
                    eprintln!("FORK_NS {depth} {trial} {}", duration.as_nanos());
                }
            }
        }
        Ok(())
    }
}
