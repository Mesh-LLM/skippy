//! Single-owner, token-only continuations for an embedded one-lane runtime.
//! The owner is the only route to the model. A snapshot cannot be resolved in
//! another owner, even after native sequence numbers have been recycled.
use std::sync::{Arc, Weak};

use anyhow::{Context, Result, ensure};
use skippy_protocol::StageConfig;

use super::{KvStageIntegration, StagePrefixCachePayload, lock_resident_sequences};
use crate::runtime_state::{RuntimeState, load_runtime};

const SESSION: &str = "resident-branch";
const PARKED: usize = 2;

/// A private immutable target boundary. Clones share one native sequence.
/// Request state (including a sampled but unevaluated token) stays with the caller.
#[derive(Clone)]
pub struct FrozenBranch(Arc<Boundary>);

struct Boundary {
    sequence: i32,
    tokens: Arc<[i32]>,
}

struct Slot {
    sequence: i32,
    owner: Weak<Boundary>,
    bytes: u64,
}

/// A dedicated execution lane for serialized, independent token continuations.
/// Dropping the lane releases the model and invalidates all outstanding handles.
pub struct ResidentLane {
    cache: KvStageIntegration,
    runtime: RuntimeState,
    slots: Vec<Slot>,
    history: Vec<i32>,
    current: Weak<Boundary>,
    failed: bool,
}

impl ResidentLane {
    /// Opens one private stage. Pinned branches never enter the public radix.
    pub fn open(config: &StageConfig) -> Result<Self> {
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
        let runtime = load_runtime(config)?.context("missing resident branch model")?;
        let cache = KvStageIntegration::from_runtime_with_l3_manager(config, &runtime, None, None)?
            .context("resident caching is disabled")?;
        ensure!(
            cache.records_resident_prefixes(),
            "loaded graph lacks resident state coverage"
        );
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
        runtime.ensure_session_active(SESSION)?;
        Ok(Self {
            cache,
            runtime,
            slots: Vec::new(),
            history: Vec::new(),
            current: Weak::new(),
            failed: false,
        })
    }

    #[must_use]
    pub fn tokens(&self) -> &[i32] {
        &self.history
    }

    /// Consume a known suffix and return the greedy next input without
    /// inserting it into the branch. No logits survive a switch.
    pub fn append(&mut self, suffix: &[i32]) -> Result<i32> {
        self.collect()?;
        ensure!(!suffix.is_empty(), "a continuation requires a new input");
        let vocabulary = self.runtime.model.reader().vocabulary_size()?;
        ensure!(
            suffix
                .iter()
                .all(|&id| id >= 0 && (id as usize) < vocabulary),
            "token outside the model vocabulary"
        );
        let used = self.runtime.memory_used_cells(SESSION)?;
        let growth = u64::try_from(suffix.len())?;
        ensure!(
            used.saturating_add(growth) <= u64::from(self.runtime.kv_pool_tokens())
                && self.history.len().saturating_add(suffix.len())
                    <= self.runtime.context_tokens_per_lane() as usize,
            "insufficient resident branch capacity"
        );
        self.current = Weak::new();
        // A failed chunked forward can leave a partial native suffix.
        self.failed = true;
        let predicted = self
            .runtime
            .prefill_chunked_sampled(SESSION, suffix, None)?;
        self.history.extend_from_slice(suffix);
        self.check_position()?;
        self.failed = false;
        Ok(predicted)
    }

    /// Retain the parent. The live lane continues as its child, without an import.
    pub fn fork(&mut self) -> Result<FrozenBranch> {
        self.freeze(PARKED)
    }

    fn check_position(&self) -> Result<()> {
        ensure!(
            self.runtime.canonical_session_position(SESSION)? == self.history.len() as u64,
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
            self.slots.len() < limit.min(self.cache.resident_config.max_entries),
            "no free branch slot"
        );
        let count = self.history.len() as u64;
        let retained = self.slots.iter().map(|s| s.bytes).sum::<u64>();
        let recurrent = if self.cache.resident_requires_checkpoint() {
            self.runtime.recurrent_state_size(SESSION)?
        } else {
            0
        };
        let available = self
            .cache
            .resident_checkpoint_max_bytes
            .saturating_sub(retained);
        ensure!(
            recurrent.saturating_add(count * 8) <= available,
            "branch checkpoint budget exhausted"
        );
        let _reservation = self
            .cache
            .reserve_snapshot_host_memory(
                &mut self.runtime,
                SESSION,
                StagePrefixCachePayload::ResidentKv,
                count,
                None,
            )
            .context("insufficient host memory for branch")?;
        let sequence = lock_resident_sequences(&self.cache.resident_sequences).allocate()?;
        let saved = self
            .runtime
            .save_resident_prefix(SESSION, sequence, count)
            .and_then(|()| self.runtime.resident_prefix_bytes(SESSION, sequence))
            .and_then(|bytes| {
                let total = bytes.saturating_add(count * 4);
                ensure!(
                    total <= available,
                    "native checkpoint exceeded branch budget"
                );
                Ok(total)
            });
        let bytes = match saved {
            Ok(bytes) => bytes,
            Err(error) => {
                self.release_sequence(sequence)?;
                return Err(error);
            }
        };
        let boundary = Arc::new(Boundary {
            sequence,
            tokens: Arc::from(self.history.as_slice()),
        });
        self.current = Arc::downgrade(&boundary);
        self.slots.push(Slot {
            sequence,
            owner: self.current.clone(),
            bytes,
        });
        Ok(FrozenBranch(boundary))
    }

    /// Exchange a parked branch with the live one. A temporary third slot
    /// protects the source until native restore has committed.
    pub fn switch(&mut self, parked: &mut FrozenBranch) -> Result<()> {
        self.collect()?;
        let destination = Arc::downgrade(&parked.0);
        ensure!(
            self.slots
                .iter()
                .any(|slot| slot.owner.ptr_eq(&destination)),
            "foreign branch"
        );
        if self.current.ptr_eq(&destination) {
            return Ok(());
        }
        if self.slots.len() == PARKED
            && self.current.strong_count() == 0
            && Arc::strong_count(&parked.0) > 1
        {
            anyhow::bail!("switch would retain too many branches");
        }
        let outgoing = self.freeze(PARKED + 1)?;
        self.failed = true;
        if let Err(error) = self.restore(parked) {
            self.restore(&outgoing)
                .context("branch rollback failed, discard lane")?;
            self.failed = false;
            return Err(error);
        }
        self.failed = false;
        *parked = outgoing;
        self.collect()
    }

    fn restore(&mut self, snapshot: &FrozenBranch) -> Result<()> {
        self.runtime
            .restore_resident_prefix(SESSION, snapshot.0.sequence, &snapshot.0.tokens)?;
        self.history.clear();
        self.history.extend_from_slice(&snapshot.0.tokens);
        self.check_position()?;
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
            self.release_sequence(slot.sequence)?;
        }
        Ok(())
    }

    fn release_sequence(&mut self, sequence: i32) -> Result<()> {
        let dropped = self
            .runtime
            .drop_resident_prefix_sequence(SESSION, sequence);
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
        let config = StageConfig {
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
        };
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
        assert_eq!(lane.runtime.memory_used_cells(SESSION)?, 10);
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

    fn check_failed_switch(lane: &mut ResidentLane) -> Result<()> {
        let mut missing = lane.fork()?;
        let mut impostor = FrozenBranch(Arc::new(Boundary {
            sequence: missing.0.sequence,
            tokens: missing.0.tokens.clone(),
        }));
        lane.append(&[42])?;
        let expected = lane.tokens().to_owned();
        assert!(lane.switch(&mut impostor).is_err());
        // Remove just the destination behind the handle to force native rejection.
        lane.runtime
            .drop_resident_prefix_sequence(SESSION, missing.0.sequence)?;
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
