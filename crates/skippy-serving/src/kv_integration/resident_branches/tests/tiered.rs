use super::*;
use skippy_cache::StoreLimits;
use std::time::Instant;

fn predictions(lane: &mut ResidentLane) -> Result<Vec<i32>> {
    (1..=32).map(|i| lane.append(&[i * 3])).collect()
}

#[test]
#[ignore = "requires SKIPPY_BRANCH_MODEL and SKIPPY_BRANCH_SHA256"]
fn tiered_branches() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = model_config()?;
    config.source_model_sha256 = Some(std::env::var("SKIPPY_BRANCH_SHA256")?);
    config.kv_cache.as_mut().unwrap().l2_max_bytes = 512 << 20;
    let root = tempfile::tempdir()?;
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(2 << 30, 0))?;
    let mut lane = ResidentLane::open_tiered(&config, manager.clone())?;
    let prefix: Vec<_> = (0..4096).map(|i| 1 + (i * 17) % 131).collect();
    lane.append(&prefix)?;
    let mut parent = lane.fork()?;
    let Restore::Resident(sequence) = lane.stage(&parent)? else {
        unreachable!()
    };
    let desc = lane
        .runtime
        .branch_page_desc(SESSION, sequence, prefix.len() as u64)?;
    assert_eq!(desc.layer_end, 48);
    assert_eq!(
        desc.components
            .iter()
            .map(|part| part.layer_count)
            .sum::<u32>(),
        48
    );
    let original = read_live(&mut lane)?;
    let alias = parent.clone();
    let reference = predictions(&mut lane)?;
    eprintln!("TIER_REFERENCE {reference:?}");
    time_clones(&alias, BranchTier::Resident);
    for i in 0..5 {
        let start = Instant::now();
        lane.switch(&mut parent)?;
        eprintln!("RESTORE_NS Resident {i} {}", start.elapsed().as_nanos());
        lane.release(parent)?;
        let actual = predictions(&mut lane)?;
        eprintln!("TIER_ACTUAL Resident {i} {actual:?}");
        assert_eq!(reference, actual);
        parent = alias.clone();
    }
    let start = Instant::now();
    let image = lane.offload(&parent)?;
    eprintln!("OFFLOAD_NS {}", start.elapsed().as_nanos());
    assert_eq!(lane.tier(&alias)?, BranchTier::Host);
    time_clones(&alias, BranchTier::Host);
    let parent_bytes = lane.host.stats().bytes;
    let first = manager.usage()?;
    let child = lane.fork()?;
    let second = lane.offload(&child)?;
    let stats = lane.host.stats();
    eprintln!(
        "SHARING {} {} {}",
        parent_bytes, stats.bytes, stats.shared_bytes_admitted
    );
    let both = manager.usage()?;
    eprintln!(
        "SEGMENTS {} {} {} {} {}",
        stats.logical_bytes,
        first.used_bytes,
        both.used_bytes,
        first.unique_segments,
        both.unique_segments
    );
    assert!(stats.shared_bytes_admitted > 0);
    assert!(both.used_bytes < stats.logical_bytes);
    lane.release(child)?;
    drop(second);
    manager.prune_to(0)?;
    assert_eq!(manager.inventory()?.len(), 1);
    let mut restored = Vec::new();
    for tier in [BranchTier::Host, BranchTier::Disk] {
        for i in 0..5 {
            if tier == BranchTier::Disk {
                lane.trim_host(0);
                if i == 0 {
                    time_clones(&alias, tier);
                }
            }
            assert_eq!(lane.tier(&parent)?, tier);
            let start = Instant::now();
            lane.switch(&mut parent)?;
            eprintln!("RESTORE_NS {tier:?} {i} {}", start.elapsed().as_nanos());
            assert_eq!(lane.tokens(), prefix);
            assert_eq!(lane.tier(&alias)?, BranchTier::Host);
            verify_bytes(&mut lane, &original)?;
            lane.release(parent)?;
            let actual = predictions(&mut lane)?;
            eprintln!("TIER_ACTUAL {tier:?} {i} {actual:?}");
            restored.push(actual);
            parent = alias.clone();
        }
    }
    lane.release(parent)?;
    lane.release(alias)?;
    assert_eq!(lane.host.stats().bytes, 0);
    drop(lane);
    manager.prune_to(0)?;
    let mut fresh = ResidentLane::open_tiered(&config, manager.clone())?;
    let attached = fresh.attach(&image)?;
    drop(image);
    fresh.start(&attached)?;
    verify_bytes(&mut fresh, &original)?;
    let actual = predictions(&mut fresh)?;
    eprintln!("TIER_ACTUAL Reopen 0 {actual:?}");
    restored.push(actual);
    fresh.release(attached)?;
    drop(fresh);
    manager.prune_to(0)?;
    assert!(manager.inventory()?.is_empty());
    compare_raw_imports(&config, &original, &prefix, restored)
}

fn read_live(lane: &mut ResidentLane) -> Result<Staged> {
    let page = lane
        .runtime
        .live_branch_page(SESSION, lane.tokens().len() as u64)?;
    let recurrent = lane.runtime.export_recurrent_state(SESSION)?;
    Ok(Staged {
        desc: page.desc,
        payload: ExactStatePayload::kv_recurrent(page.payload, recurrent),
    })
}

fn verify_bytes(lane: &mut ResidentLane, original: &Staged) -> Result<()> {
    let live = read_live(lane)?;
    ensure!(live.desc == original.desc, "page descriptor drift");
    ensure!(
        live.payload.kv_bytes()? == original.payload.kv_bytes()?,
        "attention state drift"
    );
    ensure!(
        live.payload.recurrent_state_bytes()? == original.payload.recurrent_state_bytes()?,
        "recurrent state drift"
    );
    eprintln!("BYTE_MATCH {}", live.payload.byte_len());
    Ok(())
}

// Reproduce the allocation history and outgoing lease but bypass both cache
// tiers. A changed reduction order can alter greedy answers after relocation.
fn compare_raw_imports(
    config: &StageConfig,
    original: &Staged,
    prefix: &[i32],
    restored: Vec<Vec<i32>>,
) -> Result<()> {
    let mut lane = ResidentLane::open(config)?;
    lane.append(prefix)?;
    let alias = lane.fork()?;
    predictions(&mut lane)?;
    for _ in 0..5 {
        let mut parent = alias.clone();
        lane.switch(&mut parent)?;
        lane.release(parent)?;
        predictions(&mut lane)?;
    }
    lane.release(alias)?;
    let child = lane.fork()?;
    lane.release(child)?;
    let mut direct = Vec::new();
    for i in 0..11 {
        let guard = if i == 10 {
            drop(lane);
            lane = ResidentLane::open(config)?;
            None
        } else {
            Some(lane.fork()?)
        };
        lane.cache.import_branch(
            &mut lane.runtime,
            SESSION,
            prefix,
            &original.payload,
            original.desc.clone(),
        )?;
        lane.history = prefix.to_vec();
        lane.current = Weak::new();
        if let Some(guard) = guard {
            lane.release(guard)?;
        }
        let answer = predictions(&mut lane)?;
        eprintln!("DIRECT {i} {answer:?}");
        direct.push(answer);
    }
    assert_eq!(direct, restored);
    Ok(())
}

fn time_clones(branch: &FrozenBranch, tier: BranchTier) {
    for i in 0..20 {
        let start = Instant::now();
        for _ in 0..1000 {
            std::hint::black_box(branch.clone());
        }
        eprintln!("CLONE_1000_NS {tier:?} {i} {}", start.elapsed().as_nanos());
    }
}
