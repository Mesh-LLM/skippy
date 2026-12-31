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
        .inline()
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
    verify_extension(&mut lane, &manager, desc.payload_bytes)?;
    let mut restored = Vec::new();
    for tier in [BranchTier::Host, BranchTier::Disk] {
        for i in 0..5 {
            if tier == BranchTier::Disk {
                lane.trim_host(0);
                assert!(
                    lane.export_buffer
                        .as_ref()
                        .is_none_or(|v| v.capacity() == 0)
                );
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
    compare_raw_imports(&config, &original, &prefix, &restored)?;
    for (i, actual) in restored.iter().enumerate() {
        assert_eq!(
            actual, &reference,
            "restore {i} differs from uninterrupted decode"
        );
    }
    Ok(())
}

fn verify_extension(
    lane: &mut ResidentLane,
    manager: &L3CacheManager,
    kv_bytes: u64,
) -> Result<()> {
    let parent_bytes = lane.host.stats().bytes;
    let original = read_live(lane)?;
    let first = manager.usage()?;
    let child = lane.fork()?;
    let start = Instant::now();
    let second = lane.offload(&child)?;
    eprintln!("CHILD_SAVE_NS {}", start.elapsed().as_nanos());
    let stats = lane.host.stats();
    ensure!(
        second.captured_bytes() < kv_bytes,
        "child did not inherit base rows"
    );
    assert_eq!(lane.tier(&child)?, BranchTier::Host);
    for staged in [
        second.stage(&lane.host)?,
        second.stage(&skippy_cache::L2Tier::new(0))?,
    ] {
        compare_bytes(&staged, &original)?;
    }
    if let Some(spare) = &lane.export_buffer {
        assert!(spare.len() as u64 <= second.captured_bytes());
        assert!(spare.capacity() as u64 + stats.bytes <= stats.budget_bytes);
        eprintln!("SUFFIX_BUFFER {} {}", spare.len(), spare.capacity());
    }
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
    Ok(())
}

fn read_live(lane: &mut ResidentLane) -> Result<Staged> {
    let page = lane
        .runtime
        .inline()
        .live_branch_page(SESSION, lane.history.len() as u64)?;
    let recurrent = lane.runtime.inline().export_recurrent_state(SESSION)?;
    Ok(Staged {
        desc: page.desc,
        payload: ExactStatePayload::kv_recurrent(page.payload, recurrent),
    })
}

fn verify_bytes(lane: &mut ResidentLane, original: &Staged) -> Result<()> {
    let live = read_live(lane)?;
    compare_bytes(&live, original)
}

fn compare_bytes(live: &Staged, original: &Staged) -> Result<()> {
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
    restored: &[Vec<i32>],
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
            lane.runtime.inline(),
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

#[test]
#[ignore = "requires Linux CUDA and SKIPPY_BRANCH_MODEL"]
fn cuda_branch_destinations() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let config = model_config()?;
    let mut lane = ResidentLane::open(&config)?;
    assert!(export::cuda_kv(&config));
    let prefix: Vec<_> = (0..4096).map(|i| 1 + (i * 17) % 131).collect();
    lane.append(&prefix)?;
    let parent = lane.fork()?;
    let Restore::Resident(sequence) = lane.stage(&parent)? else {
        unreachable!()
    };
    let original = read_live(&mut lane)?;
    let expected = original.payload.kv_bytes()?.unwrap();
    let mut reuse = export::destination(expected.len(), true);
    let mut arms = ["fresh", "prepared", "reuse"];
    for round in 0..7 {
        for arm in arms {
            let start = Instant::now();
            let destination = if arm == "reuse" {
                std::mem::take(&mut reuse)
            } else {
                export::destination(expected.len(), arm == "prepared")
            };
            let page = lane.runtime.inline().export_branch_page(
                SESSION,
                sequence,
                prefix.len() as u64,
                destination,
            )?;
            let elapsed = start.elapsed();
            assert_eq!(page.desc, original.desc);
            ensure!(page.payload == expected.as_ref(), "KV export drift");
            eprintln!(
                "DESTINATION_NS {round} {arm} {} {}",
                page.payload.len(),
                elapsed.as_nanos()
            );
            if arm == "reuse" {
                reuse = page.payload;
                reuse.fill(0xa5);
            }
        }
        if round > 0 {
            arms.rotate_left(1);
        }
    }
    lane.release(parent)
}

#[test]
#[ignore = "requires SKIPPY_BRANCH_MODEL and SKIPPY_BRANCH_SHA256"]
fn long_branch_exchange() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = model_config()?;
    config.source_model_sha256 = Some(std::env::var("SKIPPY_BRANCH_SHA256")?);
    config.kv_cache.as_mut().unwrap().l2_max_bytes = 0;
    let root = tempfile::tempdir()?;
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(4 << 30, 0))?;
    let mut lane = ResidentLane::open_tiered(&config, manager)?;
    let prefix: Vec<_> = (0..49152).map(|i| 1 + (i * 17) % 131).collect();
    lane.append(&prefix)?;
    let mut parent = lane.fork()?;
    let original = read_live(&mut lane)?;
    let start = Instant::now();
    let image = lane.offload(&parent)?;
    eprintln!(
        "LONG_SAVE_NS {} {}",
        image.size(),
        start.elapsed().as_nanos()
    );
    let reference = predictions(&mut lane)?;
    eprintln!("LONG_REFERENCE {reference:?}");
    let child = lane.fork()?;
    // A retained child cannot share imported rows with its parent.
    assert!(lane.switch(&mut parent).is_err());
    assert_eq!(lane.tokens().len(), prefix.len() + 32);
    let outgoing = lane.offload(&child)?;
    assert_eq!(lane.tier(&parent)?, BranchTier::Disk);
    let start = Instant::now();
    let (target, rollback) =
        std::thread::spawn(move || -> Result<_> { Ok((image.prepare()?, outgoing.prepare()?)) })
            .join()
            .unwrap()?;
    eprintln!("LONG_PREPARE_PAIR_NS {}", start.elapsed().as_nanos());
    let start = Instant::now();
    lane.switch_prepared(&mut parent, target, rollback)?;
    eprintln!("LONG_COMMIT_NS {}", start.elapsed().as_nanos());
    assert_eq!(lane.tokens(), prefix);
    verify_bytes(&mut lane, &original)?;
    let actual = predictions(&mut lane)?;
    eprintln!("LONG_ACTUAL {actual:?}");
    assert_eq!(actual, reference);
    lane.release(parent)?;
    lane.release(child)
}

#[test]
#[ignore = "requires a 24-layer dense target with no recurrent state"]
fn dense_worker_exchange() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = model_config()?;
    config.ctx_size = 16384;
    config.source_model_sha256 = Some(std::env::var("SKIPPY_BRANCH_SHA256")?);
    config.kv_cache.as_mut().unwrap().l2_max_bytes = 256 << 20;
    let root = tempfile::tempdir()?;
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1 << 30, 0))?;
    let mut lane = ResidentLane::open_scheduled(&config, Some(manager), None)?;
    ensure!(
        lane.cache.dense_without_recurrent,
        "expected attention-only target"
    );
    let prefix: Vec<_> = (0..4096).map(|i| 1 + (i * 17) % 131).collect();
    lane.append(&prefix)?;
    let saved = lane.fork()?;
    let reference = predictions(&mut lane)?;
    eprintln!("DENSE live {reference:?}");
    for tier in [BranchTier::Resident, BranchTier::Host, BranchTier::Disk] {
        match tier {
            BranchTier::Resident => {}
            BranchTier::Host => {
                lane.offload(&saved)?;
            }
            BranchTier::Disk => lane.trim_host(0),
        }
        assert_eq!(lane.tier(&saved)?, tier);
        let mut exchange = saved.clone();
        lane.switch(&mut exchange)?;
        lane.release(exchange)?;
        assert_eq!(lane.tokens(), prefix);
        let actual = predictions(&mut lane)?;
        eprintln!("DENSE {tier:?} {actual:?}");
        assert_eq!(reference, actual);
    }
    lane.release(saved)?;
    assert!(lane.slots.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires target weights"]
fn branch_lineage_rollover() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = model_config()?;
    config.source_model_sha256 = Some(std::env::var("SKIPPY_BRANCH_SHA256")?);
    config.kv_cache.as_mut().unwrap().l2_max_bytes = 0;
    let root = tempfile::tempdir()?;
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(4 << 30, 0))?;
    let mut lane = ResidentLane::open_tiered(&config, manager.clone())?;
    let prefix: Vec<_> = (0..2051).map(|i| 1 + (i * 17) % 131).collect();
    lane.append(&prefix)?;
    let mut image = lane.checkpoint()?;
    for i in 1..=10 {
        assert_eq!(lane.checkpoint()?.key(), image.key());
        lane.append(&[i, 2 * i, 3 * i])?;
        image = lane.checkpoint()?;
        assert_eq!(image.captured_bytes() == image.size(), i == 9);
        manager.prune_to(0)?;
        assert_eq!(manager.inventory()?.len(), (i as usize % 9) + 1);
        let expected = read_live(&mut lane)?;
        compare_bytes(&image.stage(&lane.host)?, &expected)?;
        assert!(lane.host.is_empty());
        eprintln!("DEPTH {i} {} {}", image.captured_bytes(), image.size());
    }
    let expected = predictions(&mut lane)?;
    drop(lane);
    let runtime = crate::runtime_state::load_runtime(&config)?.context("missing model")?;
    let cache = KvStageIntegration::from_runtime_with_l3_manager(
        &config,
        &runtime,
        Some(manager.clone()),
        None,
    )?
    .context("missing cache")?;
    let ready = image.prepare()?;
    let duplicate = image.prepare()?;
    let mut rt = runtime.lock().unwrap();
    cache.start_branch_session(&mut rt, "continued", ready)?;
    assert!(
        cache
            .start_branch_session(&mut rt, "continued", duplicate)
            .is_err()
    );
    let actual = (1..=32)
        .map(|i| rt.prefill_chunked_sampled("continued", &[i * 3], None))
        .collect::<Result<Vec<_>>>()?;
    eprintln!("SESSION_REFERENCE {expected:?}");
    eprintln!("SESSION_ACTUAL {actual:?}");
    assert_eq!(actual, expected);
    rt.drop_session_timed("continued")?;
    drop(rt);
    drop(image);
    manager.prune_to(0)?;
    assert!(manager.inventory()?.is_empty());
    Ok(())
}
