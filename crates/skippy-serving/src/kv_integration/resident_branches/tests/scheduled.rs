use super::*;
use skippy_cache::StoreLimits;
use std::time::Instant;

fn generate(lane: &mut ResidentLane, mut next: i32, count: usize) -> Result<Vec<i32>> {
    let mut inputs = Vec::new();
    let mut proposed = 0;
    let mut blocks = 0;
    while let Some(remaining) = std::num::NonZeroUsize::new(count - inputs.len()) {
        let block = lane.decode_block(next, remaining)?;
        proposed += block.proposed;
        next = block.next;
        inputs.extend(block.inputs);
        blocks += 1;
    }
    eprintln!("GENERATE {blocks} {proposed} {inputs:?} {next}");
    ensure!(proposed > 0, "no draft proposals");
    inputs.push(next);
    Ok(inputs)
}

#[test]
#[ignore = "requires target and DFlash2 weights"]
fn scheduled_branch_continuation() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = model_config()?;
    config.source_model_sha256 = Some(std::env::var("SKIPPY_BRANCH_SHA256")?);
    config.kv_cache.as_mut().unwrap().l2_max_bytes = 512 << 20;
    let root = tempfile::tempdir()?;
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(4 << 30, 0))?;
    let draft = std::env::var("SKIPPY_BRANCH_DRAFT")?;
    let mut lane = ResidentLane::open_scheduled(&config, Some(manager), Some(draft.as_ref()))?;
    let prefix: Vec<_> = (0..4096).map(|i| 1 + (i * 17) % 131).collect();
    let next = lane.append(&prefix)?;
    let mut parent = lane.fork()?;
    let alias = parent.clone();
    let expected = generate(&mut lane, next, 32)?;
    for tier in [BranchTier::Resident, BranchTier::Host, BranchTier::Disk] {
        if tier == BranchTier::Host {
            lane.offload(&parent)?;
        }
        if tier == BranchTier::Disk {
            lane.trim_host(0);
        }
        assert_eq!(lane.tier(&parent)?, tier);
        let start = Instant::now();
        lane.switch(&mut parent)?;
        eprintln!("SWITCH {tier:?} {}", start.elapsed().as_nanos());
        lane.release(parent)?;
        assert_eq!(lane.tokens(), prefix);
        let actual = generate(&mut lane, next, 32)?;
        assert_eq!(expected, actual, "{tier:?} continuation drift");
        assert_eq!(&lane.tokens()[prefix.len()..], &actual[..32]);
        parent = alias.clone();
    }
    lane.release(parent)?;
    lane.release(alias)?;
    assert!(lane.slots.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires target and DFlash2 weights"]
fn scheduled_branch_stream() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let control = stream(false)?;
    let interleaved = stream(true)?;
    assert_eq!(control, interleaved, "interleaved prediction drift");
    Ok(())
}

fn stream(interleave: bool) -> Result<Vec<i32>> {
    use std::time::Duration;

    let config = model_config()?;
    let draft = std::env::var("SKIPPY_BRANCH_DRAFT")?;
    let mut lane = ResidentLane::open_scheduled(&config, None, Some(draft.as_ref()))?;
    let prefix: Vec<_> = (0..4096).map(|i| 1 + (i * 17) % 131).collect();
    lane.append(&prefix)?;
    let mut background = interleave.then(|| lane.fork()).transpose()?;
    let mut predictions = Vec::new();
    let start = Instant::now();
    for turn in 0..64 {
        // Absolute deadlines retain queueing delay even when service falls behind.
        let due = start + Duration::from_millis(turn * 150);
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        let queued = due.elapsed().as_nanos();
        let text = format!("\nItem {turn}. The color is blue. Repeat the color:");
        let mut tokens = lane
            .runtime
            .run("branch-tokenize", move |rt| rt.model.tokenize(&text, false))?;
        if let Some(&previous) = predictions.last() {
            tokens.insert(0, previous);
        }
        let next = lane.append(&tokens)?;
        let bytes = lane.runtime.run("branch-render", move |rt| {
            rt.model.detokenize_bytes(&[next])
        })?;
        let elapsed = due.elapsed().as_nanos();
        ensure!(!bytes.is_empty(), "empty token");
        predictions.push(next);
        let used = lane.runtime.used()?;
        eprintln!("ARRIVAL {interleave} {turn} {queued} {elapsed} {next} {used}");
        if let Some(parked) = &mut background
            && turn % 4 == 3
        {
            lane.switch(parked)?;
            lane.append(&prefix[..64])?;
            lane.switch(parked)?;
        }
    }
    if let Some(parked) = background {
        assert_eq!(parked.0.tokens.len(), prefix.len() + 1024);
        lane.release(parked)?;
    }
    assert!(lane.slots.is_empty());
    eprintln!(
        "STREAM_END {interleave} {} {}",
        start.elapsed().as_nanos(),
        lane.runtime.used()?
    );
    Ok(predictions)
}
