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
    let control = stream(Schedule::Alone)?;
    let interleaved = stream(Schedule::Eager)?;
    assert_eq!(
        control.foreground, interleaved.foreground,
        "interleaved prediction drift"
    );
    Ok(())
}

#[derive(Clone, Copy)]
enum Schedule {
    Alone,
    Eager,
    Priority,
}

#[derive(Debug, PartialEq, Eq)]
struct Trace {
    foreground: Vec<i32>,
    background: Vec<i32>,
    history: Vec<i32>,
    cells: u64,
}

#[test]
#[ignore = "requires target and DFlash2 weights"]
fn branch_priority_pair() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let arms = if std::env::var_os("SKIPPY_PRIORITY_FIRST").is_some() {
        [Schedule::Priority, Schedule::Eager]
    } else {
        [Schedule::Eager, Schedule::Priority]
    };
    assert_eq!(stream(arms[0])?, stream(arms[1])?);
    Ok(())
}

fn stream(schedule: Schedule) -> Result<Trace> {
    use std::time::Duration;

    let config = model_config()?;
    let draft = std::env::var("SKIPPY_BRANCH_DRAFT")?;
    let mut lane = ResidentLane::open_scheduled(&config, None, Some(draft.as_ref()))?;
    let prefix: Vec<_> = (0..4096).map(|i| 1 + (i * 17) % 131).collect();
    lane.append(&prefix)?;
    let interleave = match schedule {
        Schedule::Alone => "false",
        Schedule::Eager => "true",
        Schedule::Priority => "priority",
    };
    let mut background = if matches!(schedule, Schedule::Alone) {
        None
    } else {
        Some(BackgroundPrefill::new(
            lane.fork()?,
            std::num::NonZeroUsize::new(64).unwrap(),
        ))
    };
    let mut completed = Vec::new();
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
        if let Some(work) = &mut background {
            if turn % 4 == 3 {
                work.enqueue(&lane, &prefix[..64])?;
            }
            // Only inspect arrivals already due. The owner has no oracle
            // for the next user request. Recheck after every quantum.
            while work.pending_tokens() > 0 {
                let ready = turn < 63 && start.elapsed() >= Duration::from_millis((turn + 1) * 150);
                let view = if ready && matches!(schedule, Schedule::Priority) {
                    Foreground::Ready
                } else {
                    Foreground::Idle
                };
                match work.poll(&mut lane, view)? {
                    PrefillProgress::Committed(prediction) => {
                        completed.push(prediction);
                        eprintln!(
                            "CHUNK {interleave} {turn} {} {prediction} {}",
                            completed.len(),
                            start.elapsed().as_nanos()
                        );
                    }
                    PrefillProgress::Deferred => break,
                    PrefillProgress::Empty => unreachable!(),
                }
            }
        }
    }
    if let Some(work) = background {
        assert_eq!(work.pending_tokens(), 0);
        assert_eq!(completed.len(), 16);
        let parked = work.into_branch();
        assert_eq!(&parked.0.tokens[..prefix.len()], prefix);
        assert_eq!(&parked.0.tokens[prefix.len()..], prefix[..64].repeat(16));
        lane.release(parked)?;
    }
    assert!(lane.slots.is_empty());
    let elapsed = start.elapsed().as_nanos();
    let cells = lane.runtime.used()?;
    eprintln!("STREAM_END {interleave} {elapsed} {cells}");
    Ok(Trace {
        foreground: predictions,
        background: completed,
        history: lane.tokens().to_vec(),
        cells,
    })
}

#[test]
#[ignore = "requires target weights"]
fn background_queue_boundaries() -> Result<()> {
    use std::num::NonZeroUsize;

    skippy_runtime::test_support::require_native_runtime();
    let mut lane = ResidentLane::open_scheduled(&model_config()?, None, None)?;
    let prefix = [1, 3, 5];
    lane.append(&prefix)?;
    let original = lane.fork()?;
    let mut work = BackgroundPrefill::new(original.clone(), NonZeroUsize::new(2).unwrap());
    assert_eq!(
        work.poll(&mut lane, Foreground::Idle)?,
        PrefillProgress::Empty
    );
    for invalid in [&[][..], &[-1], &[1, 2, 3]] {
        assert!(work.enqueue(&lane, invalid).is_err());
    }
    lane.append(&[7])?;
    let hold = lane.fork()?;
    work.enqueue(&lane, &[8, 9])?;
    work.enqueue(&lane, &[10])?;
    let initial = lane.runtime.used()?;
    assert_eq!(
        work.poll(&mut lane, Foreground::Ready)?,
        PrefillProgress::Deferred
    );
    assert_eq!(
        work.poll(&mut lane, Foreground::Due(Instant::now()))?,
        PrefillProgress::Deferred
    );
    assert!(work.poll(&mut lane, Foreground::Idle).is_err());
    assert_eq!(work.pending_tokens(), 3);
    assert_eq!(lane.runtime.used()?, initial);
    assert_eq!(lane.tokens(), &[1, 3, 5, 7]);
    lane.release(hold)?;
    assert!(matches!(
        work.poll(&mut lane, Foreground::Idle)?,
        PrefillProgress::Committed(_)
    ));
    assert_eq!(work.pending_tokens(), 1);
    assert_eq!(lane.tokens(), &[1, 3, 5, 7]);
    assert_eq!(&*original.0.tokens, &prefix);
    let parked = work.into_branch();
    assert_eq!(&*parked.0.tokens, &[1, 3, 5, 8, 9]);
    lane.release(parked)?;
    lane.release(original)?;
    assert_eq!(lane.runtime.used()?, 4);
    assert!(lane.slots.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires target and DFlash2 weights"]
fn branch_lineage_fanout() -> Result<()> {
    exercise_lineage(4109, 8)
}

#[test]
#[ignore = "requires target and DFlash2 weights"]
fn branch_lineage_long() -> Result<()> {
    exercise_lineage(49152, 2)
}

fn exercise_lineage(count: usize, children: usize) -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = model_config()?;
    config.source_model_sha256 = Some(std::env::var("SKIPPY_BRANCH_SHA256")?);
    config.kv_cache.as_mut().unwrap().l2_max_bytes = 3 << 30;
    let root = tempfile::tempdir()?;
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(8 << 30, 0))?;
    let draft = std::env::var("SKIPPY_BRANCH_DRAFT")?;
    let mut lane =
        ResidentLane::open_scheduled(&config, Some(manager.clone()), Some(draft.as_ref()))?;
    let prefix: Vec<_> = (0..count).map(|i| 1 + (i as i32 * 17) % 131).collect();
    lane.append(&prefix)?;
    let parent = lane.fork()?;
    let cells = lane.runtime.used()?;
    let root_image = lane.checkpoint()?;
    assert_eq!(root_image.key(), lane.offload(&parent)?.key());
    assert_eq!(root_image.captured_bytes(), root_image.size());
    let mut saved = Vec::new();
    for i in 0..children {
        let mut arms = [false, true];
        if i % 2 != 0 {
            arms.reverse();
        }
        let mut predictions = Vec::new();
        for inherit in arms {
            assert_eq!(lane.tokens(), prefix);
            let next = lane.append(&[17 + i as i32; 32])?;
            if !inherit {
                // Control: force an independent root with identical inputs.
                lane.ancestor = Origin::default();
            }
            let used = lane.runtime.used()?;
            let child = lane.fork()?;
            assert_eq!(lane.runtime.used()?, used);
            let started = Instant::now();
            let image = lane.offload(&child)?;
            let ns = started.elapsed().as_nanos();
            assert_eq!(image.captured_bytes() < image.size(), inherit);
            assert_eq!(lane.tier(&child)?, BranchTier::Host);
            let actual = generate(&mut lane, next, 16)?;
            eprintln!(
                "CAPTURE {i} {inherit} {} {} {ns} {used} {actual:?}",
                image.captured_bytes(),
                image.size()
            );
            predictions.push(actual.clone());
            if inherit {
                saved.push((child, next, actual));
            } else {
                lane.release(child)?;
            }
            let mut back = parent.clone();
            // The large prefix leaves no room for a resident rollback.
            let rollback = lane.fork()?;
            lane.offload(&rollback)?;
            lane.switch(&mut back)?;
            lane.release(back)?;
            lane.release(rollback)?;
            assert_eq!(lane.runtime.used()?, cells);
        }
        assert_eq!(predictions[0], predictions[1]);
    }
    let stats = lane.host.stats();
    eprintln!(
        "FANOUT {count} {children} {cells} {} {}",
        stats.logical_bytes, stats.bytes
    );
    ensure!(stats.logical_bytes > stats.bytes, "no host sharing");
    drop(root_image);
    lane.release(parent)?;
    lane.trim_host(0);
    manager.prune_to(0)?;
    // Release the original lane and every parent handle before importing
    // children in reverse order on an independent worker.
    let images = saved
        .into_iter()
        .map(|(child, next, expected)| Ok((lane.offload(&child)?, next, expected)))
        .collect::<Result<Vec<_>>>()?;
    drop(lane);
    manager.prune_to(0)?;
    let mut fresh =
        ResidentLane::open_scheduled(&config, Some(manager.clone()), Some(draft.as_ref()))?;
    for (image, next, expected) in images.into_iter().rev() {
        let mut child = fresh.attach(&image)?;
        assert_eq!(fresh.tier(&child)?, BranchTier::Disk);
        if fresh.tokens().is_empty() {
            fresh.start(&child)?;
        } else {
            let rollback = fresh.fork()?;
            fresh.offload(&rollback)?;
            fresh.switch(&mut child)?;
        }
        fresh.release(child)?;
        let resumed = generate(&mut fresh, next, 16)?;
        eprintln!("REPLAY {resumed:?}");
        assert_eq!(expected, resumed);
    }
    drop(fresh);
    manager.prune_to(0)?;
    assert!(manager.inventory()?.is_empty());
    Ok(())
}
