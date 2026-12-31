use super::*;
use std::num::NonZeroUsize;

#[test]
#[ignore = "requires target and DFlash2 weights"]
fn warm_draft_nested_exchange() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let uninterrupted = continuation(false)?;
    let resumed = continuation(true)?;
    assert_eq!(uninterrupted, resumed);
    Ok(())
}

fn continuation(nested: bool) -> Result<Vec<i32>> {
    let draft = std::env::var("SKIPPY_BRANCH_DRAFT")?;
    let mut lane = ResidentLane::open_scheduled(&model_config()?, None, Some(draft.as_ref()))?;
    let (prefix, suffix) = lane.runtime.run("branch-prompt", |rt| {
        let line = "The quick brown fox jumps over the lazy dog.\n";
        Ok((
            rt.model.tokenize(&line.repeat(128), true)?,
            rt.model.tokenize(&line.repeat(12), false)?,
        ))
    })?;
    lane.append(&prefix)?;
    if nested {
        let mut outer = lane.fork()?;
        lane.append(&[23, 42])?;
        let mut inner = lane.fork()?;
        lane.append(&[7, 9, 11])?;
        lane.switch(&mut inner)?;
        assert_eq!(&lane.tokens()[prefix.len()..], &[23, 42]);
        lane.release(inner)?;
        lane.switch(&mut outer)?;
        lane.release(outer)?;
        assert_eq!(lane.tokens(), prefix);
        assert!(lane.slots.is_empty());
    }
    // Identical new target features let a restored draft warm up naturally.
    let mut anchor = lane.append(&suffix)?;
    let mut inputs = Vec::new();
    let mut full = 0;
    let mut proposed = 0;
    let mut accepted = 0;
    while let Some(left) = NonZeroUsize::new(32 - inputs.len()) {
        let block = lane.decode_block(anchor, left)?;
        let matches = block.inputs.len() - 1;
        full += usize::from(matches > 0 && matches == block.proposed);
        accepted += matches;
        proposed += block.proposed;
        inputs.extend(block.inputs);
        anchor = block.next;
    }
    assert_eq!(&lane.tokens()[prefix.len() + suffix.len()..], inputs);
    inputs.push(anchor);
    eprintln!("WARM {nested} {full} {accepted} {proposed} {inputs:?}");
    ensure!(full > 0, "no fully accepted draft block");
    Ok(inputs)
}
