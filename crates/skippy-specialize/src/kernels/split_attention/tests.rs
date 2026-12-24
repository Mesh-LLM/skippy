//! Block geometry, and synthetic partials against the FP64 causal reader. The device's
//! score and exponential instructions are not modelled.
mod oracle;

use super::*;
use compact::Grid;

#[test]
fn one_row_splits_cover_every_tile_once() -> Result<()> {
    for (capacity, slots) in [(1, 1), (145, 10), (1_360, 85), (40_960, 85), (262_144, 85)] {
        for total in [
            1, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2720, 2721, capacity,
        ] {
            if total > capacity {
                continue;
            }
            let plan = Plan::step(total - 1, NonZeroUsize::try_from(capacity)?)?;
            assert_eq!(plan.bytes()?, 24 * slots * 258 * 4);
            let read = plan.read([16, 32, 48], 4)?;
            assert!(read.entry == Entry::AttentionDecodeV2);
            assert_eq!(read.grid, [4, slots, 1]);
            let [past, capacity, stride] =
                [total - 1, capacity, slots].map(|n| u32::try_from(n).unwrap());
            assert_eq!(
                read.scalars,
                [1, 24, 4, 256, past, capacity, stride, 0.0625_f32.to_bits()]
            );
            let reduce = plan.reduce(4, [8, 12]);
            assert_eq!(reduce.grid, [24, 1, 1]);
            assert_eq!(reduce.scalars, [1, stride]);
            let tiles = total.div_ceil(32);
            let active = layout::active_splits(total, slots, layout::DECODE_TILE);
            assert_eq!(active, tiles.min(slots));
            let mut next = 0;
            for split in 0..active {
                let range = layout::tiles_for_split(tiles, active, split);
                assert_eq!(range.start, next);
                assert!(!range.is_empty());
                next = range.end;
            }
            assert_eq!(next, tiles);
        }
    }
    Ok(())
}

#[test]
fn one_row_merge_matches_the_causal_reader() -> Result<()> {
    let capacity = NonZeroUsize::try_from(145)?;
    for total in [1, 17, 32, 33, 64, 65, 129, 145] {
        oracle::check_synthetic(total, capacity)
            .with_context(|| format!("one row over {total} keys"))?;
    }
    Ok(())
}

#[test]
fn refuses_rows_beyond_the_cache_and_unaligned_operands() -> Result<()> {
    let capacity = NonZeroUsize::try_from(145)?;
    assert!(Plan::step(145, capacity).is_err());
    assert!(Plan::step(0, NonZeroUsize::try_from(262_145)?).is_err());
    for (rows, past) in [(0, 0), (1, 0), (6, 0), (5, 141), (5, usize::MAX)] {
        assert!(Plan::recorded(rows, past, capacity).is_err());
    }
    let plan = Plan::recorded(5, 140, capacity)?;
    plan.read([16, 32, 48], 4)?;
    for (inputs, partials) in [
        ([4, 32, 48], 4),
        ([16, 4, 48], 4),
        ([16, 32, 0], 4),
        ([16, 32, 48], 2),
        ([16, 32, 48], 0),
    ] {
        assert!(plan.read(inputs, partials).is_err());
    }
    Ok(())
}

#[test]
fn recorded_rows_group_only_when_every_row_fills_all_slots() -> Result<()> {
    let capacity = NonZeroUsize::try_from(40_960)?;
    for past in 0..=2688 {
        for rows in 2..=5 {
            let (entry, grid) = Plan::recorded(rows, past, capacity)?.reader();
            if past < 2688 {
                assert!(entry == Entry::AttentionReuse);
                assert_eq!(grid, [4, 85, rows]);
            } else {
                assert!(entry == Entry::AttentionVerify);
                assert_eq!(grid, [4, 85, 1]);
            }
        }
    }
    for slots in [0, 1, 84, 86, 512] {
        assert!(Grid::for_interval(8192, 5, slots).is_none());
    }
    for rows in [0, 1, 6] {
        assert!(Grid::for_interval(8192, rows, 85).is_none());
    }
    Ok(())
}

#[test]
fn grouped_rows_own_every_record_and_see_their_own_prefixes() -> Result<()> {
    for past in (2688..2752)
        .chain(8192..8448)
        .chain(40928..40960)
        .chain(262112..262144)
    {
        for width in 2..=5 {
            if past + width > 262144 {
                continue;
            }
            let capacity = NonZeroUsize::try_from(past + width)?;
            let (entry, launch) = Plan::recorded(width, past, capacity)?.reader();
            assert!(entry == Entry::AttentionVerify);
            let tiles: Vec<_> = (1..=width).map(|i| (past + i).div_ceil(32)).collect();
            let groups = tiles.chunk_by(|a, b| a == b).count();
            assert_eq!(launch, [4, 85 * groups, 1]);
            let grid = Grid::for_interval(past as u32, width as u32, 85).unwrap();
            assert_eq!(grid.grouped_tasks() as usize, launch[1]);
            assert!(grid.grouped_task(grid.grouped_tasks()).is_none());
            let mut owners = [[0; 85]; 5];
            for y in 0..grid.grouped_tasks() {
                let task = grid.grouped_task(y).unwrap();
                let split = task.split as usize;
                let first = task.first as usize;
                let count = task.count as usize;
                assert!(count > 0 && first + count <= width);
                let range = layout::tiles_for_split(tiles[first], 85, split);
                assert!(range.start < range.end);
                for row in first..first + count {
                    assert_eq!(tiles[row], tiles[first]);
                    owners[row][split] += 1;
                    if split == 84 {
                        let start = (range.end - 1) * 32;
                        let staged = past + first + count - start;
                        let visible = past + first + 1 - start + (row - first);
                        assert!(visible > 0 && visible <= staged && staged <= 32);
                        assert_eq!(start + visible, past + row + 1);
                    } else {
                        assert!(range.end * 32 <= past + row + 1);
                    }
                }
            }
            for (row, occupied) in owners.iter().enumerate() {
                assert_eq!(*occupied, [u8::from(row < width); 85]);
            }
        }
    }
    Ok(())
}

#[test]
fn staged_queries_are_aligned_and_disjoint_from_both_live_tiles() {
    const TILE: usize = 16_384;
    for rows in 2..=5 {
        for head in 0..4 {
            let mut written = [false; TILE / 16];
            for thread in 0..192 {
                let lane = thread % 32;
                let warp = thread / 32;
                for row in 0..rows {
                    let source = (row * 24 + head * 6 + warp) * 256 + lane * 8;
                    let target = TILE + (row * 6 + warp) * 512 + lane * 16;
                    assert_eq!(source % 8, 0);
                    assert!(source + 8 <= rows * 24 * 256);
                    assert_eq!(target % 16, 0);
                    assert!(target >= TILE && target + 16 <= TILE * 2);
                    let owner = &mut written[(target - TILE) / 16];
                    assert!(!*owner);
                    *owner = true;
                }
            }
            let active = rows * 6 * 32;
            assert!(written[..active].iter().all(|x| *x));
            assert!(!written[active..].iter().any(|x| *x));
        }
    }
}

#[test]
fn one_warp_owns_each_shared_row_and_reconstructs_all_channels() {
    let mut contents = [None; 8192];
    for warp in 0..6 {
        for r in 0..5 {
            let base = (warp * 5 + r) * 256;
            for start in (0..32).step_by(8) {
                for half in [0, 4] {
                    let mut banks = [false; 32];
                    for lane in start..start + 8 {
                        let first = (8 * lane) ^ (lane & 4) ^ half;
                        assert_eq!(first % 4, 0);
                        for j in 0..4 {
                            let word = base + first + j;
                            assert!(word < 8192);
                            let value = (warp, r, 8 * lane + half + j);
                            assert!(contents[word].replace(value).is_none());
                            assert!(!std::mem::replace(&mut banks[word % 32], true));
                        }
                    }
                    assert!(banks.into_iter().all(|set| set));
                }
            }
            for i in 0..8 {
                let mut banks = [false; 32];
                for lane in 0..32 {
                    let channel = lane + i * 32;
                    let word = base + (channel ^ ((channel / 8) & 4));
                    assert_eq!(contents[word], Some((warp, r, channel)));
                    assert!(!std::mem::replace(&mut banks[word % 32], true));
                }
            }
        }
    }
    assert!(contents[30 * 256..].iter().all(Option::is_none));
}
