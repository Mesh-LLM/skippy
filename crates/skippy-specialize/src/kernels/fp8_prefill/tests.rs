use super::*;

mod packed_add;
mod quantize;

/// `[channels, width]` of every shared projection, and the first row count its A8 tile takes.
const CROSSOVERS: [([usize; 2], usize); 7] = [
    ([12_288, 5120], 12),
    ([1024, 5120], 12),
    ([10_240, 5120], 11),
    ([6144, 5120], 11),
    ([17_408, 5120], 9),
    ([5120, 17_408], 25),
    ([5120, 6144], 25),
];

#[test]
fn small_tiles_start_at_their_measured_row_counts() {
    for ([channels, width], first) in CROSSOVERS {
        for rows in [first, 63, 64, 65, 2047_usize] {
            let shape = [rows, channels, width];
            let grid = [channels / 128 * rows.div_ceil(64), 1];
            assert_eq!(projection(shape, true), (Entry::Fp8Tma, grid), "{shape:?}");
        }
        for rows in [1, first - 1, 2049] {
            let (entry, _) = projection([rows, channels, width], true);
            assert_ne!(entry, Entry::Fp8Tma, "{rows} {channels} {width}");
        }
        let (unaligned, _) = projection([first, channels, width], false);
        assert_ne!(unaligned, Entry::Fp8Tma);
    }
}

#[test]
fn large_tiles_take_only_the_shapes_that_keep_the_same_bits() {
    for rows in 1..=2049 {
        for ([channels, width], _) in CROSSOVERS.into_iter().chain([([5120, 5120], 0)]) {
            let shape = [rows, channels, width];
            let (entry, grid) = projection(shape, true);
            // The gate and up projections of an FP8 MLP are fused at these row counts.
            let listed = matches!(rows, 512 | 1024 | 2048) && channels != 17_408;
            // No layer has a 5120 x 5120 projection, so none is admitted.
            let admitted = listed && [channels, width] != [5120, 5120];
            assert_eq!(LARGE_SHAPES.contains(&shape), listed, "{shape:?}");
            assert_eq!(entry == Entry::Fp8TmaProducer, admitted, "{shape:?}");
            if admitted {
                assert_eq!(grid, [channels / 256 * (rows / 128), 1]);
            }
            let (unaligned, _) = projection(shape, false);
            assert_ne!(unaligned, Entry::Fp8TmaProducer, "{shape:?}");
        }
    }
    assert_eq!(LARGE_SHAPES.len(), 21);
    assert_eq!(Entry::Fp8TmaProducer.threads(), 288);
    assert_eq!(Entry::Fp8TmaProducer.dynamic_shared_bytes(), 99_392);
}

/// Only the producer tiles read weights through a map of the resident arena, and its box
/// holds a block's 256 channels in two loads.
#[test]
fn tile_entries_name_their_tensor_map_boxes() {
    for &entry in Entry::ALL {
        let boxes = match entry {
            Entry::Fp8Tma => Some([64, 128]),
            Entry::Fp8TmaProducer => Some([128, 256]),
            _ => None,
        };
        assert_eq!(entry.fp8_tma_boxes(), boxes, "{entry:?}");
        assert_eq!(entry.fp8_weight_in_arena(), entry == Entry::Fp8TmaProducer);
    }
}

#[test]
fn other_row_counts_take_the_native_and_exact_entries() {
    for rows in [16, 20, 24] {
        let native = (Entry::Fp8Native, [80, 1]);
        assert_eq!(projection([rows, 5120, 17_408], true), native);
    }
    for (shape, launch) in [
        ([1, 5120, 6144], (Entry::Fp8Exact, [1280, 1])),
        ([3, 5120, 6144], (Entry::Fp8Exact, [1280, 3])),
        ([5, 5120, 6144], (Entry::Fp8Exact4, [1280, 2])),
        ([15, 5120, 6144], (Entry::Fp8Exact4, [1280, 4])),
        ([1, 248_320, 5120], (Entry::Fp8Exact, [62_080, 1])),
        ([5, 17_408, 5120], (Entry::Fp8ExactWide, [1088, 1])),
        ([2048, 17_408, 5120], (Entry::Fp8Native, [272, 64])),
    ] {
        assert_eq!(projection(shape, false), launch, "{shape:?}");
    }
}

#[test]
fn swiglu_tiles_follow_the_row_count() {
    for rows in 0..=2049_usize {
        let expected = match rows {
            9..=192 => Some((Entry::Fp8Swiglu, [272 * rows.div_ceil(64), 1])),
            512 | 1024 | 2048 => Some((Entry::Fp8SwigluProducer, [136 * (rows / 128), 1])),
            193..=2048 => Some((Entry::Fp8SwigluBulk, [136 * rows.div_ceil(128), 1])),
            _ => None,
        };
        assert_eq!(swiglu(rows), expected, "{rows}");
    }
    assert_eq!(Entry::Fp8Swiglu.fp8_swiglu_boxes(), None);
}

/// Each launch covers 16 groups of 128 rows by `channels` once.
#[test]
fn segmented_gdn_blocks_cover_each_plane_once() {
    // One unit is 128 rows by eight channels of the QKV and Z planes, 16,384 in all.
    let mut owners = vec![0_u8; 16 * 16_384 / 8];
    for block in 0..WAVE_BLOCKS {
        let tile = if block < 624 {
            block
        } else {
            block + WAVE_SHARED_TILES
        };
        let start = tile % 16 * 2048 + tile / 16 * 32;
        for owner in &mut owners[start..start + 32] {
            *owner += 1;
        }
        if block < 512 && block % 16 < WAVE_SHARED_TILES {
            owners[block % 16 * 2048 + 9984 / 8 + block / 16] += 1;
        }
    }
    assert!(owners.iter().all(|&count| count == 1));
    assert_eq!(Entry::Fp8TmaWave.threads(), 320);
    assert_eq!(SEGMENTED_ATTENTION_BLOCKS, 14_336 / 256 * 16);
}
