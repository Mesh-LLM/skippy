//! How the threads of the packed K6144 projection and addition cover a tile.
#[test]
fn four_vector_reads_cover_every_packed_output_once() {
    for (rows, columns, writers) in [(128, 256, 288), (256, 128, 256)] {
        let vectors = columns / 8;
        let step = writers / vectors;
        let batches = rows / (4 * step);
        let mut seen = vec![false; rows * vectors];
        for tid in 0..writers {
            let mut row = tid / vectors;
            let mut record = |r: usize| {
                let slot = r * vectors + tid % vectors;
                assert!(!std::mem::replace(&mut seen[slot], true));
            };
            for _ in 0..batches {
                for i in 0..4 {
                    record(row + i * step);
                }
                row += 4 * step;
            }
            if rows == 128 {
                record(row);
                record(row + step);
                if row + 2 * step < rows {
                    record(row + 2 * step);
                }
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }
}

#[test]
fn all_nine_warps_drain_the_rounded_tile_exactly_once() {
    let mut stored = vec![false; 128 * 256];
    for thread in 0..288 {
        let (warp, lane) = (thread / 32, thread % 32);
        for row in (warp..128).step_by(9) {
            for i in 0..8 {
                assert!(!std::mem::replace(
                    &mut stored[row * 256 + lane * 8 + i],
                    true
                ));
            }
        }
    }
    assert!(stored.into_iter().all(|x| x));
}

#[test]
fn every_lane_uses_the_scale_of_the_original_mma_pair_and_stores_once() {
    let mut staged = vec![false; 128 * 256];
    let mut stored = vec![false; 128 * 256];
    for thread in 0..256 {
        let (warp, lane) = (thread / 32, thread % 32);
        let token = warp / 4 * 64 + lane / 4;
        let column = warp % 4 * 64 + (lane % 4) * 2;
        for mt in 0..4 {
            for mr in 0..8 {
                for half in 0..2 {
                    let row = token + mt * 16 + half * 8;
                    assert_eq!(row, token + 8 * (2 * mt + half));
                    for i in 0..2 {
                        let col = column + mr * 8 + i;
                        assert!(!std::mem::replace(&mut staged[row * 256 + col], true));
                    }
                }
            }
        }
        for base in (warp..128).step_by(32) {
            for row in [base, base + 8, base + 16, base + 24] {
                for i in 0..8 {
                    assert!(!std::mem::replace(
                        &mut stored[row * 256 + lane * 8 + i],
                        true
                    ));
                }
            }
        }
    }
    assert!(staged.into_iter().chain(stored).all(|x| x));
}
