//! The state transition of one decoded row or five recorded rows, which also normalizes
//! the rows' queries and keys.
use super::resident::layout::{VALUE_HEADS, WIDTH};

/// One block advances 16 columns of one value head's state.
pub(super) const BLOCKS: usize = VALUE_HEADS * (WIDTH / 16);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::entry::Entry;

    #[test]
    fn each_block_owns_its_state_tile() {
        for entry in [Entry::GdnTransitionOne, Entry::GdnTransitionFive] {
            assert_eq!(entry.block(), [128, 1, 1]);
        }
        let mut seen = vec![0_u8; 48 * 128 * 128];
        let mut owners = [0_u8; 16];
        for block in 0..BLOCKS {
            let head = block / 8;
            let tile = block % 8;
            if head % 3 == 0 && tile == 0 {
                owners[head / 3] += 1;
            }
            let mut slots = [None; 512];
            for warp in 0..4 {
                for stripe in 0..4 {
                    for lane in 0..32 {
                        let group = stripe * 8 + lane / 4;
                        let columns = lane % 4;
                        let pos = ((warp * 4 + columns) * 32) + (group ^ (columns * 2));
                        let key = group * 4 + warp;
                        let col = tile * 16 + columns * 4;
                        let offset = (head * 128 + key) * 128 + col;
                        assert!(slots[pos].replace(offset).is_none());
                        for count in &mut seen[offset..offset + 4] {
                            *count += 1;
                        }
                    }
                }
            }
            for warp in 0..4 {
                for lane in 0..32 {
                    for key in 0..4 {
                        let pos = (key * 4 + warp) * 32 + (lane ^ (warp * 2));
                        let offset = (head * 128 + lane * 4 + key) * 128 + tile * 16 + warp * 4;
                        assert_eq!(slots[pos], Some(offset));
                    }
                }
            }
        }
        assert!(seen.iter().all(|v| *v == 1));
        assert_eq!(owners, [1; 16]);
    }
}
