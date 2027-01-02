//! One kernel launch as the enqueue issues it, built once and then either
//! submitted eagerly or written into a captured graph node.
use super::{entry::Entry, resident::Region};
use anyhow::{Result, ensure};
use std::ffi::c_void;

/// The entry, grid and argument values of one launch, in PTX ABI order:
/// pointers, then 32-bit scalars.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Launch {
    pub(super) entry: Entry,
    pub(super) grid: [usize; 3],
    pub(super) ptrs: Vec<u64>,
    pub(super) scalars: Vec<u32>,
}

impl Launch {
    pub(super) fn new(entry: Entry, grid: [usize; 3], ptrs: &[u64], scalars: &[u32]) -> Self {
        Self {
            entry,
            grid,
            ptrs: ptrs.to_vec(),
            scalars: scalars.to_vec(),
        }
    }

    /// One row of `blocks`, over operands whose bytes and alignment are in `spans`.
    pub(super) fn checked<const N: usize>(
        (entry, blocks): (Entry, usize),
        ptrs: [u64; N],
        spans: [(usize, u64); N],
        scalars: &[u32],
    ) -> Result<Self> {
        let operands: [Operand; N] = std::array::from_fn(|i| Operand {
            address: ptrs[i],
            bytes: spans[i].0,
            alignment: spans[i].1,
        });
        check_operands(&operands)?;
        Ok(Self::new(entry, [blocks, 1, 1], &ptrs, scalars))
    }

    /// The argument pointer array a driver launch or node update reads,
    /// pointing into this launch, which must outlive the call that reads it.
    pub(super) fn arguments(&self) -> Vec<*mut c_void> {
        self.ptrs
            .iter()
            .map(|v| std::ptr::from_ref(v).cast_mut().cast())
            .chain(
                self.scalars
                    .iter()
                    .map(|v| std::ptr::from_ref(v).cast_mut().cast()),
            )
            .collect()
    }

    /// Each argument's little-endian bytes in ABI order, for comparison with
    /// the arguments of a captured node.
    pub(super) fn argument_bytes(&self) -> Vec<Vec<u8>> {
        self.ptrs
            .iter()
            .map(|v| v.to_le_bytes().to_vec())
            .chain(self.scalars.iter().map(|v| v.to_le_bytes().to_vec()))
            .collect()
    }
}

/// The bytes a launch reads or writes at one address, and their alignment.
#[derive(Clone, Copy, Debug)]
pub(super) struct Operand {
    pub(super) address: u64,
    pub(super) bytes: usize,
    pub(super) alignment: u64,
}

impl Operand {
    fn region(self) -> Result<Region> {
        Region::new(usize::try_from(self.address)?, self.bytes, usize::MAX)
    }
}

/// Require present, aligned and pairwise disjoint operands.
pub(super) fn check_operands(operands: &[Operand]) -> Result<()> {
    for (index, &operand) in operands.iter().enumerate() {
        ensure!(
            operand.address != 0 && operand.address.is_multiple_of(operand.alignment),
            "unaligned launch operand {index}"
        );
        let region = operand.region()?;
        for other in &operands[..index] {
            region.disjoint(other.region()?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(unsafe_code, reason = "test dereferences launch argument pointers")]
    fn arguments_follow_the_abi_order() {
        let launch = Launch::new(
            Entry::KvAppend,
            [20, 1, 1],
            &[0x10, 0x20, 0x30, 0x40],
            &[5, 4, 256, 2716, 40_960],
        );
        let bytes = launch.argument_bytes();
        assert_eq!(bytes.len(), 9);
        assert_eq!(bytes[0], 0x10_u64.to_le_bytes());
        assert_eq!(bytes[8], 40_960_u32.to_le_bytes());
        let pointers = launch.arguments();
        assert_eq!(pointers.len(), 9);
        // SAFETY: Each pointer addresses a value of `launch` with the size above.
        unsafe {
            assert_eq!(*pointers[3].cast::<u64>(), 0x40);
            assert_eq!(*pointers[7].cast::<u32>(), 2716);
        }
        assert_eq!(launch.entry.parameters(), [4, 5, 0]);
    }

    #[test]
    fn operands_must_be_present_aligned_and_disjoint() {
        let check = |ptrs, spans| Launch::checked((Entry::GreedyTiles, 1), ptrs, spans, &[1]);
        check([16, 32], [(16, 16), (8, 8)]).unwrap();
        for (ptrs, spans) in [
            ([0, 32], [(16, 16), (8, 8)]),
            ([8, 32], [(16, 16), (8, 8)]),
            ([16, 32], [(17, 16), (8, 8)]),
            ([16, 24], [(16, 16), (8, 8)]),
            ([16, u64::MAX - 7], [(16, 16), (16, 8)]),
        ] {
            assert!(check(ptrs, spans).is_err(), "{ptrs:?} {spans:?}");
        }
    }
}
