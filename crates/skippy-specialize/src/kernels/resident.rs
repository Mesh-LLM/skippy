//! The engine's memory, request and layout rules, which need no device.
use anyhow::{Context, Result, ensure};

pub(super) mod arena;
pub(super) mod draft;
pub(super) mod greedy;
pub(super) mod layout;
pub(super) mod memory;
pub(super) mod projections;
pub(super) mod request;
pub(super) mod retirement;
pub(super) mod rope;
pub(super) mod speculation;
pub(super) mod state;

/// A byte range that was checked against the allocation it lies in.
#[derive(Clone, Copy, Debug)]
pub(super) struct Region {
    offset: usize,
    bytes: usize,
}

impl Region {
    pub(super) fn new(offset: usize, bytes: usize, capacity: usize) -> Result<Self> {
        let end = offset.checked_add(bytes).context("buffer range overflow")?;
        ensure!(end <= capacity, "range exceeds allocation");
        Ok(Self { offset, bytes })
    }

    pub(super) fn offset(self) -> usize {
        self.offset
    }
    pub(super) fn bytes(self) -> usize {
        self.bytes
    }

    pub(super) fn require_written(self, written: usize) -> Result<()> {
        ensure!(
            written == self.bytes,
            "short or oversized tensor upload: {written} != {}",
            self.bytes
        );
        Ok(())
    }

    pub(super) fn disjoint(self, other: Self) -> Result<()> {
        ensure!(
            self.bytes == 0
                || other.bytes == 0
                || self.offset + self.bytes <= other.offset
                || other.offset + other.bytes <= self.offset,
            "overlapping buffer regions"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_and_overlap_are_checked_before_copy() {
        let first = Region::new(0, 8, 16).unwrap();
        let adjacent = Region::new(8, 8, 16).unwrap();
        assert_eq!((adjacent.offset(), adjacent.bytes()), (8, 8));
        assert!(first.disjoint(adjacent).is_ok());
        assert!(first.disjoint(Region::new(7, 1, 16).unwrap()).is_err());
        assert!(Region::new(9, 8, 16).is_err());
        assert!(Region::new(usize::MAX, 2, usize::MAX).is_err());
    }

    #[test]
    fn a_partly_written_region_is_an_error() {
        let region = Region::new(4, 8, 16).unwrap();
        assert!(region.require_written(8).is_ok());
        assert!(region.require_written(7).is_err());
        assert!(region.require_written(9).is_err());
    }
}
