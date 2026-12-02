//! The byte size of one L3 segment and one capture slice.
//!
//! One setting drives both the durable segment size and the slice the
//! serving path copies between waiting-command checks, so a checkpoint is cut
//! the same way whether it is written by the resident capture or by the
//! spill worker. Zero is not a meaning here; a slice that cannot hold a byte
//! is rejected where the value enters rather than silently clamped.

use std::num::NonZeroU64;

use anyhow::{Result, bail};

/// The slice size used when no override is supplied.
pub const DEFAULT_L3_SLICE_BYTES: u64 = 8 * 1024 * 1024;

/// Smallest accepted slice. A smaller slice turns a checkpoint into a long
/// chain of tiny copies and multiplies segment metadata.
pub const MIN_L3_SLICE_BYTES: u64 = 64 * 1024;

/// Largest accepted slice. Larger slices are copied without a
/// waiting-command check for longer, which is what this knob trades against.
pub const MAX_L3_SLICE_BYTES: u64 = 64 * 1024 * 1024;

/// The byte size of one L3 segment and one capture slice, in `(1 KiB, 64 MiB]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct L3SliceBytes(NonZeroU64);

impl Default for L3SliceBytes {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl L3SliceBytes {
    pub const DEFAULT: Self = Self(NonZeroU64::new(DEFAULT_L3_SLICE_BYTES).unwrap());

    /// Validate a slice size. `None` keeps the default.
    pub fn new(bytes: u64) -> Result<Self> {
        let Some(bytes) = NonZeroU64::new(bytes) else {
            bail!("L3 slice size must be positive");
        };
        if bytes.get() < MIN_L3_SLICE_BYTES || bytes.get() > MAX_L3_SLICE_BYTES {
            bail!(
                "L3 slice size {bytes} is outside the accepted {MIN_L3_SLICE_BYTES}..={MAX_L3_SLICE_BYTES} byte range"
            );
        }
        Ok(Self(bytes))
    }

    /// Parse an operator-supplied override. An unset or blank value keeps the
    /// default; any other value must validate.
    pub fn parse_override(value: Option<&str>) -> Result<Self> {
        let Some(value) = value.filter(|value| !value.trim().is_empty()) else {
            return Ok(Self::DEFAULT);
        };
        let bytes = value.trim().parse::<u64>().map_err(|error| {
            anyhow::anyhow!("L3 slice size {value:?} is not a byte count: {error}")
        })?;
        Self::new(bytes)
    }

    pub fn get(self) -> u64 {
        self.0.get()
    }

    /// The slice size as a `usize`, for callers that take a plain byte count.
    /// The accepted maximum fits every supported target, so this cannot fail.
    pub fn get_usize(self) -> usize {
        usize::try_from(self.get()).expect("an accepted slice size fits usize")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unset_override_keeps_the_default() {
        assert_eq!(
            L3SliceBytes::parse_override(None).unwrap(),
            L3SliceBytes::DEFAULT
        );
        assert_eq!(
            L3SliceBytes::parse_override(Some("  ")).unwrap(),
            L3SliceBytes::DEFAULT
        );
        assert_eq!(L3SliceBytes::DEFAULT.get(), 8 * 1024 * 1024);
    }

    #[test]
    fn a_sweep_value_round_trips() {
        for mib in [2_u64, 4, 8, 16] {
            let bytes = mib * 1024 * 1024;
            let slice = L3SliceBytes::parse_override(Some(&bytes.to_string())).unwrap();
            assert_eq!(slice.get(), bytes);
            assert_eq!(slice.get_usize() as u64, bytes);
        }
    }

    #[test]
    fn zero_and_out_of_range_values_are_rejected() {
        assert!(L3SliceBytes::new(0).is_err());
        assert!(L3SliceBytes::new(MIN_L3_SLICE_BYTES - 1).is_err());
        assert!(L3SliceBytes::new(MAX_L3_SLICE_BYTES + 1).is_err());
        assert!(L3SliceBytes::parse_override(Some("8MiB")).is_err());
        assert!(L3SliceBytes::parse_override(Some("-1")).is_err());
        assert!(L3SliceBytes::new(MIN_L3_SLICE_BYTES).is_ok());
        assert!(L3SliceBytes::new(MAX_L3_SLICE_BYTES).is_ok());
    }
}
