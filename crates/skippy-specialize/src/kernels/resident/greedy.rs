//! The token that the device selected from one row of logits.
use super::arena::SELECTION_BYTES;
use anyhow::{Context, Result, ensure};

/// Check a selection record: token, status, index of a non-finite logit, winning bits.
pub(in crate::kernels) fn device(
    record: &[u8; SELECTION_BYTES],
    vocabulary: usize,
) -> Result<(u32, u16)> {
    let words = record.as_chunks::<4>().0;
    let [token, status, nonfinite, bits] = std::array::from_fn(|i| u32::from_le_bytes(words[i]));
    ensure!(status <= 1, "invalid GPU greedy status");
    if status == 1 {
        ensure!(
            (nonfinite as usize) < vocabulary,
            "invalid nonfinite GPU position"
        );
        anyhow::bail!("nonfinite logit at {nonfinite}");
    }
    let bits = u16::try_from(bits).context("invalid GPU logit word")?;
    ensure!(
        (token as usize) < vocabulary && nonfinite == u32::MAX && finite(bits),
        "invalid finite GPU selection"
    );
    Ok((token, bits))
}

const fn finite(bits: u16) -> bool {
    bits & 0x7f80 != 0x7f80
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_record_rejects_bad_extent_bits_status_and_nonfinite() {
        let unpack = |words: [u32; 4]| {
            let mut record = [0; 16];
            for (bytes, word) in record.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *bytes = word.to_le_bytes();
            }
            device(&record, 2)
        };
        assert_eq!(unpack([1, 0, u32::MAX, 0x8000]).unwrap(), (1, 0x8000));
        for bad in [
            [0, 1, 1, 0],
            [0, 2, 1, 0],
            [2, 0, u32::MAX, 0],
            [1, 0, 0, 0],
            [1, 0, u32::MAX, 0x7fc0],
            [1, 0, u32::MAX, 0x10000],
        ] {
            assert!(unpack(bad).is_err(), "{bad:?}");
        }
    }
}
