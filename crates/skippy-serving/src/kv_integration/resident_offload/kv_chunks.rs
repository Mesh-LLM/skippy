//! Collect independently exported token ranges in native K, V and index order.
//!
//! A native range contains complete runs for its own token window. Joining
//! whole window buffers would put V before K for later windows, so assemble the
//! runs on the spill worker, after releasing the serving runtime.

use std::num::NonZeroU64;
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use skippy_runtime::{KV_PAGE_FLAG_V_TRANSPOSED, RuntimeKvPage, RuntimeKvPageDesc};

#[derive(Debug)]
pub(in crate::kv_integration) struct KvCaptureChunks {
    full: RuntimeKvPageDesc,
    tokens_per_step: NonZeroU64,
    bytes_per_token: u64,
    next_token: u64,
    end_token: u64,
    runs: [(u64, u64); 3],
    chunks: Vec<Vec<u8>>,
}

impl KvCaptureChunks {
    pub(super) fn try_new(full: RuntimeKvPageDesc, step_bytes: u64) -> Option<Self> {
        if full.component_count != 0
            || full.token_count == 0
            || full.layer_count == 0
            || full.k_row_bytes == 0
            || !full.payload_bytes.is_multiple_of(full.token_count)
        {
            return None;
        }
        let layers = u64::from(full.layer_count);
        let bytes_per_token = full.payload_bytes / full.token_count;
        let tokens_per_step = NonZeroU64::new(step_bytes.checked_div(bytes_per_token)?)?;
        let key = u64::from(full.k_row_bytes);
        let index = u64::from(full.k_idx_row_bytes);
        let other_bytes = layers.checked_mul(key.checked_add(index)?)?;
        let value_bytes = bytes_per_token.checked_sub(other_bytes)?;
        let (values, stride) = if full.flags & KV_PAGE_FLAG_V_TRANSPOSED == 0 {
            let stride = u64::from(full.v_row_bytes);
            if value_bytes != layers.checked_mul(stride)? {
                return None;
            }
            (layers, stride)
        } else {
            let stride = NonZeroU64::new(u64::from(full.v_element_bytes))?.get();
            if !value_bytes.is_multiple_of(layers.checked_mul(stride)?) {
                return None;
            }
            (value_bytes / stride, stride)
        };

        Some(Self {
            tokens_per_step,
            bytes_per_token,
            next_token: full.token_start,
            end_token: full.token_start.checked_add(full.token_count)?,
            full,
            runs: [(layers, key), (values, stride), (layers, index)],
            chunks: Vec::new(),
        })
    }

    pub(super) fn next_range(&self) -> Option<Range<u64>> {
        (self.next_token < self.end_token).then(|| {
            self.next_token
                ..self
                    .next_token
                    .saturating_add(self.tokens_per_step.get())
                    .min(self.end_token)
        })
    }

    pub(in crate::kv_integration) fn descriptor(&self) -> &RuntimeKvPageDesc {
        &self.full
    }

    pub(super) fn range_bytes(&self, range: &Range<u64>) -> Result<usize> {
        usize::try_from((range.end - range.start) * self.bytes_per_token)
            .context("KV capture slice length exceeds usize")
    }

    pub(super) fn append(&mut self, page: RuntimeKvPage) -> Result<()> {
        let range = self
            .next_range()
            .context("KV capture is already complete")?;
        let expected = self.range_bytes(&range)?;
        let RuntimeKvPage { mut desc, payload } = page;
        ensure!(
            desc.token_start == range.start
                && desc.token_count == range.end - range.start
                && desc.payload_bytes == expected as u64
                && payload.len() == expected,
            "native export does not match the capture slice"
        );
        desc.token_start = self.full.token_start;
        desc.token_count = self.full.token_count;
        desc.payload_bytes = self.full.payload_bytes;
        ensure!(desc == self.full, "native KV layout changed during capture");
        self.chunks.push(payload);
        self.next_token = range.end;
        Ok(())
    }

    pub(in crate::kv_integration) fn assemble(self) -> Result<Vec<u8>> {
        ensure!(self.next_range().is_none(), "KV capture is incomplete");
        if self.chunks.len() == 1 {
            return Ok(self.chunks.into_iter().next().unwrap_or_default());
        }

        // One iterator per window. Interleave one run of each iterator at a
        // time to reconstruct the original full-length native runs.
        let mut windows: Vec<_> = self
            .chunks
            .iter()
            .map(|bytes| {
                let count = u64::try_from(bytes.len())? / self.bytes_per_token;
                Ok((usize::try_from(count)?, bytes.as_slice()))
            })
            .collect::<Result<_>>()?;
        let mut payload = Vec::with_capacity(usize::try_from(self.full.payload_bytes)?);
        for (count, stride) in self.runs {
            let stride = usize::try_from(stride)?;
            if stride == 0 {
                continue;
            }
            for _ in 0..count {
                for (tokens, remaining) in &mut windows {
                    let (run, suffix) = remaining
                        .split_at_checked(*tokens * stride)
                        .context("native KV capture window is truncated")?;
                    payload.extend_from_slice(run);
                    *remaining = suffix;
                }
            }
        }
        ensure!(
            windows.iter().all(|(_, remaining)| remaining.is_empty()),
            "native KV capture has trailing bytes"
        );
        self.full.validate_payload(payload.len())?;
        Ok(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_runtime::KV_PAGE_FLAG_HAS_K_IDX;

    fn descriptor(transposed: bool) -> RuntimeKvPageDesc {
        RuntimeKvPageDesc {
            version: 1,
            codec: 1,
            layer_start: 0,
            layer_end: 1,
            layer_count: 1,
            token_start: 64,
            token_count: 3,
            k_type: 1,
            v_type: 1,
            k_row_bytes: 2,
            v_row_bytes: if transposed { 0 } else { 3 },
            v_element_bytes: u32::from(transposed),
            k_idx_row_bytes: 1,
            payload_bytes: 18,
            flags: KV_PAGE_FLAG_HAS_K_IDX
                | if transposed {
                    KV_PAGE_FLAG_V_TRANSPOSED
                } else {
                    0
                },
            component_count: 0,
            components: Default::default(),
        }
    }

    #[test]
    fn token_windows_reassemble_in_native_order() {
        let first_key = [10, 11, 12, 13];
        let last_key = [14, 15];
        let first_index = [30, 31];
        let last_index = [32];
        for (transposed, first_value, last_value, full_value) in [
            (
                false,
                [20, 21, 22, 23, 24, 25],
                [26, 27, 28],
                [20, 21, 22, 23, 24, 25, 26, 27, 28],
            ),
            (
                true,
                [20, 21, 23, 24, 26, 27],
                [22, 25, 28],
                [20, 21, 22, 23, 24, 25, 26, 27, 28],
            ),
        ] {
            let desc = descriptor(transposed);
            let mut chunks = KvCaptureChunks::try_new(desc.clone(), 12).unwrap();
            assert_eq!(chunks.next_range(), Some(64..66));
            chunks
                .append(RuntimeKvPage {
                    desc: RuntimeKvPageDesc {
                        token_count: 2,
                        payload_bytes: 12,
                        ..desc.clone()
                    },
                    payload: [&first_key[..], &first_value, &first_index].concat(),
                })
                .unwrap();
            assert_eq!(chunks.next_range(), Some(66..67));
            chunks
                .append(RuntimeKvPage {
                    desc: RuntimeKvPageDesc {
                        token_start: 66,
                        token_count: 1,
                        payload_bytes: 6,
                        ..desc
                    },
                    payload: [&last_key[..], &last_value, &last_index].concat(),
                })
                .unwrap();
            assert_eq!(
                chunks.assemble().unwrap(),
                [
                    &first_key[..],
                    &last_key,
                    &full_value,
                    &first_index,
                    &last_index
                ]
                .concat()
            );
        }
    }

    #[test]
    fn token_windows_reject_a_wrong_layout_and_unfinished_capture() {
        let desc = descriptor(false);
        let mut chunks = KvCaptureChunks::try_new(desc.clone(), 12).unwrap();
        let bad = RuntimeKvPage {
            desc: RuntimeKvPageDesc {
                token_count: 2,
                payload_bytes: 12,
                // A raw KV page with a different value type cannot be mixed
                // with the descriptor used to size the complete checkpoint.
                v_type: desc.v_type + 1,
                ..desc
            },
            payload: vec![0; 12],
        };
        assert!(chunks.append(bad).is_err());
        assert_eq!(chunks.next_range(), Some(64..66));
        assert!(chunks.assemble().is_err());
    }
}
