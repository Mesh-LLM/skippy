//! Splits a batch between threads. Device work stays on the calling thread.
use super::{Staging, pack_group};
use anyhow::{Result, anyhow};
use std::{num::NonZeroUsize, thread};

const MAX_PARTS: usize = 8;
const STACK_BYTES: usize = 256 * 1024;

enum Conversion {
    Complete,
    RetrySerially,
}

struct Groups<'a> {
    codes: &'a [[u8; 64]],
    scales: &'a [[u8; 4]],
    packed: &'a mut [[u8; 32]],
    steps: &'a mut [[u8; 2]],
}

impl Groups<'_> {
    fn convert(self) -> Result<()> {
        for (i, codes) in self.codes.iter().enumerate() {
            let [a, b, c, d] = self.scales[i];
            let inputs = [u16::from_le_bytes([a, b]), u16::from_le_bytes([c, d])];
            self.steps[i] = pack_group(codes, inputs, &mut self.packed[i])?.to_le_bytes();
        }
        Ok(())
    }
}

impl Staging {
    fn partitions(&mut self, parts: NonZeroUsize) -> impl Iterator<Item = Groups<'_>> {
        let size = Self::GROUPS.div_ceil(parts.get().min(MAX_PARTS));
        self.q8
            .as_chunks::<64>()
            .0
            .chunks(size)
            .zip(self.q8_scales.as_chunks::<4>().0.chunks(size))
            .zip(self.q4.as_chunks_mut::<32>().0.chunks_mut(size))
            .zip(self.q4_scales.as_chunks_mut::<2>().0.chunks_mut(size))
            .map(|(((codes, scales), packed), steps)| Groups {
                codes,
                scales,
                packed,
                steps,
            })
    }

    pub(super) fn convert_groups(&mut self) -> Result<()> {
        let result = thread::scope(|scope| -> Result<Conversion> {
            let mut chunks = self.partitions(self.parallelism);
            let first = chunks
                .next()
                .ok_or_else(|| anyhow!("missing draft MLP groups"))?;
            let mut workers = Vec::with_capacity(chunks.size_hint().0);
            for groups in chunks {
                let worker = thread::Builder::new()
                    .stack_size(STACK_BYTES)
                    .spawn_scoped(scope, move || groups.convert());
                let Ok(worker) = worker else {
                    // The scope joins earlier workers before the serial retry.
                    return Ok(Conversion::RetrySerially);
                };
                workers.push(worker);
            }
            let mut status = first.convert();
            for worker in workers {
                let chunk = worker
                    .join()
                    .map_err(|_| anyhow!("draft MLP worker panicked"))?;
                status = status.and(chunk);
            }
            status?;
            Ok(Conversion::Complete)
        })?;
        match result {
            Conversion::Complete => Ok(()),
            Conversion::RetrySerially => self
                .partitions(NonZeroUsize::MIN)
                .try_for_each(Groups::convert),
        }
    }
}
