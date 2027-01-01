//! Wide chunks of the prompt. The draft is one block whose only state is its K/V, and only
//! the last prompt row's output is read, so all other rows need the stem, their keys and
//! their values alone.
use super::{NativeDraft, attention::append_kv, forward::Input, project::Projection};
use crate::kernels::{
    cuda::{
        resident::launch::Enqueue,
        resident_attention::{RowPosition, state::Rope},
    },
    entry::Entry,
    resident::{
        draft::{Plane as P, Q8Launch},
        layout::{HIDDEN, KV_INNER},
    },
};
use anyhow::{Result, ensure};

impl NativeDraft<'_> {
    /// Append the K/V of the uploaded wide tokens at `position`, from the target's rows
    /// before its final norm at `raw`.
    pub(in crate::kernels::cuda) fn enqueue_wide_kv(
        &self,
        e: &Enqueue<'_, '_, '_>,
        rope: &Rope<'_>,
        kv: [u64; 2],
        position: RowPosition,
        raw: u64,
    ) -> Result<()> {
        let planes = &self.wide;
        ensure!(
            (1..=planes.plan.rows).contains(&e.rows),
            "a wide draft chunk takes 1..={} rows",
            planes.plan.rows
        );
        let launch = Q8Launch::wide(e.rows);
        self.stem(e, planes, Input::TargetRaw(raw), launch)?;
        self.project_kv(e, launch)?;
        self.prepare_keys(e, planes, rope.at(position.past, e.rows)?)?;
        append_kv(e, planes, kv, position)
    }

    fn project_kv(&self, e: &Enqueue<'_, '_, '_>, launch: Q8Launch) -> Result<()> {
        let input = self.wide.p(P::InputNorm)?;
        let [keys, values] = [self.wide.p(P::Key)?, self.wide.p(P::Value)?];
        if launch == Q8Launch::Mma {
            return e.run_grid(
                Entry::Q8KvMma,
                [KV_INNER / 32, e.rows.div_ceil(128)],
                &[self.qkv.codes, self.qkv.scales, input, keys, values],
                &[u32::try_from(e.rows)?],
            );
        }
        for (weights, output) in [(self.key, keys), (self.value, values)] {
            Projection {
                row: Entry::Q8KvC4,
                windows: Entry::Q8KvC8,
                weights,
                widths: [HIDDEN, KV_INNER],
            }
            .enqueue(e, launch, [input, output])?;
        }
        Ok(())
    }
}
