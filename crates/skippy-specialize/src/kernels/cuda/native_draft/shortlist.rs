//! The target head's scores of a shortlist, for the draft's last hidden row. The planes are
//! those of the proposal head, whose selection the host has read by then.
use super::{NativeDraft, Plane, Region};
use crate::kernels::{
    cuda::resident::launch::Enqueue, entry::Entry, proposals::rescore::Shortlist,
    resident::layout::Tensor,
};
use anyhow::Result;

impl NativeDraft<'_> {
    pub(in crate::kernels::cuda) fn upload_shortlist(&self, shortlist: &Shortlist) -> Result<()> {
        let scores = self.narrow.plan.region(Plane::Logits)?;
        Region::new(0, shortlist.ids().len() * 2, scores.bytes())?;
        self.narrow.upload(Plane::HeadRaw, shortlist.ids())
    }

    pub(in crate::kernels::cuda) fn score_shortlist(
        &self,
        e: &Enqueue<'_, '_, '_>,
        shortlist: &Shortlist,
    ) -> Result<()> {
        let rows = shortlist.ids().len();
        e.run(
            Entry::DraftShortlistA16,
            rows.div_ceil(2),
            &[
                self.narrow.p(Plane::Cache)?,
                e.w(Tensor::Head)?,
                e.w(Tensor::HeadScale)?,
                self.narrow.p(Plane::HeadRaw)?,
                self.narrow.p(Plane::Logits)?,
            ],
            &[u32::try_from(rows)?],
        )
    }

    /// The BF16 score of each token, after the launch drained.
    pub(in crate::kernels::cuda) fn shortlist_scores(
        &self,
        shortlist: &Shortlist,
    ) -> Result<Vec<u16>> {
        let mut bytes = vec![0; shortlist.ids().len() * 2];
        self.narrow.download(Plane::Logits, &mut bytes)?;
        let (words, _) = bytes.as_chunks::<2>();
        Ok(words.iter().copied().map(u16::from_le_bytes).collect())
    }
}
