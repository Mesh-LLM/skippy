//! Every read and write of one forward, in launch order. A chunk takes some of these ops,
//! so the lifetimes hold for each kind of chunk.
use super::{COUNT, Live, MAX_ROWS, Slot};
use anyhow::{Context, Result, ensure};

/// Whether the last layer's hidden rows outlive the head.
#[derive(Clone, Copy, Debug)]
pub(super) enum Hidden {
    Transient,
    Kept,
}

pub(super) struct Program {
    pub(super) live: Vec<Option<Live>>,
    step: usize,
    /// Each op's reads and writes.
    #[cfg(test)]
    pub(super) ops: Vec<(Vec<Slot>, Vec<Slot>)>,
}

impl Program {
    fn op(&mut self, reads: &[Slot], writes: &[Slot]) -> Result<()> {
        self.step += 1;
        #[cfg(test)]
        self.ops.push((reads.to_vec(), writes.to_vec()));
        for &slot in reads {
            let live = self.live[slot as usize]
                .as_mut()
                .with_context(|| format!("arena input {slot:?} read before first write"))?;
            live.last = self.step;
        }
        for &slot in writes {
            self.live[slot as usize]
                .get_or_insert(Live {
                    first: self.step,
                    last: self.step,
                })
                .last = self.step;
        }
        Ok(())
    }

    /// Quantize `input`, then project the codes.
    fn fp8(&mut self, input: Slot, output: Slot) -> Result<()> {
        use Slot::*;
        self.op(&[input], &[Codes, Scales])?;
        self.op(&[Codes, Scales], &[output, Raw])
    }

    /// Either MLP format's projection. NVFP4 also writes effective scales.
    fn mlp_projection(&mut self, input: Slot, output: Slot) -> Result<()> {
        use Slot::*;
        self.op(&[input], &[Codes, Scales, Effective])?;
        self.op(&[Codes, Scales], &[output, Raw])
    }
}

pub(super) fn forward(rows: usize, hidden: Hidden) -> Result<Program> {
    use Slot::*;
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "stream rows must be in 1..={MAX_ROWS}"
    );
    let mut p = Program {
        live: vec![None; COUNT],
        step: 0,
        #[cfg(test)]
        ops: Vec::new(),
    };
    p.op(&[], &[Token, RowIds, Embed])?;
    p.op(&[Token], &[Embed])?;
    p.op(&[Embed, RowIds], &[EntryNorm, Raw])?;
    // One layer of each kind, then the MLP that follows either.
    gdn(&mut p)?;
    attention(&mut p)?;
    mlp(&mut p)?;
    p.op(&[Embed, RowIds], &[NormCopy, Norm, Raw])?;
    p.op(&[Norm], &[Codes, Scales])?;
    // The head reads A16 activations from `Norm`, or a short prompt's A8 codes.
    p.op(&[Norm, Codes, Scales], &[Logits, HeadRaw])?;
    p.op(&[Logits], &[GreedyPartials])?;
    p.op(&[GreedyPartials], &[GreedyResult])?;
    // Row IDs are uploaded once and serve every later forward.
    p.op(&[Logits, GreedyResult, RowIds], &[])?;
    if let Hidden::Kept = hidden {
        p.op(&[Embed], &[])?;
    }
    Ok(p)
}

fn gdn(p: &mut Program) -> Result<()> {
    use Slot::*;
    p.op(&[Embed, RowIds], &[NormCopy, Norm, Raw])?;
    // Short chunks fuse the norm with the gates, and one row its projections with the
    // convolution.
    p.op(&[Embed], &[Norm, Beta, G, Decay])?;
    p.op(&[Norm], &[Conv, Z])?;
    p.fp8(Norm, Qkv)?;
    p.fp8(Norm, Z)?;
    p.op(&[Norm], &[A, Raw])?;
    p.op(&[Norm], &[B, Raw])?;
    p.op(&[Qkv], &[NextHistory, Conv, ConvRaw, ConvSilu])?;
    p.op(&[NextHistory], &[])?;
    p.op(&[Conv], &[Q, K])?;
    p.op(&[A, B], &[Beta, G, Decay])?;
    p.op(&[Q, K, Conv, Beta, Decay], &[Recurrent, RecurrentRaw])?;
    p.op(&[Recurrent, Z], &[Gated, Raw, Weighted, Raw2, Raw3])?;
    first_block_output(p)
}

fn attention(p: &mut Program) -> Result<()> {
    use Slot::*;
    p.op(&[Embed, RowIds], &[NormCopy, Norm, Raw])?;
    p.fp8(Norm, QueryProjection)?;
    p.fp8(Norm, KeyProjection)?;
    p.fp8(Norm, ValueProjection)?;
    p.op(
        &[QueryProjection],
        &[QueryRope, QueryNorm, QueryNormRaw, QueryGate],
    )?;
    p.op(&[KeyProjection, QueryGate], &[KeyRope, KeyNorm, KeyNormRaw])?;
    p.op(&[KeyRope, ValueProjection], &[])?;
    p.op(&[QueryRope], &[Attention, AttentionRaw])?;
    p.op(
        &[Attention, QueryGate],
        &[Gated, SigmoidRaw, Sigmoid, AttentionProductRaw],
    )?;
    first_block_output(p)
}

fn first_block_output(p: &mut Program) -> Result<()> {
    use Slot::*;
    p.fp8(Gated, Out)?;
    // The fused projection adds into `PostSum` while both of its inputs are live.
    p.op(&[Gated, Embed], &[PostSum])?;
    p.op(&[Embed, Out, PostSum, RowIds], &[PostSum, PostNorm, Raw])
}

fn mlp(p: &mut Program) -> Result<()> {
    use Slot::*;
    p.mlp_projection(PostNorm, MlpGate)?;
    p.mlp_projection(PostNorm, MlpUp)?;
    // The fused gate and up projections read `PostNorm` while they write the product.
    p.op(
        &[MlpGate, MlpUp, PostNorm],
        &[MlpProduct, Raw, MlpSilu, Raw2],
    )?;
    p.mlp_projection(MlpProduct, MlpDown)?;
    p.op(&[PostSum, MlpDown, MlpProduct], &[Embed])
}
