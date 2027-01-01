//! Separate per-stage tensor residency from bytes streamed during decode.
use super::{
    TopologyPlanningInput, layer_weight_bytes, recurrent_bytes_by_layer, required_layer_bytes,
};
use std::{num::NonZeroU64, ops::Range};

/// How the model uses its input token table. The byte count refers to
/// the tensor in the layer inventory, excluding file headers and padding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenEmbedding {
    InputOnly(NonZeroU64),
    TiedOutput(NonZeroU64),
    SharedWithNextN(NonZeroU64),
}

/// A borrowed request with optional endpoint ownership from the model catalog.
/// A bare request keeps both endpoint charges when ownership is unknown.
#[derive(Clone, Copy, Debug)]
pub struct PlacementInput<'a> {
    pub(super) input: &'a TopologyPlanningInput,
    pub(super) embedding: Option<TokenEmbedding>,
}

impl<'a> From<&'a TopologyPlanningInput> for PlacementInput<'a> {
    fn from(input: &'a TopologyPlanningInput) -> Self {
        input.with_embedding(None)
    }
}

impl TopologyPlanningInput {
    /// Supply the table represented in the split layer weights. The input
    /// and output may be on different devices even within a single stage.
    #[must_use]
    pub fn with_embedding(&self, embedding: Option<TokenEmbedding>) -> PlacementInput<'_> {
        PlacementInput {
            input: self,
            embedding,
        }
    }
}

impl PlacementInput<'_> {
    /// Only a full range owns both endpoints. Keep a tied projection on
    /// the output device, but an input borrowed by NextN on the input device.
    pub(super) fn duplicate(self) -> Option<(usize, u64)> {
        let weights = &self.input.layer_weight_bytes;
        if weights.len() < 2 || weights.len() != self.input.layer_count as usize {
            return None;
        }
        let (index, bytes) = match self.embedding? {
            TokenEmbedding::TiedOutput(bytes) => (0, bytes.get()),
            TokenEmbedding::SharedWithNextN(bytes) => (weights.len() - 1, bytes.get()),
            TokenEmbedding::InputOnly(_) => return None,
        };
        (weights[0] >= bytes && *weights.last()? >= bytes).then_some((index, bytes))
    }

    pub(super) fn weights(self, stages: usize) -> Vec<u64> {
        let mut weights = layer_weight_bytes(self.input);
        if stages == 1
            && let Some((index, bytes)) = self.duplicate()
        {
            weights[index] -= bytes;
        }
        weights
    }

    pub(super) fn decode_weights(self) -> Vec<u64> {
        let mut weights = layer_weight_bytes(self.input);
        if self.input.layer_weight_bytes.len() != weights.len() {
            return weights;
        }
        // With one layer a tied output has no second copy. A scalar
        // lookup size alone cannot prove that another projection exists.
        let lookup = match self.embedding {
            Some(TokenEmbedding::TiedOutput(_)) | None if weights.len() == 1 => 0,
            Some(
                TokenEmbedding::InputOnly(n)
                | TokenEmbedding::SharedWithNextN(n)
                | TokenEmbedding::TiedOutput(n),
            ) => n.get(),
            None => self.input.input_lookup_bytes,
        };
        if lookup <= weights[0] {
            weights[0] -= lookup;
            // A shared NextN input also reads a row on the final stage.
            // Its separate output projection remains fully charged.
            if matches!(self.embedding, Some(TokenEmbedding::SharedWithNextN(_)))
                && let Some((last, bytes)) = self.duplicate()
            {
                weights[last] -= bytes;
            }
        }
        weights
    }

    pub(super) fn restore_residency(self, stages: &mut [super::TopologyStagePlan]) {
        let weights = self.weights(stages.len());
        for stage in stages {
            stage.parameter_bytes =
                super::sum_u64(&weights[stage.layer_start as usize..stage.layer_end as usize]);
        }
    }

    pub(super) fn required(self, context: u32, lanes: usize, stages: usize) -> Option<Vec<u64>> {
        required_layer_bytes(
            &self.weights(stages),
            &recurrent_bytes_by_layer(self.input),
            self.input.kv_bytes_per_token,
            &self.input.kv_bytes_per_token_by_layer,
            self.input.final_layer_kv_bytes_per_token,
            context,
            lanes,
        )
    }

    /// Recheck a proposed nonempty range with the original placement inputs,
    /// including per-layer KV, the last stage's extra cache and endpoint sharing.
    #[must_use]
    pub fn required_stage_bytes(
        self,
        layers: Range<u32>,
        context: u32,
        lanes: usize,
    ) -> Option<u64> {
        if layers.is_empty() || layers.end > self.input.layer_count || context == 0 || lanes == 0 {
            return None;
        }
        super::validate_input(self.input).ok()?;
        let stages = if layers == (0..self.input.layer_count) {
            1
        } else {
            2
        };
        self.required(context, lanes, stages)?
            .get(layers.start as usize..layers.end as usize)?
            .iter()
            .try_fold(0u64, |sum, &cost| sum.checked_add(cost))
    }
}
