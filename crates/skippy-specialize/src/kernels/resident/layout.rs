//! The model's shape, and the target tensors with their places in the weights arena.
use super::Region;
use crate::artifact::schema::{DType, Object, ObjectKind, align_up};
use anyhow::{Context, Result, ensure};

pub(crate) const HIDDEN: usize = 5120;
pub(crate) use crate::packages::qwen3_8_27b::VOCABULARY_SIZE as VOCAB;
pub(crate) const KEY_HEADS: usize = 16;
pub(crate) const VALUE_HEADS: usize = 48;
pub(crate) const WIDTH: usize = 128;
pub(crate) const QKV: usize = (2 * KEY_HEADS + VALUE_HEADS) * WIDTH;
pub(crate) const INNER: usize = VALUE_HEADS * WIDTH;
pub(crate) const QUERY_HEADS: usize = 24;
pub(crate) const KV_HEADS: usize = 4;
pub(crate) const ATTN_WIDTH: usize = 256;
pub(crate) const QUERY_INNER: usize = QUERY_HEADS * ATTN_WIDTH;
pub(crate) const KV_INNER: usize = KV_HEADS * ATTN_WIDTH;
pub(crate) const INTERMEDIATE: usize = 17408;
pub(crate) const LAYERS: usize = 64;
pub(crate) const NVFP4_LAYERS: usize = 56;
pub(crate) const EPSILON: f32 = 1e-6;

#[derive(Clone, Copy)]
pub(crate) enum Layer {
    Gdn,
    Attention,
}

impl Layer {
    pub(crate) const fn at(index: usize) -> Self {
        if index % 4 == 3 {
            Self::Attention
        } else {
            Self::Gdn
        }
    }
}

const PREFIX: &str = "tensors/model.language_model.";

macro_rules! inventory {
    ($($scope:ident $key:ident: $name:literal, $dtype:ident, $word:literal, [$($dim:expr),+];)+) => {
        #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
        pub(crate) enum Tensor { $($key,)+ }
        impl Tensor {
            pub(crate) const ALL: &[Self] = &[$(Self::$key,)+];
            fn spec(self, layer: Option<usize>) -> Option<(String, DType, usize, &'static [usize])> {
                let (scope, suffix, dtype, word, shape): (_, _, _, _, &'static [usize]) = match self {
                    $(Self::$key => (Scope::$scope, $name, DType::$dtype, $word, &[$($dim),+]),)+
                };
                let name = match (scope, layer) {
                    (Scope::Global, None) => format!("{PREFIX}{suffix}"),
                    (Scope::Head, None) => format!("tensors/{suffix}"),
                    (Scope::Block, Some(i)) => format!("{PREFIX}layers.{i}.{suffix}"),
                    (Scope::Gdn, Some(i)) if matches!(Layer::at(i), Layer::Gdn) =>
                        format!("{PREFIX}layers.{i}.{suffix}"),
                    (Scope::Attention, Some(i)) if matches!(Layer::at(i), Layer::Attention) =>
                        format!("{PREFIX}layers.{i}.{suffix}"),
                    (Scope::Nvfp4, Some(i)) if i < NVFP4_LAYERS =>
                        format!("{PREFIX}layers.{i}.{suffix}"),
                    (Scope::Fp8, Some(i)) if i >= NVFP4_LAYERS =>
                        format!("{PREFIX}layers.{i}.{suffix}"),
                    _ => return None,
                };
                Some((name, dtype, word, shape))
            }
        }
    };
}

enum Scope {
    Global,
    Block,
    Gdn,
    Attention,
    Nvfp4,
    Fp8,
    Head,
}

inventory! {
    Global Embed: "embed_tokens.weight", Fp8E4m3, 1, [VOCAB, HIDDEN];
    Global EmbedScale: "embed_tokens.weight_scale", Bf16, 2, [VOCAB, 1];
    Global FinalNorm: "norm.weight", Bf16, 2, [HIDDEN];
    Head Head: "lm_head.weight", Fp8E4m3, 1, [VOCAB, HIDDEN];
    Head HeadScale: "lm_head.weight_scale", Bf16, 2, [VOCAB, 1];
    Block Norm: "input_layernorm.weight", Bf16, 2, [HIDDEN];
    Gdn Qkv: "linear_attn.in_proj_qkv.weight", Fp8E4m3, 1, [QKV, HIDDEN];
    Gdn QkvScale: "linear_attn.in_proj_qkv.weight_scale", Bf16, 2, [QKV, 1];
    Gdn Z: "linear_attn.in_proj_z.weight", Fp8E4m3, 1, [INNER, HIDDEN];
    Gdn ZScale: "linear_attn.in_proj_z.weight_scale", Bf16, 2, [INNER, 1];
    Gdn A: "linear_attn.in_proj_a.weight", Bf16, 2, [VALUE_HEADS, HIDDEN];
    Gdn B: "linear_attn.in_proj_b.weight", Bf16, 2, [VALUE_HEADS, HIDDEN];
    Gdn Conv: "linear_attn.conv1d.weight", Bf16, 2, [4, QKV];
    Gdn ALog: "linear_attn.A_log", F32, 4, [VALUE_HEADS];
    Gdn DtBias: "linear_attn.dt_bias", F32, 4, [VALUE_HEADS];
    Gdn GatedNorm: "linear_attn.norm.weight", Bf16, 2, [WIDTH];
    Gdn GdnOut: "linear_attn.out_proj.weight", Fp8E4m3, 1, [HIDDEN, INNER];
    Gdn GdnOutScale: "linear_attn.out_proj.weight_scale", Bf16, 2, [HIDDEN, 1];
    Attention Out: "self_attn.o_proj.weight", Fp8E4m3, 1, [HIDDEN, QUERY_INNER];
    Attention OutScale: "self_attn.o_proj.weight_scale", Bf16, 2, [HIDDEN, 1];
    Block PostNorm: "post_attention_layernorm.weight", Bf16, 2, [HIDDEN];
    Nvfp4 Gate: "mlp.gate_proj.weight_packed", U8, 1, [INTERMEDIATE, HIDDEN / 2];
    Nvfp4 GateScale: "mlp.gate_proj.weight_scale", Fp8E4m3, 1, [INTERMEDIATE, HIDDEN / 16];
    Nvfp4 GateInput: "mlp.gate_proj.input_global_scale", F32, 4, [1];
    Nvfp4 GateWeight: "mlp.gate_proj.weight_global_scale", F32, 4, [1];
    Nvfp4 Up: "mlp.up_proj.weight_packed", U8, 1, [INTERMEDIATE, HIDDEN / 2];
    Nvfp4 UpScale: "mlp.up_proj.weight_scale", Fp8E4m3, 1, [INTERMEDIATE, HIDDEN / 16];
    Nvfp4 UpInput: "mlp.up_proj.input_global_scale", F32, 4, [1];
    Nvfp4 UpWeight: "mlp.up_proj.weight_global_scale", F32, 4, [1];
    Nvfp4 Down: "mlp.down_proj.weight_packed", U8, 1, [HIDDEN, INTERMEDIATE / 2];
    Nvfp4 DownScale: "mlp.down_proj.weight_scale", Fp8E4m3, 1, [HIDDEN, INTERMEDIATE / 16];
    Nvfp4 DownInput: "mlp.down_proj.input_global_scale", F32, 4, [1];
    Nvfp4 DownWeight: "mlp.down_proj.weight_global_scale", F32, 4, [1];
    Fp8 Fp8Gate: "mlp.gate_proj.weight", Fp8E4m3, 1, [INTERMEDIATE, HIDDEN];
    Fp8 Fp8GateScale: "mlp.gate_proj.weight_scale", Bf16, 2, [INTERMEDIATE, 1];
    Fp8 Fp8Up: "mlp.up_proj.weight", Fp8E4m3, 1, [INTERMEDIATE, HIDDEN];
    Fp8 Fp8UpScale: "mlp.up_proj.weight_scale", Bf16, 2, [INTERMEDIATE, 1];
    Fp8 Fp8Down: "mlp.down_proj.weight", Fp8E4m3, 1, [HIDDEN, INTERMEDIATE];
    Fp8 Fp8DownScale: "mlp.down_proj.weight_scale", Bf16, 2, [HIDDEN, 1];
    Attention QProj: "self_attn.q_proj.weight", Fp8E4m3, 1, [2 * QUERY_INNER, HIDDEN];
    Attention QScale: "self_attn.q_proj.weight_scale", Bf16, 2, [2 * QUERY_INNER, 1];
    Attention KProj: "self_attn.k_proj.weight", Fp8E4m3, 1, [KV_INNER, HIDDEN];
    Attention KScale: "self_attn.k_proj.weight_scale", Bf16, 2, [KV_INNER, 1];
    Attention VProj: "self_attn.v_proj.weight", Fp8E4m3, 1, [KV_INNER, HIDDEN];
    Attention VScale: "self_attn.v_proj.weight_scale", Bf16, 2, [KV_INNER, 1];
    Attention QNorm: "self_attn.q_norm.weight", Bf16, 2, [ATTN_WIDTH];
    Attention KNorm: "self_attn.k_norm.weight", Bf16, 2, [ATTN_WIDTH];
}

#[derive(Default)]
pub(crate) struct Layout(usize);
impl Layout {
    pub(crate) fn place(&mut self, bytes: usize) -> Result<Region> {
        ensure!(bytes != 0, "cannot place an empty tensor");
        let offset = usize::try_from(align_up(u64::try_from(self.0)?)?)?;
        let region = Region::new(offset, bytes, usize::MAX)?;
        self.0 = offset + bytes;
        Ok(region)
    }
    pub(crate) fn bytes(&self) -> usize {
        self.0
    }
}

#[derive(Debug)]
pub(crate) struct WeightsLayout {
    pub(crate) bytes: usize,
    pub(crate) objects: Vec<BoundObject>,
}

#[derive(Debug)]
pub(crate) struct BoundObject {
    pub(crate) layer: Option<usize>,
    pub(crate) tensor: Tensor,
    pub(crate) name: String,
    pub(crate) region: Region,
}

mod fp8_maps;

#[cfg(test)]
#[path = "layout/fp8_map_tests.rs"]
mod fp8_map_tests;

impl WeightsLayout {
    pub(crate) fn model(objects: &[Object]) -> Result<Self> {
        let mut arena = Layout::default();
        let mut bound = Vec::new();
        let specs = std::iter::once(None)
            .chain((0..LAYERS).map(Some))
            .flat_map(|layer| {
                Tensor::ALL
                    .iter()
                    .filter_map(move |&tensor| tensor.spec(layer).map(|spec| (layer, tensor, spec)))
            });
        for (layer, tensor, (name, dtype, word, shape)) in specs {
            let index = objects
                .binary_search_by(|object| object.name.cmp(&name))
                .ok()
                .with_context(|| format!("missing resident tensor {name}"))?;
            let object = &objects[index];
            let bytes = word * shape.iter().product::<usize>();
            ensure!(
                object.kind == ObjectKind::Tensor
                    && object.dtype == dtype
                    && object.layout == "safetensors-row-major-v1"
                    && object
                        .shape
                        .iter()
                        .copied()
                        .eq(shape.iter().map(|&d| d as u64))
                    && object.length == bytes as u64,
                "bad native dtype, shape or extent for {name}"
            );
            bound.push(BoundObject {
                layer,
                tensor,
                name,
                region: arena.place(bytes)?,
            });
        }
        Ok(Self {
            bytes: arena.bytes(),
            objects: bound,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn objects() -> Vec<Object> {
        let mut objects: Vec<_> = std::iter::once(None)
            .chain((0..LAYERS).map(Some))
            .flat_map(|layer| {
                Tensor::ALL
                    .iter()
                    .filter_map(move |tensor| tensor.spec(layer))
            })
            .map(|(name, dtype, word, shape)| Object {
                name,
                kind: ObjectKind::Tensor,
                dtype,
                shape: shape.iter().map(|&d| d as u64).collect(),
                layout: "safetensors-row-major-v1".into(),
                offset: 0,
                length: (word * shape.iter().product::<usize>()) as u64,
                sha256: String::new(),
            })
            .collect();
        objects.sort_by(|a, b| a.name.cmp(&b.name));
        objects
    }

    pub(super) fn model() -> WeightsLayout {
        WeightsLayout::model(&objects()).unwrap()
    }

    #[test]
    fn layers_change_their_block_every_fourth_and_their_mlp_format_at_56() {
        let layout = model();
        assert_eq!(layout.objects.len(), 1589);
        let find = |layer, tensor| {
            layout
                .objects
                .iter()
                .find(|item| item.layer == layer && item.tensor == tensor)
        };
        assert_eq!(
            find(None, Tensor::Head).unwrap().name,
            "tensors/lm_head.weight"
        );
        for (layer, present, absent) in [
            (55, Tensor::Gate, Tensor::Fp8Gate),
            (56, Tensor::Fp8Gate, Tensor::Gate),
            (62, Tensor::Conv, Tensor::QProj),
            (63, Tensor::QProj, Tensor::Conv),
        ] {
            assert!(find(Some(layer), present).is_some());
            assert!(find(Some(layer), absent).is_none());
        }
        assert_eq!(KEY_HEADS * WIDTH * 2 + INNER, QKV);
    }

    #[test]
    fn tensors_are_placed_one_after_another() {
        let layout = model();
        for pair in layout.objects.windows(2) {
            let [before, after] = [pair[0].region, pair[1].region];
            assert!(before.offset() + before.bytes() <= after.offset());
        }
        let last = layout.objects.last().unwrap().region;
        assert_eq!(layout.bytes, last.offset() + last.bytes());
    }

    #[test]
    fn missing_and_changed_tensors_are_rejected() {
        let changed = |edit: fn(&mut Vec<Object>, usize)| {
            let mut objects = objects();
            let index = objects
                .iter()
                .position(|o| o.name.ends_with("layers.0.linear_attn.A_log"))
                .unwrap();
            edit(&mut objects, index);
            WeightsLayout::model(&objects).unwrap_err().to_string()
        };
        assert!(changed(|objects, i| drop(objects.remove(i))).contains("missing"));
        assert!(changed(|objects, i| objects[i].dtype = DType::Bf16).contains("dtype"));
        assert!(changed(|objects, i| objects[i].shape.push(1)).contains("shape"));
        assert!(changed(|objects, i| objects[i].length -= 4).contains("extent"));
    }
}
