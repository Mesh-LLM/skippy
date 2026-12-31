//! The kernels of the engine's PTX image: symbol, threads per block and parameters of each,
//! and the launch bounds the image is assembled with.
use anyhow::{Context, Result, ensure};

/// How one entry is launched. Its parameters are pointers, then 32-bit scalars, then
/// trailing 64-bit values.
struct Spec {
    symbol: &'static str,
    threads: u32,
    parameters: [usize; 3],
}

macro_rules! entries {
    ($($(#[$doc:meta])* $variant:ident: $symbol:literal, $threads:literal, $parameters:expr;)+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum Entry { $($(#[$doc])* $variant,)+ }

        impl Entry {
            pub(super) const ALL: &[Self] = &[$(Self::$variant,)+];

            const fn spec(self) -> Spec {
                match self {
                    $(Self::$variant => Spec {
                        symbol: $symbol,
                        threads: $threads,
                        parameters: $parameters,
                    },)+
                }
            }
        }
    };
}

entries! {
    Embed: "fp8_embedding_gather", 256, [4, 1, 0];
    EmbedNorm: "embedding_norm_bf16", 256, [6, 2, 0];
    DecodeNormShort: "width5120_step_norm", 256, [6, 2, 0];
    LayerNormPromptPairs: "layer_norm_prompt_pairs", 128, [3, 2, 0];
    ResidualNormPromptPairs: "residual_norm_prompt_pairs", 128, [5, 2, 0];
    ResidualAdd: "residual_add_bf16", 256, [3, 1, 0];
    Silu: "mlp_silu_product", 256, [6, 1, 0];
    SiluTableFill: "silu_table_fill", 256, [1, 0, 0];

    NormGatingNinfer: "gdn_norm_gating_ninfer", 512, [10, 3, 0];
    GdnAbTensor: "gdn_ab_tensor", 512, [10, 2, 0];
    /// Projections and convolution of one prompt row.
    ConvDecode: "fp8_a16_gdn_conv_decode", 256, [9, 3, 0];
    /// Projections and convolution of one decoded row.
    ConvDecodeWarp4: "warp4_fp8_a16_gdn_conv_decode_ninfer_silu_loads_first", 128, [9, 3, 0];
    ConvTemporal: "causal_conv4_temporal8", 256, [6, 2, 0];
    Conv: "causal_conv4_bf16", 256, [7, 2, 0];
    GdnCanonicalConv: "gdn_canonical_conv", 64, [8, 2, 0];
    Qk: "gdn_qk_norm", 256, [3, 4, 0];
    QkRows: "gdn_qk_norm_rows", 256, [3, 4, 0];
    Chunk16Prepare: "gdn_chunk16_prepare", 256, [4, 1, 0];
    Chunk16Recurrence: "gdn_chunk16_recurrence", 160, [4, 1, 0];
    RecurrentNinfer: "gdn_recurrent_ninfer", 128, [8, 4, 0];
    RecurrentNinferRecord: "gdn_recurrent_ninfer_record", 128, [8, 4, 2];
    GdnTransitionOne: "gdn_transition_one", 128, [8, 1, 0];
    GdnTransitionFive: "gdn_transition_five", 128, [10, 1, 0];
    FoldBatchedFma: "gdn_fold_batched_fma", 128, [1, 5, 0];
    GatedNormNinfer: "gdn_gated_rms_norm_ninfer", 128, [4, 2, 0];
    GatedNormPrompt: "gdn_gated_rms_norm_prompt", 256, [5, 2, 0];

    Fp8Quant: "fp8_quantize_bf16", 256, [3, 1, 0];
    Fp8QuantRows: "fp8_quantize_bf16_rows", 256, [3, 1, 0];
    Fp8QuantRowsCorrected: "fp8_quantize_bf16_rows_corrected", 256, [3, 1, 0];
    Fp8Exact: "fp8_linear_exact", 128, [6, 3, 0];
    Fp8Exact4: "fp8_linear_exact4", 128, [6, 3, 0];
    Fp8ExactWide: "fp8_verify_exact", 32, [6, 3, 0];
    Fp8Native: "fp8_prefill_native", 128, [6, 3, 0];
    Fp8Tma: "fp8_a8_prefill_tma_mxf8", 256, [6, 3, 0];
    Fp8TmaProducer: "fp8_a8_tma_producer", 288, [6, 3, 0];
    Fp8TmaWave: "fp8_a8_tma_wave", 320, [9, 1, 0];
    Fp8TmaQkv: "fp8_a8_tma_qkv", 288, [11, 0, 0];
    Fp8TmaPackedAddK6144: "fp8_a8_tma_packed_add_k6144", 288, [6, 3, 0];
    Fp8Swiglu: "fp8_a8_swiglu_prefill_mxf8", 256, [7, 3, 0];
    Fp8SwigluBulk: "fp8_a8_swiglu_prefill_tma_t128r256", 256, [7, 3, 0];
    Fp8SwigluProducer: "fp8_a8_swiglu_producer", 288, [7, 3, 0];
    Fp8A16: "fp8_a16_decode", 256, [5, 2, 0];
    Fp8A16AddK6144: "fp8_a16_linear_add_decode_k6144", 256, [5, 2, 0];
    Fp8A16AddK17408: "fp8_a16_linear_add_decode_k17408", 256, [5, 2, 0];
    Fp8DecodeGateUp: "fp8_a16_decode_gate_up", 256, [8, 0, 0];
    Fp8DecodeAttention: "fp8_a16_decode_attention", 256, [11, 0, 0];

    Nvfp4QuantPacked: "nvfp4_quantize_ninfer_packed", 256, [4, 3, 0];
    Nvfp4Exact: "nvfp4_decode_exact", 128, [6, 4, 0];
    Nvfp4Linear: "nvfp4_linear", 32, [6, 4, 0];
    Nvfp4GateUpLut: "nvfp4_a4_swiglu_prefill_tma_lut", 256, [7, 4, 7];
    Nvfp4GateUpProductTable: "nvfp4_a4_swiglu_product_table", 384, [7, 5, 7];
    Nvfp4DownTma: "nvfp4_a4_linear_add_prefill_tma_ldm", 256, [6, 4, 4];
    Nvfp4DownPacked: "nvfp4_a4_down_packed", 256, [6, 4, 4];
    Nvfp4DownA16: "nvfp4_a16_linear_add_decode_k17408", 256, [5, 2, 0];
    Nvfp4A16SwigluLoadsFirst: "nvfp4_swiglu_a16_act_ninfer_silu_loads_first", 256, [6, 4, 0];

    /// Projections of up to five recorded rows.
    Fp8RowsA16: "fp8_a16_rows5", 256, [5, 3, 0];
    Fp8RowsAddK6144: "fp8_a16_add_rows5_k6144", 256, [5, 3, 0];
    Fp8RowsAddK17408: "fp8_a16_add_rows5_k17408", 256, [5, 3, 0];
    Nvfp4RowsGateUp: "nvfp4_swiglu_a16_rows5_k5120", 256, [6, 4, 0];
    Nvfp4RowsDown: "nvfp4_a16_linear_add_rows5_k17408", 256, [5, 3, 0];
    /// Projections of exactly five recorded rows.
    Fp8FiveAddK6144: "verify_fp8_a16_add_rows5_k6144_fixed", 256, [5, 3, 0];
    Fp8FiveAddK17408: "verify_fp8_a16_add_rows5_k17408_fixed", 256, [5, 3, 0];
    Nvfp4FiveGateUp: "verify_warp_scale_codes_rows5", 128, [6, 4, 0];
    Nvfp4FiveDown: "verify_nvfp4_a16_linear_add_rows5_k17408_fixed", 256, [5, 3, 0];
    Fp8FiveMlp: "verify_swiglu_fp8_rows5_lut", 256, [12, 1, 0];
    Fp8FiveGdn: "fp8_warp4_rows5_gdn_z_lead", 128, [8, 0, 0];
    Fp8FiveAttention: "fp8_interleaved_rows5_attention", 256, [11, 0, 0];

    AttentionPrepare: "attention_qk_prepare", 256, [8, 6, 0];
    AttentionPreparePrompt: "attention_qk_prepare_prompt", 256, [6, 4, 0];
    KvAppend: "attention_kv_append", 256, [4, 5, 0];
    KvAppendPanel: "attention_kv_append_panel", 256, [5, 3, 0];
    CausalAttention: "causal_attention_bf16", 256, [5, 7, 0];
    PromptBf16: "attention_prompt_bf16", 128, [5, 4, 0];
    PromptPanel: "attention_prompt_panel", 128, [5, 4, 0];
    PromptPanelBalanced: "attention_prompt_panel_balanced", 128, [5, 4, 0];
    AttentionGate: "attention_gate_bf16", 256, [6, 1, 0];
    AttentionGatePrompt: "attention_gate_prompt", 256, [3, 1, 0];
    AttentionDecodeV2: "attention_split_fine_bf16_v2", 192, [4, 8, 0];
    AttentionReuse: "attention_split_reuse", 192, [4, 8, 0];
    AttentionVerify: "attention_split_verify_write_transpose", 192, [4, 8, 0];
    AttentionReduceScan: "attention_split_reduce_scan", 256, [3, 2, 0];
    AttentionSplitMma: "attention_split_fine_bf16_mma", 128, [4, 8, 0];
    AttentionMergeNatural: "fp8_kv_verify_v2_merge", 256, [3, 2, 0];

    GreedyTiles: "greedy_bf16_tiles", 128, [2, 1, 0];
    GreedyFinish: "greedy_bf16_finish", 128, [2, 1, 0];
    GreedyRowsTiles: "verify_greedy_tiles", 128, [2, 1, 0];
    GreedyRowsFinish: "verify_greedy_finish", 128, [2, 1, 0];

    /// Draft Q8 projections of one row (`C4`) or of five-row windows (`C8`).
    Q8QkvC4: "native_mtp_q8_projection_qkv_c4", 256, [4, 1, 0];
    Q8QkvC8: "native_mtp_q8_projection_qkv_c8", 128, [4, 1, 0];
    Q8KvC4: "native_mtp_q8_projection_kv_c4", 256, [4, 1, 0];
    Q8KvC8: "native_mtp_q8_projection_kv_c8", 128, [4, 1, 0];
    Q8MlpC4: "native_mtp_q8_projection_mlp_c4", 128, [4, 1, 0];
    Q8MlpC8: "native_mtp_q8_projection_mlp_c8", 128, [4, 1, 0];
    Q8OutC4: "native_mtp_q8_projection_attention_output_c4", 256, [4, 1, 0];
    Q8OutC8: "native_mtp_q8_projection_attention_output_c8", 256, [4, 1, 0];
    Q8DownC4: "native_mtp_q8_projection_mlp_down_c4", 256, [4, 1, 0];
    Q8DownC8: "native_mtp_q8_projection_mlp_down_c8", 256, [4, 1, 0];
    Q8FcC4: "native_mtp_q8_sliced_k_fc_c4", 256, [4, 1, 0];
    Q8FcC8: "native_mtp_q8_sliced_k_fc_c8", 256, [4, 1, 0];
    Q8FcMma: "native_mtp_q8_fc_mma", 256, [4, 1, 0];
    Q8KvMma: "native_mtp_q8_kv_mma", 256, [5, 1, 0];
    Q4Head: "native_mtp_q4_head_gemv", 128, [5, 4, 0];
    MtpGate: "native_mtp_attention_gate", 256, [3, 1, 0];
    MtpSiluPaired: "native_mtp_silu_mul_paired", 256, [2, 2, 0];
    MtpGather: "native_mtp_gather_columns", 256, [2, 6, 0];
    MtpConcat: "native_mtp_concat_rows", 256, [3, 2, 0];
    MtpNorm: "mtp_embedding_norm_wide", 256, [6, 2, 0];
    MtpResidualNorm: "mtp_residual_norm_wide", 256, [6, 2, 0];
    DraftShortlistA16: "native_mtp_shortlist_a16", 32, [5, 1, 0];
}

impl Entry {
    pub(super) const fn name(self) -> &'static str {
        self.spec().symbol
    }

    pub(super) const fn threads(self) -> u32 {
        self.spec().threads
    }

    /// Counts of the pointers, scalars and trailing 64-bit values, in ABI order.
    pub(super) const fn parameters(self) -> [usize; 3] {
        self.spec().parameters
    }

    /// Bytes of each parameter, in ABI order.
    pub(super) fn parameter_sizes(self) -> impl Iterator<Item = usize> {
        let [pointers, scalars, trailing] = self.parameters();
        let repeat = std::iter::repeat_n::<usize>;
        repeat(8, pointers)
            .chain(repeat(4, scalars))
            .chain(repeat(8, trailing))
    }

    pub(super) const fn block(self) -> [u32; 3] {
        match self {
            Self::RecurrentNinfer | Self::RecurrentNinferRecord => [32, 4, 1],
            _ => [self.threads(), 1, 1],
        }
    }

    /// Dynamic shared bytes every launch passes; the driver raises the limit at bind.
    pub(super) const fn dynamic_shared_bytes(self) -> u32 {
        match self {
            // Q, K and V tiles: three swizzled [64, 256] two-byte tiles.
            Self::PromptBf16 | Self::PromptPanel | Self::PromptPanelBalanced => 3 * 64 * 256 * 2,
            // Three [64 + 128, 128] byte stages, six mbarriers and 1,024 of alignment slack.
            Self::Fp8Tma => 1024 + 3 * 192 * 128 + 64,
            // Two [128 + 256, 128] byte stages, four mbarriers and 1,024 of alignment slack.
            Self::Fp8SwigluBulk
            | Self::Fp8SwigluProducer
            | Self::Fp8TmaProducer
            | Self::Fp8TmaWave
            | Self::Fp8TmaQkv
            | Self::Fp8TmaPackedAddK6144 => 1024 + 2 * 384 * 128 + 64,
            Self::Nvfp4GateUpLut => 91_200,
            Self::Nvfp4DownTma | Self::Nvfp4DownPacked | Self::Nvfp4GateUpProductTable => 87_104,
            _ => 0,
        }
    }

    /// The directives that fix this entry's block, which its launches never exceed.
    fn launch_bounds(self) -> String {
        let [x, y, z] = self.block();
        let threads = format!(".maxntid {x}, {y}, {z}");
        // The warp group register exchange needs a known entry allocation.
        // Without the second launch bound ptxas C7508 disables setmaxnreg.
        if self == Self::Nvfp4GateUpProductTable {
            format!("{threads}\n.minnctapersm 1")
        } else {
            threads
        }
    }
}

/// Add the launch bounds of `entry` to its declaration in `ptx`.
pub(super) fn bound(ptx: &mut String, entry: Entry) -> Result<()> {
    let name = entry.name();
    // The input is the Rust compiler's textual PTX, with line comments and one
    // entry declaration per line. The CUDA assembler validates the full grammar.
    let marker = format!(".entry {name}(");
    let mut offsets = ptx
        .split_inclusive('\n')
        .scan(0, |offset, line| {
            let start = *offset;
            *offset += line.len();
            Some((start, line))
        })
        .filter_map(|(start, line)| {
            line.split("//")
                .next()?
                .find(&marker)
                .map(|index| start + index)
        });
    let start = offsets
        .next()
        .with_context(|| format!("missing PTX entry {name}"))?;
    ensure!(offsets.next().is_none(), "duplicate PTX entry {name}");
    let (header, _) = ptx[start..]
        .split_once('{')
        .with_context(|| format!("missing PTX body for {name}"))?;
    let end = header
        .find(')')
        .with_context(|| format!("unterminated PTX entry {name}"))?
        + 1;
    let existing = header[end..]
        .lines()
        .filter_map(|line| line.split("//").next())
        .flat_map(str::split_whitespace)
        .collect::<String>();
    let bounds = entry.launch_bounds();
    if !existing.is_empty() {
        ensure!(
            existing == bounds.split_whitespace().collect::<String>(),
            "unexpected launch bounds for {name}"
        );
    } else {
        ptx.insert_str(start + end, &format!("\n{bounds}\n"));
    }
    Ok(())
}
