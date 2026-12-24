#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

use core::arch::asm;

mod attention_gate;
mod attention_prepare;
mod attention_prompt;
mod attention_prompt_ops;
mod attention_reduction;
mod attention_split_layout;
mod attention_split_math;
mod attention_split_mma;
mod attention_split_natural_merge;
mod attention_split_v2;
mod causal_attention;
mod causal_conv4;
mod embedding_norm;
mod exponential_unrolled;
mod fp8_a16_decode;
mod fp8_a16_gdn_conv;
mod fp8_a8_epilogue;
mod fp8_a8_mma;
mod fp8_a8_prefill;
mod fp8_a8_swiglu;
mod fp8_a8_swiglu_bulk;
mod fp8_embedding_gather;
mod fp8_linear_exact;
mod fp8_linear_exact4;
mod fp8_native_prefill;
mod fp8_prefill_exact;
mod fp8_quantize;
mod fp8_quantize_rows;
mod fp8_tma_ptx;
mod fp8_verify_exact;
mod gated_rms_norm_ninfer;
mod gdn_canonical_conv;
mod gdn_convolve;
mod gdn_fold;
mod gdn_norm_gating_ninfer;
mod gdn_prepare;
mod gdn_qk_norm_rows;
mod gdn_recurrent_ninfer;
mod gdn_recurrent_ninfer_record;
mod greedy_bf16;
mod grid_dependency;
mod mlp_activation;
mod mtp_norm;
mod mtp_source_ops;
mod native_mtp_q4;
mod native_mtp_q8_fc_mma;
mod native_mtp_q8_projection;
mod native_mtp_q8_sliced_k_fc;
mod nvfp4_a16_linear_add;
mod nvfp4_a16_phase;
mod nvfp4_a4_linear_add_tma;
mod nvfp4_a4_swiglu_tma;
mod nvfp4_decode_exact;
mod nvfp4_decode_store;
mod nvfp4_linear;
mod nvfp4_quantize_ninfer;
mod nvfp4_swiglu_loads_first;
mod prefill_small_ops;
mod residual_add;
mod silu;
mod silu_approximate;
mod warp_sum;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: an unexpected device panic must terminate the kernel.
    unsafe { asm!("trap;", options(noreturn)) }
}
