//! Pair the two weights of a hidden feature and finish its activation in registers.
use super::{
    bf16_rn, chain_total, coordinates, dots, each, load_scale, mul_rn,
    verify_interleave::reduce_five,
};

const ROWS: usize = 5;
const INNER: usize = 17_408;
const K: usize = 5_120;

#[inline(always)]
fn activation_round(x: f32) -> u16 {
    // Same canonical NaN and ties-to-even behavior as mlp_silu_product.
    let bits = x.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        return 0x7fc0;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Full five-row FP8 gate and up followed by the canonical BF16 activation.
///
/// # Safety
/// Launch 2,176 CTAs of 256 threads. The input has 5 × 5120 BF16 elements,
/// aligned to 16. Each weight has 17408 × 5120 E4M3 bytes, aligned to 8,
/// and each scale covers 17408 BF16 words. The table starts with the complete
/// immutable 65,536-word FP32 plane published by silu_table_fill. Each output
/// holds 5 × 17408 elements. All buffers are naturally aligned, disjoint and
/// live through stream completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn verify_swiglu_fp8_rows5_lut(
    input: *const u16,
    gate_codes: *const u8,
    gate_scale: *const u16,
    up_codes: *const u8,
    up_scale: *const u16,
    table: *const f32,
    gate: *mut u16,
    up: *mut u16,
    silu: *mut f32,
    activated: *mut u16,
    unrounded: *mut f32,
    product: *mut u16,
    rows: u32,
) {
    if rows != ROWS as u32 {
        return;
    }
    let (thread, block) = coordinates();
    let channel = block as usize * 8 + thread as usize / 32;
    let lane = thread as usize % 32;
    if channel >= INNER {
        return;
    }
    // SAFETY: Each warp owns the same channel of the two matrices, and
    // dots reads the same five rows and K phases as the unfused projections.
    let acc = unsafe {
        let codes = [gate_codes, up_codes].map(|weights| weights.add(channel * K));
        dots::<ROWS, false, 2>(
            input,
            codes,
            [core::ptr::null(); 2],
            [1.0; 2],
            K,
            0,
            ROWS,
            lane,
        )
    };
    let mut partial = [[0.0; 2]; ROWS];
    each::<ROWS>(|r| partial[r] = acc[r].map(chain_total));
    let [g, u] = reduce_five(partial, lane);
    let row = ((lane as u32).reverse_bits() >> 27) as usize;
    if row < ROWS {
        let idx = row * INNER + channel;
        // SAFETY: These five lanes own disjoint output rows. The BF16
        // gate word is an exact index into the table's complete T32 plane.
        unsafe {
            let g = bf16_rn(mul_rn(g, load_scale(gate_scale.add(channel))));
            let u = bf16_rn(mul_rn(u, load_scale(up_scale.add(channel))));
            let value = *table.add(usize::from(g));
            let active = activation_round(value);
            let raw = mul_rn(
                f32::from_bits(u32::from(active) << 16),
                f32::from_bits(u32::from(u) << 16),
            );
            gate.add(idx).write(g);
            up.add(idx).write(u);
            silu.add(idx).write(value);
            activated.add(idx).write(active);
            unrounded.add(idx).write(raw);
            product.add(idx).write(activation_round(raw));
        }
    }
}
