// SPDX-License-Identifier: Apache-2.0 OR MIT
//! One warp per live row, using the 128-wide reduction tree.
use super::{
    Inputs, KEYS, QKV, WIDTH,
    prefill_small_ops::{add, bf16, div, load_pairs, mul, sqrt, square_sum, unroll},
};
use core::arch::asm;

pub(super) const ROW_BYTES: usize = 2 * WIDTH * 4;

#[inline(always)]
unsafe fn emit(address: u32, [x, y]: [f32; 2]) {
    // SAFETY: This lane owns one naturally aligned FP32 pair within its head.
    unsafe {
        asm!("st.shared.v2.f32 [{p}], {{{a},{b}}};",p=in(reg32)address,
            a=in(reg32)x,b=in(reg32)y, options(nostack));
    }
}

#[inline(always)]
pub(super) unsafe fn stage<const ROWS: usize>(
    inputs: &Inputs,
    shared: u32,
    head: usize,
    owner: bool,
    warp: usize,
    lane: usize,
) {
    let mut row = warp;
    while row < ROWS {
        let offset = row * QKV + head * WIDTH;
        // SAFETY: The checked input has 16 full Q and K heads per live row.
        let (qs, ks) = unsafe {
            (
                load_pairs(inputs.conv, offset, lane as u32, WIDTH as u32),
                load_pairs(inputs.conv, offset + KEYS, lane as u32, WIDTH as u32),
            )
        };
        let qi = div(1.0, sqrt(add(square_sum(&qs, WIDTH as u32), 1.0e-6)));
        let ki = div(1.0, sqrt(add(square_sum(&ks, WIDTH as u32), 1.0e-6)));
        let root = sqrt(WIDTH as f32);
        unroll!(pair in [0,1] {
            let q=qs[pair];
            let k=ks[pair];
            let col=pair*64+lane*2;
            let index=row*KEYS+head*WIDTH+col;
            let at=shared+(row*ROW_BYTES+col*4) as u32;
            let query=[div(mul(bf16(q as u16),qi),root),div(mul(bf16((q>>16) as u16),qi),root)];
            let key=[mul(bf16(k as u16),ki),mul(bf16((k>>16) as u16),ki)];
            // SAFETY: Every CTA owns its shared Q and K. Exactly one CTA per
            // key head publishes them to the per-layer output planes.
            unsafe {
                emit(at,query);
                emit(at+(WIDTH*4) as u32,key);
                if owner {
                    inputs.q.add(index).cast::<[f32;2]>().write(query);
                    inputs.k.add(index).cast::<[f32;2]>().write(key);
                }
            }
        });
        row += 4;
    }
}
