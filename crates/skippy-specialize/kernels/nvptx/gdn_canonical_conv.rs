// SPDX-License-Identifier: Apache-2.0
//! The one-row GDN convolution over at most five recorded rows.

use super::{
    fp8_a16_decode::{bf16_rn, coordinates},
    gdn_convolve::convolve,
    silu_approximate::silu_ninfer,
};

/// One thread owns a channel for all rows.
///
/// # Safety
/// Launch `[ceil(channels/64),1,1]` blocks of `[64,1,1]`, rows 1..=5,
/// channels 1..=32768. Provide dense planes covering rows*channels FP32 inputs,
/// 4*channels BF16 taps, 3*channels each of BF16 history and prehistory,
/// and rows*channels each of BF16 record and output. Each optional FP32
/// plane is null or covers rows*channels. All live planes are aligned and
/// disjoint through completion. Inputs and accumulations must be finite,
/// including BF16 persistence. No concurrent access to the writable planes.
/// Rejected shapes and extra X CTAs do not access memory.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_canonical_conv(
    input: *const f32,
    weight: *const u16,
    history: *mut u16,
    prehistory: *mut u16,
    record: *mut u16,
    output: *mut u16,
    convolution: *mut f32,
    activated: *mut f32,
    rows: u32,
    channels: u32,
) {
    let (thread, block) = coordinates();
    let (rows, channels) = (rows as usize, channels as usize);
    let channel = block as usize * 64 + thread as usize;
    if !(1..=5).contains(&rows) || channel >= channels || channels > 32768 {
        return;
    }
    // SAFETY: This thread owns the in-range channel in each history plane.
    let (mut state, taps) = unsafe {
        let state = [0, 1, 2].map(|tap| {
            let at = tap * channels + channel;
            let bits = history.add(at).read();
            prehistory.add(at).write(bits);
            bits
        });
        let taps = [0, 1, 2, 3].map(|tap| u32::from(weight.add(tap * channels + channel).read()));
        (state, taps)
    };
    for row in 0..rows {
        let at = row * channels + channel;
        // SAFETY: This thread owns every in-range output word at `at`.
        unsafe {
            let projected = input.add(at).read();
            let sum = convolve(taps, state.map(u32::from), projected);
            let value = silu_ninfer(sum);
            let rounded = bf16_rn(projected);
            record.add(at).write(rounded);
            output.add(at).write(bf16_rn(value));
            if !convolution.is_null() {
                convolution.add(at).write(sum);
            }
            if !activated.is_null() {
                activated.add(at).write(value);
            }
            state = [state[1], state[2], rounded];
        }
    }
    // SAFETY: No other thread accesses the three history slots for this channel.
    unsafe {
        for (tap, bits) in state.into_iter().enumerate() {
            history.add(tap * channels + channel).write(bits);
        }
    }
}
