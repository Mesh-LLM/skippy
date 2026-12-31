// SPDX-License-Identifier: Apache-2.0
//! Four-tap causal convolution of one channel, oldest tap first.
use super::fp8_a16_decode::fma_rn;

#[inline(always)]
pub(super) fn convolve(taps: [u32; 4], state: [u32; 3], projected: f32) -> f32 {
    let mut conv = fma_rn(decode(taps[0]), decode(state[0]), 0.0);
    conv = fma_rn(decode(taps[1]), decode(state[1]), conv);
    conv = fma_rn(decode(taps[2]), decode(state[2]), conv);
    fma_rn(decode(taps[3]), projected, conv)
}

#[inline(always)]
pub(super) fn decode(bits: u32) -> f32 {
    f32::from_bits(bits << 16)
}
