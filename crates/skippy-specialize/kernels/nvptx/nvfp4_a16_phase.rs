// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' NVFP4 A16 GEMV and codec at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d: src/ops/linear/nvfp4/{nvfp4_a16_gemv,nvfp4_codec}.cuh.
// Modification notice: Rust NVPTX port of the paired loads-first phase, without a SwiGLU
// epilogue.
use core::arch::asm;

use super::fp8_a16_decode::{add_rn, fma_rn, mul_rn};

pub(super) const WARP_SIZE: u32 = 32;
pub(super) const VALUES_PER_LANE: usize = 16;
pub(super) const VALUES_PER_PHASE: usize = WARP_SIZE as usize * VALUES_PER_LANE;
/// Swizzled scale bytes advanced per phase: 32 K16 groups are eight 512-byte tiles.
const SCALE_BYTES_PER_PHASE: usize = VALUES_PER_PHASE / 64 * 512;
pub(super) const CODE_BYTES_PER_LANE: usize = VALUES_PER_LANE / 2;
pub(super) const ACCUMULATOR_CHAINS: usize = 4;

type Chains = [f32; ACCUMULATOR_CHAINS];
pub(super) type Accumulators = [Chains; 2];
/// Sixteen BF16 activations as eight `(x, y)` pairs.
type Values = [(f32, f32); 8];

/// Per-row lane-relative sources and the reciprocal weight global scale.
#[derive(Clone, Copy)]
pub(super) struct Row {
    pub(super) codes: *const u8,
    pub(super) scale: *const u8,
    pub(super) inverse_divisor: f32,
}

/// `bf16x2_bits_to_float2`: low half is `.x`, high half is `.y`.
#[inline(always)]
fn bf16x2_to_f32x2(bits: u32) -> (f32, f32) {
    (
        f32::from_bits(bits << 16),
        f32::from_bits(bits & 0xffff_0000),
    )
}

/// `decode_nvfp4_e4m3`: the low byte of `bits` is one E4M3 scale. Finite E4M3 is
/// exact in FP16 and therefore in FP32.
#[inline(always)]
fn e4m3_to_f32(bits: u32) -> f32 {
    let value: f32;
    // SAFETY: Register-only conversions; SM89+ provides the FP8x2 to FP16x2 form.
    unsafe {
        asm!(
            "{{ .reg .b16 code, low, high; .reg .b32 halves;",
            "cvt.u16.u32 code, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, code;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {value}, low; }}",
            bits = in(reg32) bits,
            value = out(reg32) value,
            options(pure, nomem, nostack),
        )
    };
    value
}

/// `decode_nvfp4_e2m1x2` over one code word: byte `b` holds pair `b`, and each
/// byte's low nibble is `.x`. Every E2M1 value is exact in FP16 and FP32.
#[inline(always)]
fn e2m1x8_to_f32(word: u32) -> [(f32, f32); 4] {
    let (x0, y0, x1, y1, x2, y2, x3, y3): (f32, f32, f32, f32, f32, f32, f32, f32);
    // SAFETY: Register-only conversions; SM100a/SM120a provide the FP4x2 to FP16x2 form.
    unsafe {
        asm!(
            "{{ .reg .b8 q0, q1, q2, q3; .reg .b32 h0, h1, h2, h3;",
            ".reg .b16 l0, u0, l1, u1, l2, u2, l3, u3;",
            "mov.b32 {{q0, q1, q2, q3}}, {word};",
            "cvt.rn.f16x2.e2m1x2 h0, q0;",
            "cvt.rn.f16x2.e2m1x2 h1, q1;",
            "cvt.rn.f16x2.e2m1x2 h2, q2;",
            "cvt.rn.f16x2.e2m1x2 h3, q3;",
            "mov.b32 {{l0, u0}}, h0;",
            "mov.b32 {{l1, u1}}, h1;",
            "mov.b32 {{l2, u2}}, h2;",
            "mov.b32 {{l3, u3}}, h3;",
            "cvt.f32.f16 {x0}, l0;",
            "cvt.f32.f16 {y0}, u0;",
            "cvt.f32.f16 {x1}, l1;",
            "cvt.f32.f16 {y1}, u1;",
            "cvt.f32.f16 {x2}, l2;",
            "cvt.f32.f16 {y2}, u2;",
            "cvt.f32.f16 {x3}, l3;",
            "cvt.f32.f16 {y3}, u3; }}",
            word = in(reg32) word,
            x0 = out(reg32) x0,
            y0 = out(reg32) y0,
            x1 = out(reg32) x1,
            y1 = out(reg32) y1,
            x2 = out(reg32) x2,
            y2 = out(reg32) y2,
            x3 = out(reg32) x3,
            y3 = out(reg32) y3,
            options(pure, nomem, nostack),
        )
    };
    [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]
}

/// One pair: `fmaf(code.x * coefficient, activation.x, chain)` and the `.y` twin.
#[inline(always)]
fn accumulate_pair(
    chains: (f32, f32),
    code: (f32, f32),
    coefficient: f32,
    values: (f32, f32),
) -> (f32, f32) {
    (
        fma_rn(mul_rn(code.0, coefficient), values.0, chains.0),
        fma_rn(mul_rn(code.1, coefficient), values.1, chains.1),
    )
}

/// One row of the pair loop: pair `p` feeds chains `(2p) & 3` and `(2p + 1) & 3`.
/// Sixteen values span one K16 group, so a single coefficient covers the lane.
/// Written with constant indices only so the chains stay in registers.
#[inline(always)]
fn accumulate_row(acc: Chains, codes: [u32; 2], coefficient: f32, values: &Values) -> Chains {
    let low = e2m1x8_to_f32(codes[0]);
    let high = e2m1x8_to_f32(codes[1]);
    let (c0, c1) = accumulate_pair((acc[0], acc[1]), low[0], coefficient, values[0]);
    let (c2, c3) = accumulate_pair((acc[2], acc[3]), low[1], coefficient, values[1]);
    let (c0, c1) = accumulate_pair((c0, c1), low[2], coefficient, values[2]);
    let (c2, c3) = accumulate_pair((c2, c3), low[3], coefficient, values[3]);
    let (c0, c1) = accumulate_pair((c0, c1), high[0], coefficient, values[4]);
    let (c2, c3) = accumulate_pair((c2, c3), high[1], coefficient, values[5]);
    let (c0, c1) = accumulate_pair((c0, c1), high[2], coefficient, values[6]);
    let (c2, c3) = accumulate_pair((c2, c3), high[3], coefficient, values[7]);
    [c0, c1, c2, c3]
}

/// Loads of one phase for both rows, held in registers until the FMAs consume them.
struct PhaseLoads {
    scales: [u32; 2],
    codes: [[u32; 2]; 2],
    pairs: [u32; 8],
}

#[inline(always)]
unsafe fn load_codes_stream(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: The caller supplies an 8-byte aligned, readable span of immutable codes.
    unsafe {
        asm!(
            "ld.global.nc.L1::no_allocate.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low,
            high = out(reg32) high,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [low, high]
}

#[inline(always)]
unsafe fn load_scale_ordered(pointer: *const u8) -> u32 {
    let bits: u32;
    // SAFETY: The caller supplies one readable, immutable scale byte.
    unsafe {
        asm!(
            "ld.global.nc.u8 {bits}, [{pointer}];",
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    bits
}

#[inline(always)]
unsafe fn load_activation_pairs_nc(pointer: *const u16) -> [u32; 8] {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned, readable span of sixteen BF16 values.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{pointer}];",
            "ld.global.nc.v4.u32 {{{e}, {f}, {g}, {h}}}, [{pointer}+16];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            e = out(reg32) e,
            f = out(reg32) f,
            g = out(reg32) g,
            h = out(reg32) h,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [a, b, c, d, e, f, g, h]
}

/// Load both scales, then both code packs, then the shared activation pairs.
#[inline(always)]
unsafe fn phase_loads(rows: [Row; 2], activations: *const u16, index: usize) -> PhaseLoads {
    let code_offset = index * (VALUES_PER_PHASE / 2);
    let scale_offset = index * SCALE_BYTES_PER_PHASE;
    // SAFETY: The caller keeps this lane's 16-value slice of phase `index` within K.
    unsafe {
        PhaseLoads {
            scales: [
                load_scale_ordered(rows[0].scale.wrapping_add(scale_offset)),
                load_scale_ordered(rows[1].scale.wrapping_add(scale_offset)),
            ],
            codes: [
                load_codes_stream(rows[0].codes.wrapping_add(code_offset)),
                load_codes_stream(rows[1].codes.wrapping_add(code_offset)),
            ],
            pairs: load_activation_pairs_nc(activations.wrapping_add(index * VALUES_PER_PHASE)),
        }
    }
}

/// Compute one phase over preloaded operands.
#[inline(always)]
fn phase_compute(rows: [Row; 2], loads: &PhaseLoads, acc: Accumulators) -> Accumulators {
    let coefficients = [
        mul_rn(e4m3_to_f32(loads.scales[0]), rows[0].inverse_divisor),
        mul_rn(e4m3_to_f32(loads.scales[1]), rows[1].inverse_divisor),
    ];
    let values = [
        bf16x2_to_f32x2(loads.pairs[0]),
        bf16x2_to_f32x2(loads.pairs[1]),
        bf16x2_to_f32x2(loads.pairs[2]),
        bf16x2_to_f32x2(loads.pairs[3]),
        bf16x2_to_f32x2(loads.pairs[4]),
        bf16x2_to_f32x2(loads.pairs[5]),
        bf16x2_to_f32x2(loads.pairs[6]),
        bf16x2_to_f32x2(loads.pairs[7]),
    ];
    [
        accumulate_row(acc[0], loads.codes[0], coefficients[0], &values),
        accumulate_row(acc[1], loads.codes[1], coefficients[1], &values),
    ]
}

/// Two phases: all loads issue before either phase's arithmetic.
#[inline(always)]
pub(super) unsafe fn phase_pair_v2(
    rows: [Row; 2],
    activations: *const u16,
    first: usize,
    acc: Accumulators,
) -> Accumulators {
    // SAFETY: The caller keeps phases `first` and `first + 1` within K.
    let (a, b) = unsafe {
        (
            phase_loads(rows, activations, first),
            phase_loads(rows, activations, first + 1),
        )
    };
    let acc = phase_compute(rows, &a, acc);
    phase_compute(rows, &b, acc)
}

/// `row_total` without the reduction: `sum = 0; sum += chain[c]` for c = 0..3.
#[inline(always)]
pub(super) fn chain_sum(chains: Chains) -> f32 {
    add_rn(
        add_rn(add_rn(add_rn(0.0, chains[0]), chains[1]), chains[2]),
        chains[3],
    )
}
