#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

#[expect(
    dead_code,
    reason = "the Q/K norm uses rsqrt.approx, so the shared sqrt.rn helper stays unused"
)]
mod prefill_small_ops;

use core::arch::asm;
use prefill_small_ops::{add, bf16, coordinates, div, load_pairs, mul, square_sum, unroll};

const WIDTH: u32 = 256;
// Half of the 64 rotary channels; the partner of channel c < 64 is c ^ 32.
const HALF: u32 = 32;
const LOG2_E: f32 = core::f32::consts::LOG2_E;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the kernel without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn sub(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only explicitly rounded arithmetic.
    unsafe {
        asm!("sub.rn.f32 {o}, {a}, {b};", o = out(reg32) out, a = in(reg32) a, b = in(reg32) b, options(nomem, nostack))
    };
    out
}

#[inline(always)]
fn rsqrt(a: f32) -> f32 {
    let out: f32;
    // SAFETY: The same non-FTZ approximate reciprocal square root as attention_qk_prepare.
    unsafe {
        asm!("rsqrt.approx.f32 {o}, {a};", o = out(reg32) out, a = in(reg32) a, options(nomem, nostack))
    };
    out
}

#[inline(always)]
fn exp2(a: f32) -> f32 {
    let out: f32;
    // SAFETY: The same non-FTZ approximate exponential as attention_gate_bf16.
    unsafe {
        asm!("ex2.approx.f32 {o}, {a};", o = out(reg32) out, a = in(reg32) a, options(nomem, nostack))
    };
    out
}

/// BF16 rounding of attention_qk_prepare: the hardware round-to-nearest-even convert.
#[inline(always)]
fn round_rn(value: f32) -> u16 {
    let out: u16;
    // SAFETY: Register-only FP32 to BF16 conversion.
    unsafe {
        asm!("cvt.rn.bf16.f32 {o}, {v};", o = out(reg16) out, v = in(reg32) value, options(nomem, nostack))
    };
    out
}

/// BF16 rounding of attention_gate_bf16: software round-to-nearest-even.
#[inline(always)]
fn round_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return 0x7fc0;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[inline(always)]
fn swap_halves(word: u32) -> u32 {
    let out: u32;
    // SAFETY: Every lane of a live head warp participates with the full mask.
    unsafe {
        asm!("shfl.sync.bfly.b32 {o}, {v}, 16, 31, -1;", o = out(reg32) out, v = in(reg32) word, options(nomem, nostack))
    };
    out
}

#[inline(always)]
fn pack(low: u16, high: u16) -> u32 {
    u32::from(low) | (u32::from(high) << 16)
}

/// attention_qk_prepare for width 256 and rotary_dim 64, one warp per head.
///
/// The norm reduces the same descending 256-slot tree, then each lane owns BF16
/// pairs 2*lane + 64*i. Normalization, the BF16 rounds of both RoPE products,
/// the rotated sum and its round follow `attention_qk_prepare` in the same order.
/// Only `output` and, when `with_gate == 1`, the raw gate copy are written.
///
/// # Safety
/// Launch ceil(rows*heads/8) CTAs of 256 threads with rows in 1..=2048, heads
/// in 1..=128 and with_gate zero or one. `input` covers rows*heads*256*(1 +
/// with_gate) BF16 values, `weight` 256, `cos` and `sin` rows*32 each; `output`
/// and `gate` cover rows*heads*256 BF16 values. Every pointer is 4-byte
/// aligned, the buffers are disjoint and live through completion, and the
/// inputs are finite and epsilon is positive and finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_qk_prepare_prompt(
    input: *const u16,
    weight: *const u16,
    cos: *const u16,
    sin: *const u16,
    output: *mut u32,
    gate: *mut u32,
    rows: u32,
    heads: u32,
    with_gate: u32,
    epsilon: f32,
) {
    let (block, thread) = coordinates();
    let head_row = block * 8 + thread / 32;
    let Some(heads) = core::num::NonZeroU32::new(heads) else {
        return;
    };
    if head_row >= rows * heads.get() {
        return;
    }
    let lane = thread & 31;
    let (row, head) = (head_row / heads, head_row % heads);
    let heads = heads.get();
    let start = ((row * heads * (1 + with_gate) + head) * WIDTH) as usize;
    let words = (head_row * WIDTH / 2) as usize;
    // SAFETY: Each live warp owns one aligned head; the weight is shared.
    let (values, gamma) = unsafe {
        (
            load_pairs(input, start, lane, WIDTH),
            load_pairs(weight, 0, lane, WIDTH),
        )
    };
    let inverse = rsqrt(add(div(square_sum(&values, WIDTH), WIDTH as f32), epsilon));
    let normalized =
        |x: u32, w: u32| round_rn(mul(mul(bf16(x as u16), inverse), add(1.0, bf16(w as u16))));
    let first_half = lane < HALF / 2;
    let trig = (row * HALF + (lane * 2) % HALF) as usize;
    unroll!(i in [0, 1, 2, 3] {
        let mut word = pack(
            normalized(values[i] & 0xffff, gamma[i] & 0xffff),
            normalized(values[i] >> 16, gamma[i] >> 16),
        );
        if i == 0 {
            // Lane ^ 16 holds the same-parity partner channel c ^ 32.
            let partner = swap_halves(word);
            let rotate = |bits: u32, partner: u32, c: u16, s: u16| {
                let a = bf16(round_rn(mul(bf16(bits as u16), bf16(c))));
                let b = bf16(round_rn(mul(bf16(partner as u16), bf16(s))));
                round_rn(if first_half { sub(a, b) } else { add(a, b) })
            };
            // SAFETY: The row's 32 cosine and sine values cover both channels.
            let (c, s) = unsafe {
                ([*cos.add(trig), *cos.add(trig + 1)], [*sin.add(trig), *sin.add(trig + 1)])
            };
            word = pack(
                rotate(word & 0xffff, partner & 0xffff, c[0], s[0]),
                rotate(word >> 16, partner >> 16, c[1], s[1]),
            );
        }
        // SAFETY: This lane alone owns the aligned output pair of this head.
        unsafe { output.add(words + lane as usize + i * 32).write(word) };
    });
    if with_gate == 1 {
        // SAFETY: The gate heads follow all Q heads in the source row.
        let raw = unsafe { load_pairs(input, start + (heads * WIDTH) as usize, lane, WIDTH) };
        unroll!(i in [0, 1, 2, 3] {
            // SAFETY: This lane alone owns the aligned gate pair of this head.
            unsafe { gate.add(words + lane as usize + i * 32).write(raw[i]) };
        });
    }
}

#[inline(always)]
fn stable_sigmoid(value: f32) -> f32 {
    let negative = f32::from_bits(value.to_bits() ^ 0x8000_0000);
    let exponential = exp2(mul(if value >= 0.0 { negative } else { value }, LOG2_E));
    let denominator = add(1.0, exponential);
    if value >= 0.0 {
        div(1.0, denominator)
    } else {
        div(exponential, denominator)
    }
}

#[inline(always)]
unsafe fn load8(input: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller supplies a 16-byte-aligned, readable eight-BF16 pack.
    unsafe {
        asm!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];", a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) input, options(nostack, readonly))
    };
    [a, b, c, d]
}

#[inline(always)]
unsafe fn store8(output: *mut u16, [a, b, c, d]: [u32; 4]) {
    // SAFETY: Caller supplies a 16-byte-aligned, writable eight-BF16 pack.
    unsafe {
        asm!("st.global.v4.u32 [{p}], {{{a}, {b}, {c}, {d}}};", p = in(reg64) output, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c, d = in(reg32) d, options(nostack))
    };
}

/// One channel of attention_gate_bf16: the stable sigmoid, its BF16 round, the
/// `mul.rn` product with the BF16 attention value and the product's BF16 round.
#[inline(always)]
fn gated(attention: u16, gate: u16) -> u16 {
    let sigmoid = round_rne(stable_sigmoid(bf16(gate)));
    round_rne(mul(bf16(sigmoid), bf16(attention)))
}

/// attention_gate_bf16 without its FP32 output planes: eight channels per lane.
///
/// A full pack uses 16-byte loads and one 16-byte store. The final partial
/// pack, when count is not a multiple of eight, uses scalar accesses for its
/// in-range channels only; both paths call `gated`.
///
/// # Safety
/// Launch ceil(count/2048) CTAs of 256 threads with count in 1..=67108864.
/// `attention`, `gate` and `output` each cover count BF16 values, are 16-byte
/// aligned, disjoint, and live through completion. Inputs must be
/// finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_gate_prompt(
    attention: *const u16,
    gate: *const u16,
    output: *mut u16,
    count: u32,
) {
    let (block, thread) = coordinates();
    let start = (block * 256 + thread) * 8;
    if start >= count {
        return;
    }
    let end = count - start;
    let start = start as usize;
    if end < 8 {
        unroll!(i in [0, 1, 2, 3, 4, 5, 6] {
            if (i as u32) < end {
                // SAFETY: Channel start + i is below count in all three planes.
                unsafe {
                    let word = gated(*attention.add(start + i), *gate.add(start + i));
                    output.add(start + i).write(word);
                }
            }
        });
        return;
    }
    // SAFETY: The full pack is aligned and inside both inputs.
    let (a, g) = unsafe { (load8(attention.add(start)), load8(gate.add(start))) };
    let mut packed = [0_u32; 4];
    // Constant pack indices keep every array in registers.
    unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7] {
        let shift = (i & 1) * 16;
        let word = gated((a[i / 2] >> shift) as u16, (g[i / 2] >> shift) as u16);
        packed[i / 2] |= u32::from(word) << shift;
    });
    // SAFETY: This lane alone owns the aligned output pack.
    unsafe { store8(output.add(start), packed) };
}
