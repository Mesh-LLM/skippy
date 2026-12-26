//! Natural merge of the split partial records, the shape of NInfer's `causal_natural_merge_kernel`
//! (merge.cuh:12-110): the per-split weights are computed once by the block in parallel over
//! splits, then each channel does one weighted sum, instead of a serial online rescale per thread.
use super::{
    attention_prompt::unroll, attention_prompt_ops as ops,
    attention_split_layout::RECORD as STRIDE, attention_split_math as math,
};
use core::arch::{asm, global_asm};

// Weights [256] f32, then eight warp slots.
global_asm!(".shared .align 16 .b8 kv_fp8_verify_v2_merge_scratch[1056];");
const MAX_SPLITS: usize = 256;
const WARP_SLOTS: u32 = 1024;

#[inline(always)]
fn scratch() -> u32 {
    let base: u32;
    // SAFETY: Address of the module-scope CTA allocation declared above.
    unsafe {
        asm!("mov.u32 {b}, kv_fp8_verify_v2_merge_scratch;", b=out(reg32)base, options(pure, nomem, nostack));
    }
    base
}

#[inline(always)]
fn shuffle(value: f32, offset: u32) -> f32 {
    let other: f32;
    // SAFETY: All 32 lanes of the warp execute every shuffle with a full mask.
    unsafe {
        asm!("shfl.sync.bfly.b32 {other}, {value}, {offset}, 31, -1;",
        other=out(reg32)other, value=in(reg32)value, offset=in(reg32)offset, options(nomem, nostack));
    }
    other
}

/// Block reduction over 256 threads; every thread returns the result.
#[inline(always)]
fn reduce<const MAX: bool>(mut value: f32, thread: usize, base: u32) -> f32 {
    let mut offset = 16;
    while offset != 0 {
        let other = shuffle(value, offset);
        value = if MAX {
            ops::max(value, other)
        } else {
            value + other
        };
        offset >>= 1;
    }
    if thread.is_multiple_of(32) {
        math::store_word(
            base + WARP_SLOTS + (thread / 32) as u32 * 4,
            value.to_bits(),
        );
    }
    ops::barrier();
    let mut total = if MAX { f32::NEG_INFINITY } else { 0.0 };
    unroll!(W in [0, 1, 2, 3, 4, 5, 6, 7] {
        let slot = f32::from_bits(math::load_word(base + WARP_SLOTS + W as u32 * 4));
        total = if MAX { ops::max(total, slot) } else { total + slot };
    });
    // The next reduction overwrites the warp slots.
    ops::barrier();
    total
}

/// Merge `split_slots` records [maximum, sum, accumulator[256]] per query into BF16 and FP32.
/// Records with sum == 0 (inactive or fully masked splits) are ignored and never read past
/// their two header words.
///
/// # Safety
/// Grid [rows*24,1,1], block [256,1,1], static shared only. Workspace is FP32
/// [rows,24,slots,258] whose headers were all written by the partial kernel on the same stream;
/// rows 1..=8, slots 1..=256; at least one split per query has a positive sum. Outputs are
/// disjoint, aligned BF16 and FP32 [rows,24,256].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_verify_v2_merge(
    partial: *const f32,
    output: *mut u16,
    unrounded: *mut f32,
    rows: u32,
    split_slots: u32,
) {
    crate::grid_dependency::wait();
    if !(1..=8).contains(&rows) || !(1..=MAX_SPLITS as u32).contains(&split_slots) {
        return;
    }
    let (thread, query, _) = math::coordinates();
    if query >= rows * 24 {
        return;
    }
    let (thread, base) = (thread as usize, scratch());
    let record = |split: usize| (query as usize * split_slots as usize + split) * STRIDE;
    let (m, l) = if thread < split_slots as usize {
        // SAFETY: Header words of an initialized record inside the workspace.
        unsafe {
            (
                partial.add(record(thread)).read(),
                partial.add(record(thread) + 1).read(),
            )
        }
    } else {
        (f32::NEG_INFINITY, 0.0)
    };
    let live = l > 0.0;
    let maximum = reduce::<true>(if live { m } else { f32::NEG_INFINITY }, thread, base);
    let weight = if live && maximum > f32::NEG_INFINITY {
        exp(m - maximum)
    } else {
        0.0
    };
    let denominator = reduce::<false>(l * weight, thread, base);
    math::store_word(
        base + thread as u32 * 4,
        (if denominator > 0.0 { weight } else { 0.0 }).to_bits(),
    );
    ops::barrier();
    let mut numerator = 0.0_f32;
    for split in 0..split_slots as usize {
        let w = f32::from_bits(math::load_word(base + split as u32 * 4));
        if w != 0.0 {
            // SAFETY: Live record: its accumulator channel is written by the partial kernel.
            numerator += unsafe { partial.add(record(split) + 2 + thread).read() } * w;
        }
    }
    let value = if denominator > 0.0 {
        divide(numerator, denominator)
    } else {
        0.0
    };
    let index = query as usize * 256 + thread;
    // SAFETY: Exactly one thread owns each output channel.
    unsafe {
        output.add(index).write(round_bf16(value));
        unrounded.add(index).write(value);
    }
    crate::grid_dependency::launch_dependents();
}

#[inline(always)]
fn exp(value: f32) -> f32 {
    let out: f32;
    let exponent = value * core::f32::consts::LOG2_E;
    // SAFETY: Scalar approximate exponential; callers use nonpositive finite arguments.
    unsafe {
        asm!("ex2.approx.f32 {out}, {exponent};",
        out=out(reg32)out, exponent=in(reg32)exponent, options(nomem, nostack));
    }
    out
}

#[inline(always)]
fn round_bf16(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Scalar RNE conversion with no memory effects.
    unsafe {
        asm!("cvt.rn.bf16.f32 {bits}, {value};",
        bits=out(reg16)bits, value=in(reg32)value, options(nomem, nostack));
    }
    bits
}

#[inline(always)]
fn divide(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: Valid query rows have a positive combined denominator.
    unsafe {
        asm!("div.rn.f32 {out}, {a}, {b};", out=out(reg32)out,
        a=in(reg32)a, b=in(reg32)b, options(nomem, nostack));
    }
    out
}
