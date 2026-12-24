//! Width-5120 prompt norms. A thread owns the two chains 2t, 2t+1.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod embedding_norm;
mod warp_sum;

use core::arch::asm;
use embedding_norm::{
    fp32_add_rn as add, fp32_multiply_rn as mul, inverse_rms_rn, load_partial, reduction_barrier,
    store_partial, thread_and_row,
};
use warp_sum::warp_reduce_sum;

const WIDTH: u32 = 5120;
const THREADS: usize = 128;
const STRIPES: usize = 20;
const _: () = assert!(WIDTH as usize == 2 * THREADS * STRIPES);

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate this thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn unpack(word: u32) -> [f32; 2] {
    [
        f32::from_bits(word << 16),
        f32::from_bits(word & 0xffff_0000),
    ]
}

#[inline(always)]
fn pack(low: f32, high: f32) -> u32 {
    let pair: u32;
    // SAFETY: Register-only BF16 round-to-nearest, without FTZ.
    unsafe {
        asm!("cvt.rn.bf16x2.f32 {out}, {high}, {low};",
            out=out(reg32) pair, low=in(reg32) low, high=in(reg32) high,
            options(nomem,nostack))
    };
    pair
}

#[inline(always)]
fn factor(thread: u32, [left, right]: [f32; 2], epsilon: f32) -> f32 {
    let shared: u32;
    // SAFETY: Two partials per thread plus one slot for the inverse.
    unsafe {
        asm!(".shared .align 8 .b8 norm_pair_buf[1028];",
            "mov.u32 {base}, norm_pair_buf;",base=out(reg32) shared,options(nostack))
    }
    store_partial(shared, 2 * thread, left);
    store_partial(shared, 2 * thread + 1, right);
    reduction_barrier();
    if thread < 32 {
        // The branches of strides 128, 64 and 32 have no dependencies
        // between lanes. Read all eight inputs before the first shuffle.
        let x = |offset| load_partial(shared, thread + offset);
        let lo = add(add(x(0), x(128)), add(x(64), x(192)));
        let hi = add(add(x(32), x(160)), add(x(96), x(224)));
        let total = warp_reduce_sum(add(lo, hi));
        if thread == 0 {
            store_partial(shared, 256, inverse_rms_rn(total, WIDTH, epsilon));
        }
    }
    reduction_barrier();
    load_partial(shared, 256)
}

macro_rules! stripes {
    ($i:ident, $body:block) => {
        stripes!(@expand $i, $body; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
    };
    (@expand $i:ident, $body:block; $($index:literal),+) => {{
        $({ let $i = $index; $body })+
    }};
}

#[inline(always)]
unsafe fn norm<const RESIDUAL: bool>(
    input: *const u32,
    branch: *const u32,
    weight: *const u32,
    sum: *mut u32,
    output: *mut u32,
    epsilon: f32,
) {
    let (thread, row) = thread_and_row();
    let base = row as usize * (WIDTH as usize / 2) + thread as usize;
    let mut values = [0; STRIPES];
    let mut weights = [0; STRIPES];
    let (mut even, mut odd) = (0.0, 0.0);
    stripes!(i, {
        let index = base + i * THREADS;
        // SAFETY: Each CTA covers one row and each stripe exactly 128 pairs.
        let mut word = unsafe { *input.add(index) };
        if RESIDUAL {
            let [a, b] = unpack(word);
            // SAFETY: Both residual planes cover the same row.
            let [c, d] = unpack(unsafe { *branch.add(index) });
            word = pack(add(a, c), add(b, d));
            // SAFETY: Single writer per packed output element.
            unsafe { sum.add(index).write(word) };
        }
        let [a, b] = unpack(word);
        even = add(even, mul(a, a));
        odd = add(odd, mul(b, b));
        values[i] = word;
        // SAFETY: Weight covers all 2560 pairs.
        weights[i] = unsafe { *weight.add(thread as usize + i * THREADS) };
    });
    let inv = factor(thread, [even, odd], epsilon);
    stripes!(i, {
        let [a, b] = unpack(values[i]);
        let [w, z] = unpack(weights[i]);
        let rounded = pack(mul(mul(a, inv), add(1.0, w)), mul(mul(b, inv), add(1.0, z)));
        // SAFETY: Threads partition the output row with the same stripe pitch.
        unsafe { output.add(base + i * THREADS).write(rounded) };
    });
}

/// # Safety
/// Grid of one 128-thread CTA per row. At width 5120 the disjoint, 4-byte
/// aligned input and output cover complete BF16 rows and weight spans the width.
/// Inputs are finite, epsilon is finite and positive, and all planes live through
/// completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn layer_norm_prompt_pairs(
    input: *const u32,
    weight: *const u32,
    output: *mut u32,
    width: u32,
    epsilon: f32,
) {
    if width == WIDTH {
        // SAFETY: The non-residual specialization never accesses branch or sum.
        unsafe {
            norm::<false>(
                input,
                core::ptr::null(),
                weight,
                core::ptr::null_mut(),
                output,
                epsilon,
            )
        };
    }
}

/// # Safety
/// Same geometry, width and alignment contract as layer_norm_prompt_pairs.
/// Branch and sum are two additional disjoint, full BF16 planes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn residual_norm_prompt_pairs(
    input: *const u32,
    branch: *const u32,
    weight: *const u32,
    sum: *mut u32,
    output: *mut u32,
    width: u32,
    epsilon: f32,
) {
    if width == WIDTH {
        // SAFETY: Residual specialization initializes both outputs per pair.
        unsafe { norm::<true>(input, branch, weight, sum, output, epsilon) };
    }
}
