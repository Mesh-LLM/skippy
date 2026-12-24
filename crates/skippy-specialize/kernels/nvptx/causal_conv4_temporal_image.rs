// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9 src/ops/linear_attention/causal_conv/temporal.cuh.
// Use Skippy's separate RN products and additions, T16 lookup and state layout.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

use core::arch::asm;
include!("causal_conv4_accumulate.rs");

const CHANNELS: u32 = 10_240;
const PAIRS: usize = CHANNELS as usize / 2;
const BLOCK: u32 = 256;
const BLOCKS: u32 = CHANNELS / (BLOCK * 2);
const _: () = assert!(BLOCK * BLOCKS * 2 == CHANNELS);

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate this thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

struct Pair {
    input: *const u32,
    weight: *const u32,
    history: *const u32,
    next: *mut u32,
    output: *mut u32,
    table: *const u32,
}

include!("causal_conv4_activate.rs");

impl Pair {
    /// # Safety
    /// The caller verifies the 10,240-channel shape, block range and
    /// all source and destination extents before this method is entered.
    #[inline(always)]
    unsafe fn process<const ROWS: usize>(&self, first: usize, pair: usize, rows: usize) {
        const { assert!(ROWS == 4 || ROWS == 8) };
        // SAFETY: The only tile starting before row three starts at zero.
        // Otherwise the preceding three rows lie in the input matrix.
        let past = unsafe {
            if first == 0 {
                self.history.add(pair)
            } else {
                self.input.add((first - 3) * PAIRS + pair)
            }
        };
        // SAFETY: The four fixed weights and three previous pairs exist.
        let weights = [0, 1, 2, 3].map(|i| unsafe { *self.weight.add(i * PAIRS + pair) });
        let mut window = [0; 11];
        // SAFETY: past points at three consecutive time-major rows.
        unsafe {
            window[0] = *past;
            window[1] = *past.add(PAIRS);
            window[2] = *past.add(2 * PAIRS);
        }
        macro_rules! tile {
            ($i:ident,$body:block) => {tile!(@do $i,$body;0,1,2,3,4,5,6,7)};
            (@do $i:ident,$body:block;$($r:literal),*)=>{{$({
                let $i:usize=$r;
                if $i<ROWS && first+$i<rows $body
            })*}};
        }
        tile!(i, {
            // SAFETY: Every live column loads one in-bounds input pair.
            window[i + 3] = unsafe { *self.input.add((first + i) * PAIRS + pair) };
        });
        tile!(i, {
            let (mut lo, mut hi) = (0.0, 0.0);
            macro_rules! add_tap {
                ($tap:literal) => {{
                    let x = window[i + $tap];
                    let w = weights[$tap];
                    lo = accumulate(lo, x, w);
                    hi = accumulate(hi, x >> 16, w >> 16);
                }};
            }
            add_tap!(0);
            add_tap!(1);
            add_tap!(2);
            add_tap!(3);
            // SAFETY: This lane owns one pair at all live rows of its tile.
            unsafe {
                let active = activate(self.table, lo, hi);
                self.output.add((first + i) * PAIRS + pair).write(active);
            }
        });
        if first + ROWS >= rows {
            // SAFETY: The unique last tile reads the raw input tail
            // and writes its own channel pair to each new history row.
            unsafe {
                let tail = self.input.add((rows - 3) * PAIRS + pair);
                let next = self.next.add(pair);
                next.write(*tail);
                next.add(PAIRS).write(*tail.add(PAIRS));
                next.add(2 * PAIRS).write(*tail.add(2 * PAIRS));
            }
        }
    }
}

/// # Safety
/// Launch 20 blocks of 256 threads per time tile. Input and
/// output hold 9..=2048 rows of 10,240 BF16 channels. Weights
/// cover four tap rows, history and next_history three rows
/// each, and table holds all T32 and T16 entries. Buffers are
/// 4-byte aligned, disjoint and live through completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn causal_conv4_temporal8(
    input: *const u32,
    weight: *const u32,
    history: *const u32,
    next_history: *mut u32,
    output: *mut u32,
    table: *const u32,
    rows: u32,
    channels: u32,
) {
    let (block, thread): (u32, u32);
    // SAFETY: Read-only CTA coordinates.
    unsafe {
        asm!("mov.u32 {block}, %ctaid.x; mov.u32 {thread}, %tid.x;",
            block=out(reg32) block,thread=out(reg32) thread,options(nomem,nostack));
    }
    if channels != CHANNELS || !(9..=2048).contains(&rows) || block >= BLOCKS * rows.div_ceil(8) {
        return;
    }
    let pair = (block % BLOCKS) * BLOCK + thread;
    let first = (block / BLOCKS) * 8;
    let work = Pair {
        input,
        weight,
        history,
        next: next_history,
        output,
        table,
    };
    // SAFETY: This block owns one complete stripe of channel
    // pairs in a time tile with at least one live row.
    unsafe { work.process::<8>(first as usize, pair as usize, rows as usize) };
}
