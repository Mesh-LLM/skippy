//! Interleave five exact ordered row reductions across the remaining lanes.
use super::{each, fp8_a16_decode::add_rn};
use core::arch::asm;

#[inline(always)]
fn exchange<const D: usize>(x: f32) -> f32 {
    let bits: u32;
    // SAFETY: The complete warp executes each exchange before any writer
    // selection. D flips one bit of a five-bit physical lane number.
    unsafe {
        asm!(
           "shfl.sync.bfly.b32 {bits}, {x}, {d}, 0x1f, 0xffffffff;",
           bits=out(reg32) bits, x=in(reg32) x.to_bits(), d=in(reg32) D as u32,
           options(nomem,nostack)
        );
    }
    f32::from_bits(bits)
}

#[inline(always)]
fn interleave<const D: usize>(lower: f32, upper: f32, lane: usize) -> f32 {
    let x = exchange::<D>(lower);
    let y = exchange::<D>(upper);
    // The second group occupies the lanes that hold no partial sum. Put the
    // lower-index operand first even in the high half of the pair.
    let left = if lane & D == 0 { lower } else { y };
    let right = if lane & D == 0 { x } else { upper };
    add_rn(left, right)
}

#[inline(always)]
fn half<const D: usize>(x: f32) -> f32 {
    add_rn(x, exchange::<D>(x))
}

#[inline(always)]
pub(super) fn reduce_five<const N: usize>(totals: [[f32; N]; 5], lane: usize) -> [f32; N] {
    let mut pair = [0.0; N];
    each::<N>(|j| {
        let a = interleave::<16>(totals[0][j], totals[1][j], lane);
        let b = interleave::<16>(totals[2][j], totals[3][j], lane);
        let c = half::<16>(totals[4][j]);
        let d = interleave::<8>(a, b, lane);
        let e = half::<8>(c);
        let f = interleave::<4>(d, e, lane);
        pair[j] = half::<1>(half::<2>(f));
    });
    pair
}
