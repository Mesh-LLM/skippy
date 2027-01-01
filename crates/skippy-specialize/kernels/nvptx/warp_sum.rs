use core::arch::asm;
const WARP_SIZE: u32 = 32;

#[inline(always)]
pub(super) fn add_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only round-to-nearest addition.
    unsafe {
        asm!(
            "add.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            options(pure, nomem, nostack),
        )
    };
    result
}

/// `warp_reduce_sum`: `x += __shfl_down_sync(full, x, offset)` for 16, 8, 4, 2, 1.
/// Lane 0 holds the reduced value.
#[inline(always)]
pub(super) fn warp_reduce_sum(value: f32) -> f32 {
    let mut sum = value;
    let mut offset = WARP_SIZE / 2;
    while offset > 0 {
        let partner: u32;
        // SAFETY: All 32 lanes of the warp execute every full-mask shuffle uniformly.
        // Not `pure`: the convergent shuffle must stay in warp-uniform control flow.
        unsafe {
            asm!(
                "shfl.sync.down.b32 {partner}, {value}, {offset}, 0x1f, 0xffffffff;",
                partner = out(reg32) partner,
                value = in(reg32) sum.to_bits(),
                offset = in(reg32) offset,
                options(nomem, nostack),
            )
        };
        sum = add_rn(sum, f32::from_bits(partner));
        offset >>= 1;
    }
    sum
}
