#[inline(always)]
fn accumulate(sum: f32, input: u32, weight: u32) -> f32 {
    let x = f32::from_bits(input << 16);
    let w = f32::from_bits(weight << 16);
    let result: f32;
    // SAFETY: Separate, explicitly rounded scalar operations have no memory effects.
    unsafe {
        asm!(
            "mul.rn.f32 {product}, {x}, {w};",
            "add.rn.f32 {result}, {sum}, {product};",
            product = out(reg32) _, result = lateout(reg32) result,
            x = in(reg32) x, w = in(reg32) w, sum = in(reg32) sum,
            options(nomem, nostack),
        );
    }
    result
}
