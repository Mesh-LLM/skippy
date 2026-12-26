//! Width-5120 decode RMSNorm. The first warp reconstructs the
//! cross-warp additions and publishes one correctly rounded inverse.
use super::{
    STRIPES, THREADS, WIDTH, asm, decode_bf16, fp32_add_rn as add, fp32_multiply_rn as mul,
    inverse_rms_rn, load_partial, reduction_barrier, store_partial, thread_and_row,
    warp_reduce_sum,
};

#[inline(always)]
fn inverse(thread: u32, partial: f32, epsilon: f32) -> f32 {
    let shared: u32;
    // SAFETY: 256 partials followed by one separate broadcast slot.
    unsafe {
        asm!(
            ".shared .align 4 .b8 decode_norm_short_buf[1028];",
            "mov.u32 {shared}, decode_norm_short_buf;",
            shared=out(reg32) shared, options(nostack),
        )
    };
    store_partial(shared, thread, partial);
    reduction_barrier();
    if thread < 32 {
        // Each lane owns the independent subtree with strides 128, 64, 32.
        // Keep the order of every addition, including the warp shuffle tail.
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

#[inline(always)]
fn rounded(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Register conversion uses round-to-nearest-even without FTZ.
    unsafe {
        asm!("cvt.rn.bf16.f32 {bits}, {value};", bits=out(reg16) bits, value=in(reg32) value,
            options(pure, nomem, nostack));
    }
    // embedding_norm_bf16 specifies one quiet NaN regardless of sign or payload.
    if value.is_nan() { 0x7fc0 } else { bits }
}

/// # Safety
/// One full 256-thread CTA per row. With width 5120, tokens select valid
/// table rows, weight spans one row and each destination spans the grid.
/// All operands are aligned and live throughout. The only permitted overlap
/// is residual == table with identity token indices. Epsilon is finite and positive.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn width5120_step_norm(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    if width != WIDTH {
        return;
    }
    let (thread, row) = thread_and_row();
    let in_place = table.cast_mut() == residual;
    let mut values = [0; STRIPES];
    let mut weights = [0; STRIPES];
    stripes!(i, {
        // SAFETY: Each stripe contains exactly one word per thread.
        weights[i] = unsafe { *weight.add(thread as usize + i * THREADS) };
    });
    let token = if in_place {
        row
    } else {
        // SAFETY: The grid covers exactly the validated row IDs.
        unsafe { *tokens.add(row as usize) }
    };
    let src = token as usize * WIDTH as usize + thread as usize;
    let dst = row as usize * WIDTH as usize + thread as usize;
    let mut partial = 0.0;
    stripes!(i, {
        // SAFETY: The selected token indexes a full width-5120 row.
        values[i] = unsafe { *table.add(src + i * THREADS) };
        let x = decode_bf16(values[i]);
        partial = add(partial, mul(x, x));
    });
    if !in_place {
        stripes!(i, {
            // SAFETY: A disjoint residual row has one writer per element.
            unsafe { residual.add(dst + i * THREADS).write(values[i]) };
        });
    }
    let factor = inverse(thread, partial, epsilon);
    stripes!(i, {
        let x = mul(decode_bf16(values[i]), factor);
        let value = mul(x, add(1.0, decode_bf16(weights[i])));
        // SAFETY: Each destination covers all rows. Stripes partition the row.
        unsafe {
            unrounded.add(dst + i * THREADS).write(value);
            normalized.add(dst + i * THREADS).write(rounded(value));
        }
    });
}
