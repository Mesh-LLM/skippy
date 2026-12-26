use core::arch::asm;

use super::fp8_linear_exact::{
    add_s64, decode_bf16, e4m3fn_units, encode_bf16_rne, fp32_multiply_rn, i64_to_f32_rn,
};

type AFragment = (u32, u32, u32, u32);
type BFragment = (u32, u32);
type Totals = (i64, i64, i64, i64);

/// Pack four in-range row-major E4M3 bytes into one register, zero-padding K tails.
///
/// # Safety
/// If `row < row_count`, `matrix` must cover `row_count * k` readable bytes and
/// all row and column offset arithmetic must fit `usize`.
#[inline(always)]
pub(super) unsafe fn load_e4m3x4(
    matrix: *const u8,
    row: usize,
    row_count: usize,
    k: usize,
    column: usize,
) -> u32 {
    if row >= row_count {
        return 0;
    }

    let row_start = row * k;
    let mut packed = 0_u32;
    let mut byte = 0_usize;
    while byte < 4 {
        let input_column = column + byte;
        if input_column < k {
            // SAFETY: The caller supplies row-major storage for row_count rows of k bytes.
            let value = unsafe { *matrix.add(row_start + input_column) };
            packed |= (value as u32) << (byte * 8);
        }
        byte += 1;
    }
    packed
}

/// Split four E4M3 values into exact signed base-128 digit fragments.
///
/// Each finite code is represented in units of 1/512 by three signed digits:
/// `d0 + 128*d1 + 16384*d2`.
#[inline(always)]
pub(super) fn split_e4m3x4(codes: u32) -> (u32, u32, u32) {
    let mut packed_d0 = 0_u32;
    let mut packed_d1 = 0_u32;
    let mut packed_d2 = 0_u32;
    let mut byte = 0_u32;
    while byte < 4 {
        let code = (codes >> (byte * 8)) as u8;
        let units = e4m3fn_units(code);
        let sign = if units < 0 { -1_i32 } else { 1_i32 };
        let magnitude = units.unsigned_abs();
        let d0 = (magnitude & 0x7f) as i32 * sign;
        let d1 = ((magnitude >> 7) & 0x7f) as i32 * sign;
        let d2 = (magnitude >> 14) as i32 * sign;
        packed_d0 |= (d0 as i8 as u8 as u32) << (byte * 8);
        packed_d1 |= (d1 as i8 as u8 as u32) << (byte * 8);
        packed_d2 |= (d2 as i8 as u8 as u32) << (byte * 8);
        byte += 1;
    }
    (packed_d0, packed_d1, packed_d2)
}

#[inline(always)]
fn mma_s8(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) -> (i32, i32, i32, i32) {
    let (mut d0, mut d1, mut d2, mut d3) = (0_i32, 0_i32, 0_i32, 0_i32);
    // SAFETY: All lanes execute the same m16n8k32 signed-INT8 MMA with valid fragments;
    // the 32-term signed-byte partial sum fits in i32.
    unsafe {
        asm!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 ",
            "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, ",
            "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d0,
            d1 = inout(reg32) d1,
            d2 = inout(reg32) d2,
            d3 = inout(reg32) d3,
            a0 = in(reg32) a0,
            a1 = in(reg32) a1,
            a2 = in(reg32) a2,
            a3 = in(reg32) a3,
            b0 = in(reg32) b0,
            b1 = in(reg32) b1,
            options(nomem, nostack),
        );
    }
    (d0, d1, d2, d3)
}

#[inline(always)]
pub(super) fn accumulate_digit_pair(
    totals: Totals,
    a: AFragment,
    b: BFragment,
    shift: u32,
) -> Totals {
    let (p0, p1, p2, p3) = mma_s8(a.0, a.1, a.2, a.3, b.0, b.1);
    (
        add_s64(totals.0, (p0 as i64) << shift),
        add_s64(totals.1, (p1 as i64) << shift),
        add_s64(totals.2, (p2 as i64) << shift),
        add_s64(totals.3, (p3 as i64) << shift),
    )
}

/// Store one exact signed-integer dot using the reference kernel's scale and BF16 order.
///
/// # Safety
/// For an in-range row and column, `sa`, `sw`, `out`, and `unrounded` must have
/// the corresponding readable scale and writable output elements; all offsets fit `usize`.
#[inline(always)]
pub(super) unsafe fn store_scaled_output(
    sa: *const f32,
    sw: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    [row, column]: [usize; 2],
    [m, n]: [usize; 2],
    total: i64,
) {
    if row >= m || column >= n {
        return;
    }

    // SAFETY: This valid output coordinate has its corresponding scale entries.
    let (row_scale, channel_scale) = unsafe { (*sa.add(row), decode_bf16(*sw.add(column))) };
    let dot_units = i64_to_f32_rn(total);
    let dot = fp32_multiply_rn(dot_units, 1.0 / 262_144.0);
    let value = fp32_multiply_rn(fp32_multiply_rn(dot, row_scale), channel_scale);
    let output_index = row * n + column;
    // SAFETY: The in-range coordinate uniquely owns these row-major output slots.
    unsafe {
        unrounded.add(output_index).write(value);
        out.add(output_index).write(encode_bf16_rne(value));
    }
}
