// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' NVFP4 activation quantizer at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh and nvfp4_codec.cuh.
// Modification notice: Rust NVPTX port keeping NInfer's one-thread-per-16-value
// group mapping, vector loads and hardware E4M3 scale conversion, while
// reproducing the reference quantizer's arithmetic: scale
// `(amax / 6) * global_scale`, zero scale replaced by 0.125, values divided by
// `decoded / global_scale`, E2M1 nearest-even with the input sign, and the
// per-group effective-scale output.

use core::arch::asm;

const GROUP_VALUES: usize = 16;

#[inline(always)]
fn thread_index() -> usize {
    let block: u32;
    let size: u32;
    let thread: u32;
    // SAFETY: Reads the calling thread's launch coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {size}, %ntid.x;",
            "mov.u32 {thread}, %tid.x;",
            block = out(reg32) block,
            size = out(reg32) size,
            thread = out(reg32) thread,
            options(nomem, nostack),
        )
    };
    block as usize * size as usize + thread as usize
}

#[inline(always)]
fn load_v4(address: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: The caller guarantees a readable, 16-byte-aligned 16-byte span.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            address = in(reg64) address,
            options(readonly, nostack),
        )
    };
    [a, b, c, d]
}

type Divisor = f32;
include!("nvfp4_quantize_group.rs");

/// `|value / effective|` (`div.rn`) clamped to the E2M1 maximum 6: finite, nonnegative.
#[inline(always)]
fn bounded_magnitude(bits: u32, effective: f32) -> f32 {
    let value = f32::from_bits(bits << 16);
    let scaled = divide_rn(value, effective);
    let magnitude = f32::from_bits(scaled.to_bits() & 0x7fff_ffff);
    if magnitude > 6.0 { 6.0 } else { magnitude }
}

/// Quantize row-major BF16 activations into packed signed NVFP4 E2M1 groups, one
/// thread per 16-value group, with the hardware E2M1 encoder.
///
/// # Safety
/// Launch `grid = [ceil(rows * width / 16 / 256), 1, 1]` and `block = [256, 1, 1]`.
/// `rows` must be 1..=2048 and `width` a multiple of 16 in 16..=32768; `global_scale`
/// must be finite and positive. `input` must be 16-byte aligned and cover `rows * width`
/// readable BF16 values; `packed` must be 8-byte aligned and cover `rows * width / 2`
/// writable bytes; `scales` must cover `rows * width / 16` writable bytes; `effective`
/// is null (not stored) or covers `rows * width / 16` writable `f32`. Buffers must be
/// disjoint and live until completion; input values must be finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_quantize_ninfer_packed(
    input: *const u16,
    packed: *mut u8,
    scales: *mut u8,
    effective: *mut f32,
    rows: u32,
    width: u32,
    global_scale: f32,
) {
    let group = thread_index();
    if group >= rows as usize * width as usize / GROUP_VALUES {
        return;
    }
    // SAFETY: The group lies inside the 16-byte-aligned input extent.
    let first = load_v4(unsafe { input.add(group * GROUP_VALUES) });
    // SAFETY: Same group, second 16-byte half.
    let second = load_v4(unsafe { input.add(group * GROUP_VALUES + 8) });
    let (scale_code, effective_scale) = group_scale(first, second, global_scale);
    let codes = u64::from(encode_words_packed(first, effective_scale))
        | (u64::from(encode_words_packed(second, effective_scale)) << 32);
    // SAFETY: This thread owns the aligned output group and its scale slots.
    unsafe {
        packed.cast::<u64>().add(group).write(codes);
        scales.add(group).write(scale_code);
        if !effective.is_null() {
            effective.add(group).write(effective_scale);
        }
    }
}
