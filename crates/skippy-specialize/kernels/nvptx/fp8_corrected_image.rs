// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9 src/ops/linear/kernels/fp8/fp8_a8.cu.
// Rust NVPTX port using 64-bit loads, a warp integer maximum and paired
// conversion. Correct the reciprocal product and preserve Skippy's scales
// and sign bits, including the behavior of all-zero rows.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_corrected_scale;
mod fp8_corrected_warp;

use core::arch::asm;
use fp8_corrected_scale::RowScale;
use fp8_corrected_warp::{encode, pair_max, warp_max};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Trap without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn block_max(thread: u32, local: u32) -> f32 {
    let maximum = warp_max(local);
    let shared: u32;
    // SAFETY: One 4-byte word per warp, 32 bytes total.
    unsafe {
        asm!(".shared .align 16 .b8 corrected_maxima[32];",
            "mov.u32 {shared}, corrected_maxima;",shared=out(reg32) shared,options(nostack));
    }
    if thread & 31 == 0 {
        // SAFETY: Only the warp leader publishes its maximum.
        unsafe {
            asm!("st.shared.u32 [{dst}], {value};",
                dst=in(reg32) (shared + (thread >> 5) * 4),value=in(reg32) maximum,options(nostack));
        }
    }
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: All threads wait for the eight writes before reading the two
    // aligned vectors. The scratch is never written again.
    unsafe {
        asm!(
            "bar.sync 0;",
            "ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{shared}];",
            "ld.shared.v4.u32 {{{e},{f},{g},{h}}}, [{shared}+16];",
            a=out(reg32) a,b=out(reg32) b,c=out(reg32) c,d=out(reg32) d,
            e=out(reg32) e,f=out(reg32) f,g=out(reg32) g,h=out(reg32) h,
            shared=in(reg32) shared,options(nostack),
        );
    }
    f32::from_bits(a.max(b).max(c.max(d)).max(e.max(f).max(g.max(h))) << 16)
}

/// # Safety
/// One block of 256 threads per row. Input holds finite BF16 data aligned
/// to eight bytes. Codes and FP32 row scales are disjoint full outputs
/// aligned to four bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_quantize_bf16_rows_corrected(
    input: *const u16,
    codes: *mut u8,
    scales: *mut f32,
    width: u32,
) {
    if !matches!(width, 5120 | 6144) {
        return;
    }
    let (thread, row): (u32, u32);
    // SAFETY: Read only this block's coordinates.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {row}, %ctaid.x;",
            thread=out(reg32) thread,row=out(reg32) row,options(nomem,nostack));
    }
    let base = (row * width + thread * 4) as usize;
    let mut values = [[0_u32; 2]; 6];
    let mut maximum = 0;
    macro_rules! vectors {
        ($i:ident,$body:block) => { vectors!(@loop $i,$body;0,1,2,3,4,5) };
        (@loop $i:ident,$body:block;$($n:literal),+) => {{
            $({let $i:usize=$n; if $i<5 || width==6144 { $body }})+
        }};
    }
    vectors!(i, {
        let (x, y): (u32, u32);
        // SAFETY: Four adjacent values per thread, with the sixth stripe
        // only at width 6144. Both widths have complete, aligned stripes.
        unsafe {
            asm!("ld.global.v2.u32 {{{x},{y}}}, [{src}];",
                x=out(reg32) x,y=out(reg32) y,src=in(reg64) input.add(base+i*1024),
                options(readonly,nostack));
        }
        values[i] = [x, y];
        maximum = maximum.max(pair_max(x).max(pair_max(y)));
    });
    let scale = RowScale::new(block_max(thread, maximum));
    if thread == 0 {
        // SAFETY: One leader per distinct row-scale word.
        unsafe { scales.add(row as usize).write(scale.scale) };
    }
    vectors!(i, {
        let [x, y] = values[i];
        let packed = scale.codes(x, encode) | (scale.codes(y, encode) << 16);
        // SAFETY: Same ownership as the aligned four-element input vector.
        unsafe { codes.add(base + i * 1024).cast::<u32>().write(packed) };
    });
}
