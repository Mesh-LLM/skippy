// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh.
// Modification notice: explicit Rust producer with all-warp retirement,
// Skippy's unsplit K order, global tensor maps and whole-CTA alias barriers.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Stop the faulting thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

include!("fp8_a8_mxf8_ptx.rs");
include!("fp8_a8_large_tile.rs");
include!("fp8_a8_producer_fragment.rs");
type Maps = [*const u8; 2];
include!("fp8_a8_producer_loop.rs");

/// # Safety
/// 288 threads, 99,392 dynamic shared bytes. The two 128B-swizzled tensor maps
/// encode [k,m] and [k,n] E4M3 with TMA boxes [128,128] and [128,256].
/// All mappings and scales (m FP32, n BF16) stay live through the launch.
/// The disjoint, 16-byte aligned m*n BF16 destination has no raw FP32 reader.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_tma_producer(
    row_scales: *const f32,
    weight_scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    map_a: *const u8,
    map_w: *const u8,
    m: u32,
    n: u32,
    k: u32,
) {
    let [thread, block] = ptx::coordinates();
    let token_tiles = match m {
        512 => 4,
        1024 => 8,
        2048 => 16,
        _ => return,
    };
    if !unrounded.is_null()
        || !n.is_multiple_of(ROWS)
        || !matches!(k, 5120 | 6144 | 17408)
        || block >= token_tiles * (n / ROWS)
    {
        return;
    }
    let base = ptx::shared_base();
    let token_begin = (block % token_tiles) * TOKENS;
    let row_begin = (block / token_tiles) * ROWS;
    let work = Work {
        base,
        token_begin,
        row_begin,
        k,
    };
    let output = Output {
        row_scales,
        weight_scales,
        out,
        n,
        work,
    };
    // SAFETY: The entire grid is inside the full tile domain above.
    unsafe { project(thread, [map_a, map_w], output) };
}
