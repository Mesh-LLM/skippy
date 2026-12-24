//! Five independent recorded-head choices on grid Y. The one-row functions of
//! `greedy_bf16.rs` provide the exact tie, status and nonfinite semantics.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

include!("greedy_bf16.rs");

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Device panic terminates this launch without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

const VOCAB: u32 = 248_320;
const TILES: u32 = VOCAB.div_ceil(TILE_ELEMENTS);
const WORDS: usize = 4;

#[inline(always)]
fn row() -> usize {
    let y: u32;
    // SAFETY: A read-only block coordinate, uniform across the entire CTA.
    unsafe { asm!("mov.u32 {y}, %ctaid.y;", y = out(reg32) y, options(nomem, nostack)) };
    y as usize
}

/// # Safety
/// Grid [243,5,1], block [128,1,1]. The caller provides five contiguous
/// 248320-element BF16 rows and five disjoint sets of 243 four-word records.
/// Both regions are aligned, nonoverlapping and retained to completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn verify_greedy_tiles(
    logits: *const u16,
    partials: *mut u32,
    vocabulary: u32,
) {
    let r = row();
    if r >= 5 || vocabulary != VOCAB {
        return;
    }
    // SAFETY: Each CTA works on one complete row. The one-row routine
    // predicates the partial final tile and publishes one record per tile.
    unsafe {
        greedy_tiles_row(
            logits.add(r * VOCAB as usize),
            partials.add(r * TILES as usize * WORDS),
            VOCAB,
        )
    };
}

/// # Safety
/// Grid [1,5,1], block [128,1,1]. The input plane is the completed output
/// of verify_greedy_tiles. The five 16-byte results are live, aligned and
/// disjoint from the input. The caller drains before publishing or reusing.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn verify_greedy_finish(
    partials: *const u32,
    results: *mut u32,
    tile_count: u32,
) {
    let r = row();
    if r >= 5 || tile_count != TILES {
        return;
    }
    // SAFETY: Each row owns one initialized set of records and one result.
    unsafe {
        greedy_finish_row(
            partials.add(r * TILES as usize * WORDS),
            results.add(r * WORDS),
            TILES,
        )
    };
}
