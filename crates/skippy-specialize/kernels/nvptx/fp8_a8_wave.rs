// SPDX-License-Identifier: Apache-2.0
// Cover four or sixteen 128×256 tiles with independent 128×8 strips
// from the same activation tiles. Each dot still reduces every K in order.
use super::{
    Acc, Lane, Output, ROWS, STAGE_BYTES, STAGES, THREADS, TOKENS, WARP_ROWS, WARP_TOKENS, WARPS,
    WARPS_ROWS, Work, empty, full, mma_mxf8, multiply, output::scale, produce, ptx, stage,
};
use core::arch::asm;

const WIDTH: u32 = 5120;
const QKV: u32 = 10240;
const STRIP: u32 = 8;
const LAST: u32 = QKV - ROWS;
const EXTRA: u32 = THREADS + 32;
type Slice = [[f32; 4]; 8];

/// # Safety
/// Read 4 of the 32 weight bytes of an m16n8k32 B fragment.
/// The 8 rows and all 40 K128 stages are inside QKV.
#[inline(always)]
unsafe fn codes(base: *const u8, offset: u32) -> u32 {
    let word: u32;
    // SAFETY: Each lane reads a naturally aligned u32, immutable for this launch.
    unsafe {
        asm!("ld.global.nc.u32 {word}, [{ptr}];",
             word = out(reg32) word, ptr = in(reg64) base.add(offset as usize),
             options(pure, readonly, nostack));
    }
    word
}

#[inline(always)]
fn update(acc: &mut Slice, a: u32, lane: u32, k: u32, b: [u32; 2]) {
    let mut part = Lane {
        lane,
        token0: 0,
        row0: 0,
    };
    macro_rules! tile {
        ($start:literal) => {
            for i in 0..4 {
                acc[$start + i] = mma_mxf8(part.a(a, i as u32, k), b, acc[$start + i]);
            }
        };
    }
    tile!(0);
    part.token0 = WARP_TOKENS;
    tile!(4);
}

/// # Safety
/// One full warp. Its strip is disjoint from every main CTA and every
/// other strip. The warp is counted in both empty barriers for this block.
#[inline(always)]
unsafe fn strip(output: &Output, weights: *const u8, first: u32, lane: u32) {
    let mut acc = [[0.0; 4]; 8];
    let work = output.work;
    let row = (first + lane / 4) * WIDTH + (lane & 3) * 4;
    for kt in 0..WIDTH / 128 {
        let idx = kt % STAGES;
        // SAFETY: The 4 lane groups cover the low and high 16-byte
        // halves of each B row in the same order as ldmatrix.x2.
        let b: [[u32; 2]; 4] = core::array::from_fn(|i| unsafe {
            let base = row + kt * 128 + i as u32 * 32;
            [codes(weights, base), codes(weights, base + 16)]
        });
        ptx::wait_barrier(full(work.base, idx), (kt / STAGES) & 1);
        let start = work.base + idx * STAGE_BYTES;
        update(&mut acc, start, lane, 0, b[0]);
        update(&mut acc, start, lane, 1, b[1]);
        update(&mut acc, start, lane, 2, b[2]);
        update(&mut acc, start, lane, 3, b[3]);
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, idx));
        }
    }
    let column = first + 2 * (lane & 3);
    // SAFETY: The two channel scales belong to this eight-column strip.
    let [w0, w1] = unsafe { *output.weight_scales.add(column as usize).cast::<[u16; 2]>() }
        .map(|b| f32::from_bits(u32::from(b) << 16));
    macro_rules! pair {
        ($m:expr, $a:expr, $b:expr) => {{
            let m = $m;
            // SAFETY: A full M128 tile. Each packed pair has a unique
            // owner. No additional shared storage or CTA fence is needed.
            unsafe {
                let x = *output.row_scales.add(m as usize);
                let dest = output.out.add((m * QKV + column) as usize);
                asm!(
                    "{{ .reg .b32 pair; cvt.rn.bf16x2.f32 pair, {b}, {a};",
                    "st.global.b32 [{dst}], pair; }}",
                    dst = in(reg64) dest, a = in(reg32) scale($a,x,w0), b = in(reg32) scale($b,x,w1),
                    options(nostack));
            }
        }};
    }
    macro_rules! store {
        ($($mt:literal),*) => {$({
            let token = work.token_begin + $mt * 16 + lane / 4;
            let v = acc[$mt];
            pair!(token, v[0], v[1]);
            pair!(token + 8, v[2], v[3]);
        })*};
    }
    store!(0, 1, 2, 3, 4, 5, 6, 7);
}

/// # Safety
/// 1024 − redistributed CTAs of 320 threads, 99,392 dynamic shared bytes. One
/// [2048,5120] activation plane and two independent full-width projection planes
/// [10240,5120] and [6144,5120]. Both BF16 outputs are disjoint. weights is the
/// immutable matrix described by qkv_map.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_tma_wave(
    row_scales: *const f32,
    map_a: *const u8,
    qkv_s: *const u16,
    qkv: *mut u16,
    qkv_map: *const u8,
    z_s: *const u16,
    z: *mut u16,
    z_map: *const u8,
    weights: *const u8,
    redistributed: u32,
) {
    let [thread, block] = ptx::coordinates();
    if !matches!(redistributed, 4 | 16) || block >= 1024 - redistributed {
        return;
    }
    // The first 39 QKV channel tiles have all 16 token tiles. Skip
    // exactly the leading M tiles of channel tile 39. Z is unchanged.
    let serial = if block < 624 {
        block
    } else {
        block + redistributed
    };
    let (weight_scales, out, map_w, n, tile) = if serial < 640 {
        (qkv_s, qkv, qkv_map, QKV, serial)
    } else {
        (z_s, z, z_map, 6144, serial - 640)
    };
    let base = ptx::shared_base();
    let work = Work {
        base,
        token_begin: tile % 16 * TOKENS,
        row_begin: tile / 16 * ROWS,
        k: WIDTH,
    };
    let output = Output {
        row_scales,
        weight_scales,
        out,
        n,
        work,
    };
    let wide = block < 32 * 16 && block % 16 < redistributed;
    if thread == THREADS {
        for i in 0..STAGES {
            ptx::init_barrier(full(base, i), 1);
            ptx::init_barrier(empty(base, i), WARPS + u32::from(wide));
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let warp = thread / 32;
    let lane = Lane {
        lane: thread & 31,
        token0: warp / WARPS_ROWS * WARP_TOKENS,
        row0: warp % WARPS_ROWS * WARP_ROWS,
    };
    let mut acc: Acc = [[[0.0; 4]; 8]; 4];
    if thread == THREADS {
        // SAFETY: Exactly one producer and the two regular TMA boxes.
        unsafe { produce(work, [map_a, map_w]) };
    } else if thread < THREADS {
        multiply(work, lane, &mut acc);
    } else if thread >= EXTRA && wide {
        // SAFETY: 32 participating CTAs per redistributed M tile each
        // own eight distinct channels in the omitted final QKV N tile.
        unsafe { strip(&output, weights, LAST + block / 16 * STRIP, lane.lane) };
    }
    ptx::sync_all();
    if thread < THREADS {
        // SAFETY: All readers have retired before aliasing shared stages.
        unsafe { stage(&output, lane, &acc) };
    }
    ptx::sync_all();
    // SAFETY: Every warp drains the main tile using the 320-thread stride.
    unsafe { output.drain::<320>(thread) };
}
