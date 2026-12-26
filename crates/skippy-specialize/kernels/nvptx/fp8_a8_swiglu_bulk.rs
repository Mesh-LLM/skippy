// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584 src/ops/linear/fp8/fp8_a8_tma_mma.cuh "Bulk" 128x256x128 / 64x64
// schedule and e31bc99b src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu.
// Modification notice: 128-token, 256-weight-row SwiGLU on two TMA stages (thread 0 issues), with
// the block-scaled MMA at unit UE8M0 scales; separate gate/up tensors are gathered into 32 gate
// then 32 up rows per warp, and the SwiGLU epilogue of `fp8_a8_swiglu` writes BF16 directly.
use crate::fp8_a8_mma::{mma_mxf8, swizzle};
use crate::fp8_a8_swiglu::{bf16_weight, swiglu};
use crate::fp8_tma_ptx as ptx;
use core::arch::asm;

const STAGE: u32 = 49_152;
const BARRIERS: u32 = 2 * STAGE;
/// 1,024 of alignment slack, two stages of 128x128 + 256x128 bytes, 64 of mbarriers.
pub const SHARED_BYTES: u32 = 1024 + BARRIERS + 64;
const _: () = assert!(SHARED_BYTES == 99_392);

type Acc = [[[f32; 4]; 8]; 4];
type Fragments = ([[u32; 4]; 4], [[u32; 2]; 8]);

/// Per-lane origin of a warp's 64x64 sub-tile: 2x4 warps.
#[derive(Clone, Copy)]
struct Lane {
    lane: u32,
    token0: u32,
    row0: u32,
}

impl Lane {
    #[inline(always)]
    fn a(self, stage: u32, mt: u32, step: u32) -> [u32; 4] {
        let matrix = self.lane >> 3;
        let row = self.token0 + mt * 16 + (self.lane & 7) + ((matrix & 1) * 8);
        ptx::ldmatrix_x4(stage + row * 128 + swizzle(row, step * 32 + (matrix >> 1) * 16))
    }

    #[inline(always)]
    fn b(self, stage: u32, mr: u32, step: u32) -> [u32; 2] {
        let row = self.row0 + mr * 8 + (self.lane & 7);
        ptx::ldmatrix_x2(stage + row * 128 + swizzle(row, step * 32 + ((self.lane >> 3) & 1) * 16))
    }

    #[inline(always)]
    fn load(self, [a, w]: [u32; 2], step: u32) -> Fragments {
        (
            [
                self.a(a, 0, step),
                self.a(a, 1, step),
                self.a(a, 2, step),
                self.a(a, 3, step),
            ],
            [
                self.b(w, 0, step),
                self.b(w, 1, step),
                self.b(w, 2, step),
                self.b(w, 3, step),
                self.b(w, 4, step),
                self.b(w, 5, step),
                self.b(w, 6, step),
                self.b(w, 7, step),
            ],
        )
    }
}

/// One K32 step on all 32 accumulators; literal indices keep them in registers.
#[inline(always)]
fn compute(acc: &mut Acc, (fa, fb): &Fragments) {
    macro_rules! row {
        ($t:literal) => {
            acc[$t][0] = mma_mxf8(fa[$t], fb[0], acc[$t][0]);
            acc[$t][1] = mma_mxf8(fa[$t], fb[1], acc[$t][1]);
            acc[$t][2] = mma_mxf8(fa[$t], fb[2], acc[$t][2]);
            acc[$t][3] = mma_mxf8(fa[$t], fb[3], acc[$t][3]);
            acc[$t][4] = mma_mxf8(fa[$t], fb[4], acc[$t][4]);
            acc[$t][5] = mma_mxf8(fa[$t], fb[5], acc[$t][5]);
            acc[$t][6] = mma_mxf8(fa[$t], fb[6], acc[$t][6]);
            acc[$t][7] = mma_mxf8(fa[$t], fb[7], acc[$t][7]);
        };
    }
    row!(0);
    row!(1);
    row!(2);
    row!(3);
}

#[derive(Clone, Copy)]
struct Tile {
    base: u32,
    token: u32,
    channel: u32,
    maps: [*const u8; 3],
}

impl Tile {
    fn full(self, index: u32) -> u32 {
        self.base + BARRIERS + index * 8
    }

    fn empty(self, index: u32) -> u32 {
        self.full(index) + 16
    }

    /// # Safety
    /// Thread zero only, after initialization and the recycled stage's empty wait.
    #[inline(always)]
    unsafe fn issue(self, kt: u32) {
        let barrier = self.full(kt % 2);
        let stage = self.base + (kt % 2) * STAGE;
        ptx::expect_tx(barrier, STAGE);
        let k = (kt * 128) as i32;
        // SAFETY: Each destination is an aligned disjoint box in the retired stage.
        unsafe { ptx::load_tile([stage, barrier], self.maps[0], [k, self.token as i32]) };
        for warp_row in 0..4 {
            let destination = stage + 16_384 + warp_row * 8192;
            let channel = (self.channel + warp_row * 32) as i32;
            // SAFETY: Separate [32,128] gate/up boxes make a warp's 64 weight rows.
            unsafe {
                ptx::load_tile([destination, barrier], self.maps[1], [k, channel]);
                ptx::load_tile([destination + 4096, barrier], self.maps[2], [k, channel]);
            }
        }
    }

    /// # Safety
    /// All 256 threads call after barrier initialization with valid tensor maps; `k` holds at
    /// least two K128 tiles.
    #[inline(always)]
    unsafe fn accumulate(self, thread: u32, lane: Lane, k: u32) -> Acc {
        if thread == 0 {
            // SAFETY: Both stages are fresh and k contains at least two tiles.
            unsafe {
                self.issue(0);
                self.issue(1);
            }
        }
        ptx::sync_warp();
        let mut acc = [[[0.0; 4]; 8]; 4];
        for kt in 0..k / 128 {
            ptx::wait_barrier(self.full(kt % 2), (kt / 2) & 1);
            let a = self.base + (kt % 2) * STAGE;
            let f0 = lane.load([a, a + 16_384], 0);
            let f1 = lane.load([a, a + 16_384], 1);
            compute(&mut acc, &f0);
            let f2 = lane.load([a, a + 16_384], 2);
            compute(&mut acc, &f1);
            let f3 = lane.load([a, a + 16_384], 3);
            compute(&mut acc, &f2);
            compute(&mut acc, &f3);
            ptx::sync_warp();
            if lane.lane == 0 {
                ptx::arrive(self.empty(kt % 2));
            }
            if thread == 0 && kt + 2 < k / 128 {
                ptx::wait_barrier(self.empty(kt % 2), (kt / 2) & 1);
                // SAFETY: Every consumer has released the recycled stage.
                unsafe { self.issue(kt + 2) };
            }
            ptx::sync_warp();
        }
        acc
    }
}

/// Fused Bulk SwiGLU with separate row-major gate/up weights gathered per warp: per output,
/// gate accumulators `mr` and up accumulators `mr + 4` of the same channels.
///
/// # Safety
/// SM120a; block 256, grid `ceil(m/128) * n/128`, dynamic shared 99,392 bytes with the limit
/// raised. Returns unless `193 <= m <= 2048`, `n == 17408`, `k == 5120`. Maps (u8, rank 2,
/// zero OOB fill, 128B swizzle, row stride k): `map_a` `[k, m]` box `[128, 128]`, `map_gate`
/// and `map_up` `[k, n]` box `[128, 32]`. `row_scales` covers m FP32, `gate_scales` and
/// `up_scales` n BF16 each, `out` m*n BF16; all disjoint and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_swiglu_prefill_tma_t128r256(
    gate_scales: *const u16,
    up_scales: *const u16,
    row_scales: *const f32,
    out: *mut u16,
    map_a: *const u8,
    map_gate: *const u8,
    map_up: *const u8,
    m: u32,
    n: u32,
    k: u32,
) {
    if !(193..=2048).contains(&m) || n != 17408 || k != 5120 {
        return;
    }
    let [thread, block] = ptx::coordinates();
    let token_tiles = m.div_ceil(128);
    if block >= token_tiles * (n / 128) {
        return;
    }
    let tile = Tile {
        base: ptx::shared_base(),
        token: block % token_tiles * 128,
        channel: block / token_tiles * 128,
        maps: [map_a, map_gate, map_up],
    };
    if thread == 0 {
        for index in 0..2 {
            ptx::init_barrier(tile.full(index), 1);
            ptx::init_barrier(tile.empty(index), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let lane = Lane {
        lane: thread & 31,
        token0: thread / 128 * 64,
        row0: (thread / 32 % 4) * 64,
    };
    // SAFETY: Uniform block call after barrier initialization with admitted dimensions.
    let acc = unsafe { tile.accumulate(thread, lane, k) };
    ptx::sync_all();
    macro_rules! store {
        ($mt:literal, $mr:literal, $half:literal, $pair:literal) => {{
            let column = lane.row0 / 2 + $mr * 8 + 2 * (lane.lane & 3);
            let token = tile.token + lane.token0 + $mt * 16 + (lane.lane >> 2) + $half * 8;
            if token < m {
                let channel = tile.channel + column + $pair;
                // SAFETY: Fragment mapping gives each in-bounds output exactly one writer; the
                // contract covers the scale planes and `out`.
                unsafe {
                    let weights = [bf16_weight(gate_scales, channel), bf16_weight(up_scales, channel)];
                    let value = swiglu(acc[$mt][$mr][$half * 2 + $pair],
                        acc[$mt][$mr + 4][$half * 2 + $pair], *row_scales.add(token as usize), weights);
                    let bits: u16;
                    asm!("cvt.rn.bf16.f32 {bits}, {value};", bits = out(reg16) bits, value = in(reg32) value, options(nomem, nostack));
                    out.add((u64::from(token) * u64::from(n) + u64::from(channel)) as usize).write(bits);
                }
            }
        }};
    }
    macro_rules! row {
        ($mt:literal, $mr:literal) => {
            store!($mt, $mr, 0, 0);
            store!($mt, $mr, 0, 1);
            store!($mt, $mr, 1, 0);
            store!($mt, $mr, 1, 1);
        };
    }
    macro_rules! token {
        ($mt:literal) => {
            row!($mt, 0);
            row!($mt, 1);
            row!($mt, 2);
            row!($mt, 3);
        };
    }
    token!(0);
    token!(1);
    token!(2);
    token!(3);
}
