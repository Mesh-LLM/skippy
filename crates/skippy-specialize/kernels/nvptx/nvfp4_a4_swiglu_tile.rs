// SPDX-License-Identifier: Apache-2.0
// Gate/up TMA boxes and fragment indexing derived from NInfer d44ab584.
type Acc = (f32, f32, f32, f32);
const ZERO: Acc = (0.0, 0.0, 0.0, 0.0);

const STAGES: u32 = 3;
const STAGE_A: u32 = TOKENS * 64;
const STAGE_B: u32 = 2 * CHANNELS * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
/// Two scale slots spanning two K128 tiles each: 16 bytes per activation row, then
/// the gate and up weight-scale regions (four swizzled 512-byte tiles apiece).
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = TOKENS * 16;
const SLOT_BYTES: u32 = SCALE_A + 2 * WEIGHT_REGION_BYTES;
const BARRIER_BASE: u32 = SCALE_BASE + 2 * SLOT_BYTES;
/// Per-tile transaction bytes: A codes, gate and up codes (+ scales on even tiles).
const CODE_BYTES: u32 = STAGE_BYTES;
const SCALE_BYTES: u32 = SLOT_BYTES;

/// One KiB alignment slack, three 24 KiB stages, two scale slots and
/// 64 bytes of mbarriers. A tile has 256×64 or 128×128 output elements.
/// Each scale slot has one activation region and two M128x4 regions.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(matches!(
    (TOKENS, CHANNELS, SHARED_BYTES),
    (256, 64, 91_200) | (128, 128, 87_104)
));
const _: () = assert!(
    TOKENS * (CHANNELS + 8) * 2 <= SCALE_BASE
        && STAGE_BYTES.is_multiple_of(1024)
        && STAGE_A.is_multiple_of(1024)
);

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    sa: *const u8,
    /// `[gate, up]` code maps.
    w: [*const u8; 2],
    /// `[gate, up]` scale maps.
    sw: [*const u8; 2],
}

#[derive(Clone, Copy)]
struct Work {
    /// 1,024-aligned shared base.
    base: u32,
    /// First token and first channel of this CTA.
    row: u32,
    channel: u32,
    k: u32,
}

#[inline(always)]
fn full(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * stage
}

#[inline(always)]
fn empty(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * (STAGES + stage)
}

#[inline(always)]
fn tile_at(base: u32, k_tile: u32) -> Tile {
    let a = base + (k_tile % STAGES) * STAGE_BYTES;
    let slot = base + SCALE_BASE + ((k_tile / 2) % 2) * SLOT_BYTES;
    Tile {
        a,
        b: a + STAGE_A,
        sa: slot + (k_tile & 1) * 8,
        sb: slot + SCALE_A + (k_tile & 1) * 1024,
    }
}

/// Issues K128 tile `k_tile`: three or five code boxes, plus three scale boxes on even tiles
/// (a scale box spans two K128 tiles).
///
/// # Safety
/// Called by one issuing thread only (thread 0), after barriers are initialized and published,
/// and (for `k_tile >= STAGES`) after the empty barrier of tile `k_tile - STAGES`
/// completed; the maps are live, encoded as in the entry contract; `work.k % 256 == 0`.
#[inline(always)]
unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
    let [row, channel] = [work.row as i32, work.channel as i32];
    {
        let stage = k_tile % STAGES;
        let barrier = full(work.base, stage);
        let scales = k_tile & 1 == 0;
        ptx::expect_tx(
            barrier,
            if scales {
                CODE_BYTES + SCALE_BYTES
            } else {
                CODE_BYTES
            },
        );
        let tile = tile_at(work.base, k_tile);
        let column = (k_tile * 64) as i32;
        // SAFETY: The empty wait retired every reader of this stage; destinations are
        // 1,024-aligned boxes inside the stage, `barrier` is its initialized full barrier.
        unsafe {
            ptx::load_tile([tile.a, barrier], maps.a, [column, row]);
            ptx::load_tile([tile.b, barrier], maps.w[0], [column, channel]);
            let up = tile.b + CHANNELS * 64;
            ptx::load_tile([up, barrier], maps.w[1], [column, channel]);
            if CHANNELS == 128 && WEIGHT_BOX_ROWS == 64 {
                // Reuse both 64-row descriptors on the wider tile. The
                // second pair covers the remaining channels exclusively.
                ptx::load_tile([tile.b + 4096, barrier], maps.w[0], [column, channel + 64]);
                ptx::load_tile([up + 4096, barrier], maps.w[1], [column, channel + 64]);
            }
        }
        if scales {
            let scale_coord = [((k_tile / 2) * 16) as i32, row];
            // Weight scales: four consecutive 512-byte M128x4 tiles (groups
            // `16*(k_tile/2)..+16`) of the 128-row block holding this CTA's channels,
            // as 8 rows of 256 bytes in the `[256, 2 * (n/128) * (k/64)]` map.
            let scale_row = ((work.channel / 128) * (work.k / 32) + (k_tile / 2) * 8) as i32;
            // SAFETY: The slot's previous pair of K tiles retired before this stage
            // was released (two slots, three stages); destinations are 128-byte aligned.
            unsafe {
                ptx::load_tile([tile.sa, barrier], maps.sa, scale_coord);
                ptx::load_tile([tile.sb, barrier], maps.sw[0], [0, scale_row]);
                ptx::load_tile(
                    [tile.sb + WEIGHT_REGION_BYTES, barrier],
                    maps.sw[1],
                    [0, scale_row],
                );
            }
        }
    }
}

// Each expansion names literal indices, so LLVM need not materialize a local
// accumulator array. JIT register/spill qualification remains the parent's gate.
macro_rules! columns {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
        $action!($($args),*, 4);
        $action!($($args),*, 5);
        $action!($($args),*, 6);
        $action!($($args),*, 7);
    };
}
macro_rules! channels {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
    };
}
macro_rules! stage_pair {
    ($acc:ident, $epilogue:ident, $who:ident, $channel:ident, $r:literal, $c:literal) => {
        // SAFETY: The consumer barrier ended every MMA read; each lane owns four elements.
        unsafe {
            $epilogue.stage(
                [$who.token + $r * 16, $channel + $c * 8],
                [$acc[$r][$c], $acc[$r][$c + 4]],
            )
        };
    };
}
macro_rules! update_loaded {
    ($acc:ident, $w:ident, $a:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate_loaded($a, $w[$c], $acc[$r][$c]);
    };
}
// `_ldm` operand loads: offsets come from `Lanes` (built once per CTA); the fragment index
// `$c` is a literal, so region, row and scale terms fold into immediates.
macro_rules! lane_weight {
    ($lanes:ident, $tile:ident, $half:literal, $c:expr) => {
        $lanes.weight::<$half>(
            Tile {
                b: $tile.b + ($c / 4) * (CHANNELS - 64) * 64,
                ..$tile
            },
            [
                ($c / 4) * 64 + ($c % 4) * 8,
                ($c / 4) * 2048 + ($c % 4) * 128,
            ],
        )
    };
}
macro_rules! lane_row {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $w:ident, $r:literal) => {
        let a = $lanes.activation::<$half>($tile, $r * 16);
        columns!(update_loaded, $acc, $w, a, $r);
    };
}
macro_rules! ldm_half {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal) => {
        let w = [
            lane_weight!($lanes, $tile, $half, 0),
            lane_weight!($lanes, $tile, $half, 1),
            lane_weight!($lanes, $tile, $half, 2),
            lane_weight!($lanes, $tile, $half, 3),
            lane_weight!($lanes, $tile, $half, 4),
            lane_weight!($lanes, $tile, $half, 5),
            lane_weight!($lanes, $tile, $half, 6),
            lane_weight!($lanes, $tile, $half, 7),
        ];
        lane_row!($acc, $lanes, $tile, $half, w, 0);
        lane_row!($acc, $lanes, $tile, $half, w, 1);
        lane_row!($acc, $lanes, $tile, $half, w, 2);
        lane_row!($acc, $lanes, $tile, $half, w, 3);
    };
}
