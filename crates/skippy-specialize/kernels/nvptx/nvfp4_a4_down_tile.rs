// SPDX-License-Identifier: Apache-2.0
// The common K128 code boxes, paired scale slots and `ldmatrix`
// operand layout, derived from NInfer d44ab584.
type Acc = (f32, f32, f32, f32);
const ZERO: Acc = (0.0, 0.0, 0.0, 0.0);

const STAGES: u32 = 3;
const STAGE_A: u32 = 256 * 64;
const STAGE_B: u32 = 128 * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = 256 * 16;
const SLOT_BYTES: u32 = SCALE_A + WEIGHT_REGION_BYTES;
const BARRIER_BASE: u32 = SCALE_BASE + 2 * SLOT_BYTES;

/// Dynamic shared bytes: same layout as `nvfp4_a4_swiglu_tma` (87,104). The 256 x 136
/// BF16 epilogue tile (69,632) aliases the stages after the last MMA read.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 87_104 && 256 * 136 * 2 <= SCALE_BASE);
const _: () = assert!(STAGE_BYTES.is_multiple_of(1024) && STAGE_A.is_multiple_of(1024));

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    sa: *const u8,
    w: *const u8,
    sw: *const u8,
}

#[derive(Clone, Copy)]
struct Work {
    base: u32,
    row: u32,
    column: u32,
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

/// Issues K128 tile `k_tile`: A and W code boxes, plus both scale boxes on even tiles.
///
/// # Safety
/// One issuer only, after barrier init, and (for `k_tile >= STAGES`) after the empty
/// barrier of tile `k_tile - STAGES` completed; maps encoded per the entry contract.
#[inline(always)]
unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
    let [row, column] = [work.row as i32, work.column as i32];
    let barrier = full(work.base, k_tile % STAGES);
    let scales = k_tile & 1 == 0;
    ptx::expect_tx(
        barrier,
        if scales {
            STAGE_BYTES + SLOT_BYTES
        } else {
            STAGE_BYTES
        },
    );
    let tile = tile_at(work.base, k_tile);
    let k = (k_tile * 64) as i32;
    // SAFETY: The empty wait retired every reader of this stage; destinations are
    // 1,024-aligned boxes inside the stage, `barrier` is its initialized full barrier.
    unsafe {
        ptx::load_tile([tile.a, barrier], maps.a, [k, row]);
        ptx::load_tile([tile.b, barrier], maps.w, [k, column]);
    }
    if scales {
        let scale_coord = [((k_tile / 2) * 16) as i32, row];
        // Four consecutive 512-byte M128x4 tiles (groups `16*(k_tile/2)..+16`) of the
        // 128-row block at `column`, as 8 rows of 256 bytes in the
        // `[256, 2 * (n/128) * (k/64)]` map.
        let scale_row = ((work.column / 128) * (work.k / 32) + (k_tile / 2) * 8) as i32;
        // SAFETY: The slot's previous pair of K tiles retired before this stage was
        // released (two slots, three stages); destinations are 128-byte aligned.
        unsafe {
            ptx::load_tile([tile.sa, barrier], maps.sa, scale_coord);
            ptx::load_tile([tile.sb, barrier], maps.sw, [0, scale_row]);
        }
    }
}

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
macro_rules! stage {
    ($acc:ident, $epilogue:ident, $who:ident, $column:ident, $r:literal, $c:literal) => {
        // SAFETY: The consumer barrier ended every MMA read; each lane owns four elements.
        unsafe { $epilogue.stage([$who.token + $r * 16, $column + $c * 8], $acc[$r][$c]) };
    };
}
