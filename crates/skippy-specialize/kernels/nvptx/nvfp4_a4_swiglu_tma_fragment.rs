// SPDX-License-Identifier: Apache-2.0
// Hoisted `ldmatrix` fragment loads of the gate/up TMA path, derived from NInfer d44ab584.
use super::Acc;
use super::ptx::{ldmatrix_x2, ldmatrix_x4, word};
use crate::nvfp4_linear::mma_nvfp4;

/// Shared addresses of the current K128 tile.
#[derive(Clone, Copy)]
pub(crate) struct Tile {
    /// 256 activation code rows of 64 bytes (64B swizzle).
    pub a: u32,
    /// 128 weight code rows of 64 bytes: 64 gate rows then 64 up rows.
    pub b: u32,
    /// Activation scales: 16 bytes per row, advanced to this tile's 8-byte half.
    pub sa: u32,
    /// Weight scales: first 512-byte M128x4 tile of this K128 tile in region 0 (the
    /// slot holds four tiles per region; a K128 tile uses two of them).
    pub sb: u32,
}

/// Bytes of one weight-scale region: four 512-byte M128x4 tiles (16 K16 groups).
pub(crate) const WEIGHT_REGION_BYTES: u32 = 4 * 512;

/// Lane identity of a consumer thread.
#[derive(Clone, Copy)]
pub(crate) struct Who {
    /// Column warp (0 or 1): 32 gate and the matching 32 up channels.
    pub warp_n: u32,
    /// CTA-local token row of this lane's first fragment row.
    pub token: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct Fragment {
    codes: [u32; 4],
    scale: u32,
}

/// Weight fragment of one 8-row group for K64 `half`: B words `b0`, `b1` and the scale word.
#[derive(Clone, Copy)]
pub(crate) struct Weight {
    codes: [u32; 2],
    scale: u32,
}

/// `accumulate` with the weight operands already loaded: the same `mma_nvfp4` call.
#[inline(always)]
pub(crate) fn accumulate_loaded(a: Fragment, w: Weight, acc: Acc) -> Acc {
    mma_nvfp4(
        a.codes[0], a.codes[1], a.codes[2], a.codes[3], w.codes[0], w.codes[1], a.scale, w.scale,
        acc,
    )
}

/// Warp origin of the hoisted-address fragment path (`Lanes`). `token_row` and
/// `weight_row` are the tile rows of the warp's first activation / weight fragment and
/// must be multiples of 8 (so `(row >> 1) & 3` of the 64B swizzle depends on the lane
/// only); `scale_block` counts the 32-row weight-scale blocks before the warp's first
/// weight row inside its scale region.
#[derive(Clone, Copy)]
pub(crate) struct Origin {
    pub token_row: u32,
    pub weight_row: u32,
    pub scale_block: u32,
}

/// Per-thread shared-memory offsets for `activation_ldmatrix` / `weight_ldmatrix`,
/// computed once per CTA instead of once per fragment. Six live values (`a`, `b`,
/// `sa`, `sb`, `quad`) replace the per-fragment `swizzled` / `weight_scale` address
/// chains; fragment, row and half terms are literals added at the use site. Every
/// address and word equals the one of `activation_ldmatrix` / `weight_ldmatrix` for the
/// same (row, lane, half), so MMA operands are identical.
#[derive(Clone, Copy)]
pub(crate) struct Lanes {
    /// `ldmatrix.x4` source offset from `tile.a` (token row 0, per K64 half).
    a: [u32; 2],
    /// `ldmatrix.x2` source offset from `tile.b` (weight fragment 0, per K64 half).
    b: [u32; 2],
    /// Activation-scale word offset from `tile.sa`, token row 0 (lanes with `quad < 2`).
    sa: u32,
    /// Weight-scale word offset from `tile.sb`, weight fragment 0 (lanes with `quad == 0`).
    sb: u32,
    quad: u32,
}

impl Lanes {
    #[inline(always)]
    pub(crate) fn new(lane: u32, origin: Origin) -> Self {
        let matrix = lane >> 3;
        // Origins are multiples of 8 rows, so the swizzle phase is `(lane & 7) >> 1`.
        let phase = (lane & 7) >> 1;
        let a_row = (origin.token_row + (lane & 7) + ((matrix & 1) << 3)) * 64;
        let b_row = (origin.weight_row + (lane & 7)) * 64;
        let quad = lane & 3;
        Self {
            a: [0, 1].map(|half| a_row + ((((half * 2) + (matrix >> 1)) ^ phase) << 4)),
            b: [0, 1].map(|half| b_row + ((((half * 2) + (matrix & 1)) ^ phase) << 4)),
            sa: (origin.token_row + lane / 4 + 8 * quad) * 16,
            sb: (lane / 4) * 16 + origin.scale_block * 4,
            quad,
        }
    }

    /// `activation_ldmatrix` for tile rows `rows` (a multiple of 16) after the origin.
    #[inline(always)]
    pub(crate) fn activation<const HALF: u32>(&self, tile: Tile, rows: u32) -> Fragment {
        let codes = ldmatrix_x4(tile.a + self.a[HALF as usize] + rows * 64);
        let scale = if self.quad < 2 {
            word(tile.sa + self.sa + rows * 16 + HALF * 4)
        } else {
            0
        };
        Fragment { codes, scale }
    }

    /// `weight_ldmatrix` for the 8-row group `rows` rows after the origin; `scale` is the
    /// byte offset of its scale word relative to fragment 0 (region and 32-row block
    /// terms, folded by the caller as literals).
    #[inline(always)]
    pub(crate) fn weight<const HALF: u32>(&self, tile: Tile, [rows, scale]: [u32; 2]) -> Weight {
        let codes = ldmatrix_x2(tile.b + self.b[HALF as usize] + rows * 64);
        let scale = if self.quad == 0 {
            word(tile.sb + self.sb + scale + HALF * 512)
        } else {
            0
        };
        Weight { codes, scale }
    }
}
