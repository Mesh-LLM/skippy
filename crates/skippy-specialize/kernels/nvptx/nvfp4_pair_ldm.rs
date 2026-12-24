// SPDX-License-Identifier: Apache-2.0
// The upper half warp supplies the second pair of matrices to x4.
// A stride of 32 rows selects the next 32 down columns. A stride
// of 128 rows selects the up plane at the same logical channel.
use nvfp4_vector_fragment::Weight;

impl Lanes {
    #[inline(always)]
    fn pair<const HALF: u32, const INDEX: u32>(&self, tile: Tile, lane: u32) -> [Weight; 2] {
        const { assert!(INDEX < 4 && HALF < 2) };
        let code = ((tile.b + self.b) ^ (32 * HALF)) + (lane >> 4) * SECOND_ROWS * 64;
        let scale = tile.sb + self.sb + 512 * HALF;
        let (a, b, c, d, s, t): (u32, u32, u32, u32, u32, u32);
        // SAFETY: Both matrices have the same 64-byte swizzle phase.
        // Rows supplied by lanes 16..31 differ only by SECOND_ROWS.
        // The down-plane scale origin is even and the two words are
        // contiguous. Gate/up scale regions are separated by 2048 bytes.
        unsafe {
            asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a},{b},{c},{d}}}, [{p}+{o}];",
                a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
                p=in(reg32)code,o=const (INDEX*512),options(nostack));
            if SECOND_ROWS == 32 {
                asm!("ld.shared.v2.u32 {{{s},{t}}}, [{p}+{o}];",
                    s=out(reg32)s,t=out(reg32)t,p=in(reg32)scale,o=const(INDEX*128),options(nostack));
            } else {
                asm!("ld.shared.u32 {s}, [{p}+{o}];","ld.shared.u32 {t}, [{p}+{o2}];",
                    s=out(reg32)s,t=out(reg32)t,p=in(reg32)scale,
                    o=const(INDEX*128),o2=const(INDEX*128+2048),options(nostack));
            }
        }
        [([a, b], s), ([c, d], t)]
    }
}

macro_rules! consumer_half {
    ($acc:ident,$lanes:ident,$tile:ident,$half:literal,$lane:ident) => {{
        if PAIRED_WEIGHTS {
            let [b0, b4] = $lanes.pair::<$half, 0>($tile, $lane);
            let [b1, b5] = $lanes.pair::<$half, 1>($tile, $lane);
            let [b2, b6] = $lanes.pair::<$half, 2>($tile, $lane);
            let [b3, b7] = $lanes.pair::<$half, 3>($tile, $lane);
            let w = [b0, b1, b2, b3, b4, b5, b6, b7];
            lane_row!($acc, $lanes, $tile, $half, w, 0);
            lane_row!($acc, $lanes, $tile, $half, w, 1);
            lane_row!($acc, $lanes, $tile, $half, w, 2);
            lane_row!($acc, $lanes, $tile, $half, w, 3);
        } else {
            ldm_half!($acc, $lanes, $tile, $half);
        }
    }};
}
