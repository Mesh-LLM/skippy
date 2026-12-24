// SPDX-License-Identifier: Apache-2.0
// Down projection's 256-thread TMA and MMA sequence, derived from NInfer d44ab584.
macro_rules! update_loaded {
    ($acc:ident, $w:ident, $a:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate_loaded($a, $w[$c], $acc[$r][$c]);
    };
}
// `_ldm` operand loads (see `nvfp4_a4_swiglu_tma`): offsets from `Lanes`, weight fragment
// `$c` at tile row `8 * $c` of the warp's 64 columns; its scale word sits in 32-row block
// `$c / 4` (one 128-row region), row `($c % 4) * 8` inside it.
macro_rules! lane_weight {
    ($lanes:ident, $tile:ident, $half:literal, $c:literal) => {
        $lanes.weight::<$half>($tile, [$c * 8, ($c % 4) * 128 + ($c / 4) * 4])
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
