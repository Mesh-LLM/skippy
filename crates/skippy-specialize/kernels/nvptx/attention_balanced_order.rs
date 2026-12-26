/// Index the aligned reader's descending history order. The split targets
/// 170 SMs, but block ownership is independent of dispatch order or SM count.
#[inline(always)]
fn order(index: u32, rows: u32, past: u32) -> u32 {
    if rows != 2048 || past < 2048 {
        return index;
    }
    // 768 blocks. In each of four 170-block waves take 98 entries from
    // the short end and 72 from the long end. The last 88 own the middle.
    // The ten extra short slots in each full wave tolerate dispatch skew.
    let wave = index / 170;
    let slot = index % 170;
    if wave == 4 {
        288 + slot
    } else if slot < 98 {
        670 - 98 * wave + slot
    } else {
        72 * wave + (slot - 98)
    }
}
