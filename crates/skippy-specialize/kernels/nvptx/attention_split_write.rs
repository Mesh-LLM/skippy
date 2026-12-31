//! Five-row partial stores preserving the exact 258-word record format.
use super::{
    attention_split_layout as layout, attention_split_math as math,
    attention_split_v2::{Inputs, State, V_OFFSET},
};
use core::arch::asm;

/// # Safety
/// All lanes of a warp enter with up to five rows of eight channels.
/// The 5 KiB shared region is exclusive to the warp and unused after PV.
#[inline(always)]
unsafe fn publish<const M: usize>(state: &State<M>, warp: u32, lane: u32) {
    const { assert!(M > 0 && M <= 5 && 6 * 5 * 1024 <= V_OFFSET) }
    macro_rules! publish_row {
        ($r:literal) => {{
        let r=$r;
        let start = warp + r as u32 * 1024;
        let first = lane * 8 ^ (lane & 4);
        let x = state.acc[r];
        // SAFETY: Swapping halves in lanes 4..7 of each group leaves
        // eight distinct aligned 16-byte destinations per eight lanes.
        unsafe {
            asm!(
                "st.shared.v4.f32 [{left}], {{{a},{b},{c},{d}}};",
                "st.shared.v4.f32 [{right}], {{{e},{f},{g},{h}}};",
                left=in(reg32)(start+4*first),right=in(reg32)(start+4*(first^4)),
                a=in(reg32)x[0],b=in(reg32)x[1],c=in(reg32)x[2],d=in(reg32)x[3],
                e=in(reg32)x[4],f=in(reg32)x[5],g=in(reg32)x[6],h=in(reg32)x[7],
                options(nostack)
            );
        }
        }};
    }
    publish_row!(0);
    if M > 1 {
        publish_row!(1);
    }
    if M > 2 {
        publish_row!(2);
    }
    if M > 3 {
        publish_row!(3);
    }
    if M > 4 {
        publish_row!(4);
    }
    // SAFETY: The full warp participates before reading other lanes' data.
    unsafe {
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
    }
}

/// # Safety
/// One CTA owns this five-row set of split records. The final CTA barrier
/// has retired all K and Q reads. No other CTA shares this allocation.
#[inline(always)]
pub(super) unsafe fn store<const M: usize>(
    state: &State<M>,
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    base: u32,
) {
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let warp = base + thread as u32 / 32 * 5 * 1024;
    // SAFETY: K and Q are dead. Each warp owns a distinct subregion.
    unsafe { publish(state, warp, lane as u32) };
    macro_rules! store_row {
        ($r:literal) => {{
            let r = $r;
            let offset = layout::offset(r * layout::QUERY_HEADS + qhead, input.slots, split);
            let sum = math::warp_sum(state.sum[r]);
            // SAFETY: Lane zero owns the two metadata words. Every payload
            // word has one writer. The checked alignment holds for all records
            // because the stride in floats is even.
            unsafe {
                let record = input.partial.add(offset);
                if lane == 0 {
                    record.write(state.maximum[r]);
                    record.add(1).write(sum);
                }
                let output = record.add(2);
                for i in 0..8 {
                    let channel = lane + i * 32;
                    let word = channel ^ ((channel / 8) & 4);
                    let bits = math::load_word(warp + r as u32 * 1024 + word as u32 * 4);
                    output.add(channel).write(f32::from_bits(bits));
                }
            }
        }};
    }
    store_row!(0);
    store_row!(1);
    store_row!(2);
    store_row!(3);
    store_row!(4);
}
