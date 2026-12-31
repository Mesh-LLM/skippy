// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Change only the thread mapping during global state transfers.
//! Each CTA owns one [128 keys,16 values] slice of a [128,128] state.
use super::{gdn_recurrent_ninfer::load4, prefill_small_ops::unroll};
use core::arch::asm;

pub(super) const BYTES: usize = 128 * 16 * 4;
pub(super) type Tile = [[f32; 4]; 4];

pub(super) struct Exchange {
    pub(super) shared: u32,
    pub(super) warp: usize,
    pub(super) lane: usize,
}

#[inline(always)]
pub(super) fn barrier() {
    // SAFETY: The caller has all 128 threads live, each reaching this barrier.
    unsafe {
        asm!("bar.sync 0;", options(nostack));
    }
}

#[inline(always)]
pub(super) unsafe fn shared4(address: u32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    // SAFETY: The caller supplies 16 aligned bytes written before a CTA barrier.
    unsafe {
        asm!("ld.shared.v4.f32 {{{a},{b},{c},{d}}}, [{p}];",
            p=in(reg32) address, a=out(reg32)a, b=out(reg32)b,
            c=out(reg32)c, d=out(reg32)d, options(nostack));
    }
    [a, b, c, d]
}

#[inline(always)]
unsafe fn put4(address: u32, [a, b, c, d]: [f32; 4]) {
    // SAFETY: The caller owns a distinct 16-byte aligned vector in shared memory.
    unsafe {
        asm!("st.shared.v4.f32 [{p}], {{{a},{b},{c},{d}}};",
            p=in(reg32)address,a=in(reg32)a,b=in(reg32)b,
            c=in(reg32)c,d=in(reg32)d, options(nostack));
    }
}

#[inline(always)]
unsafe fn global4(address: *mut f32, [a, b, c, d]: [f32; 4]) {
    // SAFETY: This lane is the sole writer of its four aligned state values.
    unsafe {
        asm!("st.global.v4.f32 [{p}], {{{a},{b},{c},{d}}};",
            p=in(reg64)address,a=in(reg32)a,b=in(reg32)b,
            c=in(reg32)c,d=in(reg32)d, options(nostack));
    }
}

impl Exchange {
    // Swizzle 16-byte vectors. Each group of eight threads visits all eight
    // vector banks in both the coalesced and the recurrent access patterns.
    #[inline(always)]
    fn slot(&self, key_group: usize, key_part: usize, columns: usize) -> u32 {
        self.shared + (((key_part * 4 + columns) * 32 + (key_group ^ (columns * 2))) * 16) as u32
    }

    #[inline(always)]
    fn addresses(&self, stripe: usize) -> (usize, u32) {
        let group = stripe * 8 + self.lane / 4;
        let columns = self.lane % 4;
        let offset = (group * 4 + self.warp) * 128 + columns * 4;
        (offset, self.slot(group, self.warp, columns))
    }

    #[inline(always)]
    pub(super) unsafe fn gather<const RECORD: bool>(&self, state: *const f32, saved: *mut f32) {
        unroll!(i in [0,1,2,3] {
            let (offset,slot)=self.addresses(i);
            // SAFETY: The entry offsets both head pointers to the first column
            // of this tile. Distinct warp, stripe and lane select one vector.
            unsafe {
                let values=load4(state.add(offset));
                if RECORD { global4(saved.add(offset),values); }
                put4(slot,values);
            }
        });
    }

    #[inline(always)]
    pub(super) unsafe fn unpack(&self) -> Tile {
        let mut tile = [[0.0; 4]; 4];
        unroll!(key in [0,1,2,3] {
            // SAFETY: All key groups are available after the gather barrier.
            let columns=unsafe { shared4(self.slot(self.lane,key,self.warp)) };
            unroll!(column in [0,1,2,3] { tile[column][key]=columns[column]; });
        });
        tile
    }

    #[inline(always)]
    pub(super) unsafe fn publish(&self, state: *mut f32, tile: &Tile) {
        unroll!(key in [0,1,2,3] {
            let values=[tile[0][key],tile[1][key],tile[2][key],tile[3][key]];
            // SAFETY: This is the same lane that consumed this vector.
            unsafe { put4(self.slot(self.lane,key,self.warp),values); }
        });
        barrier();
        unroll!(i in [0,1,2,3] {
            let (offset,slot)=self.addresses(i);
            // SAFETY: The gather mapping is a bijection, all writes completed.
            unsafe { global4(state.add(offset),shared4(slot)); }
        });
    }
}
