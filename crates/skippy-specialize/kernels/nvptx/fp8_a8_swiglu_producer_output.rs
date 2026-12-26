// SPDX-License-Identifier: Apache-2.0
// Derived from Skippy's fp8_a8_swiglu_bulk.rs, NInfer d44ab584 and e31bc99b.
// Modification notice: load scale pairs once and stage pairs in shared memory.
const PITCH: u32 = CHANNELS + 8;
const _: () = assert!(TOKENS * PITCH * 2 <= BARRIER_BASE);

struct Output {
    work: Work,
    gate_scales: *const u16,
    up_scales: *const u16,
    row_scales: *const f32,
    out: *mut u16,
}

#[inline(always)]
unsafe fn weights(scales: *const u16, channel: u32) -> [f32; 2] {
    // SAFETY: Even column in a complete tile and four-byte aligned base.
    let pair = unsafe { scales.add(channel as usize).cast::<u32>().read() };
    [
        f32::from_bits(pair << 16),
        f32::from_bits(pair & 0xffff0000),
    ]
}

#[inline(always)]
unsafe fn stage(output: &Output, lane: Lane, acc: &Acc) {
    let row = lane.token0 + (lane.lane >> 2);
    let column = lane.row0 / 2 + 2 * (lane.lane & 3);
    let origin = output.work.row_begin + column;
    let read_scale = |i: u32| {
        let token = output.work.token_begin + row + i * 8;
        // SAFETY: These eight rows belong to this lane in a complete tile.
        unsafe { *output.row_scales.add(token as usize) }
    };
    let scales = [
        read_scale(0),
        read_scale(1),
        read_scale(2),
        read_scale(3),
        read_scale(4),
        read_scale(5),
        read_scale(6),
        read_scale(7),
    ];
    macro_rules! pair {
        ($m:literal, $r:literal, $half:literal, $gate:ident, $up:ident) => {{
            let token = row + $m * 16 + $half * 8;
            let address = output.work.base + (token * PITCH + column + $r * 8) * 2;
            let scale = scales[$m * 2 + $half];
            let x = swiglu(acc[$m][$r][$half * 2], acc[$m][$r + 4][$half * 2],
                scale, [$gate[0], $up[0]]);
            let y = swiglu(acc[$m][$r][$half * 2 + 1], acc[$m][$r + 4][$half * 2 + 1],
                scale, [$gate[1], $up[1]]);
            // SAFETY: The channel pair is unique and four-byte aligned.
            unsafe {
                asm!("{{ .reg .b32 pair;",
                     "cvt.rn.bf16x2.f32 pair, {y}, {x};",
                     "st.shared.b32 [{dst}], pair; }}",
                     x=in(reg32)x, y=in(reg32)y, dst=in(reg32)address, options(nostack));
            }
        }};
    }
    macro_rules! channel {
        ($r:literal) => {{
            // SAFETY: The two adjacent columns are within both n-element planes.
            let (gate, up) = unsafe {
                (
                    weights(output.gate_scales, origin + $r * 8),
                    weights(output.up_scales, origin + $r * 8),
                )
            };
            pair!(0, $r, 0, gate, up);
            pair!(0, $r, 1, gate, up);
            pair!(1, $r, 0, gate, up);
            pair!(1, $r, 1, gate, up);
            pair!(2, $r, 0, gate, up);
            pair!(2, $r, 1, gate, up);
            pair!(3, $r, 0, gate, up);
            pair!(3, $r, 1, gate, up);
        }};
    }
    channel!(0);
    channel!(1);
    channel!(2);
    channel!(3);
}

impl Output {
    /// # Safety
    /// All 288 threads call after publication of the staged BF16 output.
    #[inline(always)]
    unsafe fn finish(&self, thread: u32) {
        let mut task = thread;
        while task < TOKENS * (CHANNELS / 8) {
            let row = task / (CHANNELS / 8);
            let column = (task % (CHANNELS / 8)) * 8;
            let source = self.work.base + (row * PITCH + column) * 2;
            let offset = (self.work.token_begin + row) * N + self.work.row_begin + column;
            // SAFETY: The full tile and pitches preserve 16-byte alignment.
            unsafe {
                asm!(
                    "{{ .reg .b32 a,b,c,d;",
                    "ld.shared.v4.b32 {{a,b,c,d}}, [{source}];",
                    "st.global.v4.b32 [{dest}], {{a,b,c,d}}; }}",
                    source=in(reg32) source, dest=in(reg64) self.out.add(offset as usize),
                    options(nostack));
            }
            task += THREADS + 32;
        }
    }
}
