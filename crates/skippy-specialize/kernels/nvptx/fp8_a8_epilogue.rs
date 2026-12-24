// SPDX-License-Identifier: Apache-2.0
// NInfer e31bc99b A8 scale/vector epilogue, modified to also store FP32 output.
use core::arch::asm;

pub(crate) struct Output {
    pub row_scales: *const f32,
    pub weight_scales: *const u16,
    pub out: *mut u16,
    pub unrounded: *mut f32,
    pub m: u32,
    pub n: u32,
    pub shared: u32,
    pub token_begin: u32,
    pub row_begin: u32,
    pub lane: u32,
    pub warp_token: u32,
    pub warp_row: u32,
}

include!("fp8_a8_scale_ptx.rs");

/// One lane's epilogue scales, loaded once per tile: `activation[2 * TOKEN + h]` serves
/// fragment row `TOKEN * 16 + h * 8`; `weight[ROW]` the two column scales of `ROW * 8`.
#[derive(Clone, Copy)]
pub(crate) struct Scales {
    activation: [f32; 4],
    weight: [[f32; 2]; 4],
}

impl Output {
    /// # Safety
    /// `row_scales` covers `m` FP32 and `weight_scales` the full N128 tile (4-byte aligned).
    #[inline(always)]
    pub(crate) unsafe fn scales(&self) -> Scales {
        let token = self.token_begin + self.warp_token * 32 + (self.lane >> 2);
        let column = self.row_begin + self.warp_row * 32 + 2 * (self.lane & 3);
        let activation = |offset: u32| {
            let row = token + offset;
            // SAFETY: Guarded token; the entry contract covers `m` row scales.
            if row < self.m {
                unsafe { *self.row_scales.add(row as usize) }
            } else {
                0.0
            }
        };
        let weight = |offset: u32| {
            // SAFETY: Even column pair inside a full N128 tile; 4-byte aligned per the contract.
            let pair = unsafe {
                *self
                    .weight_scales
                    .add((column + offset) as usize)
                    .cast::<u32>()
            };
            [
                f32::from_bits(pair << 16),
                f32::from_bits(pair & 0xffff_0000),
            ]
        };
        Scales {
            activation: [activation(0), activation(8), activation(16), activation(24)],
            weight: [weight(0), weight(8), weight(16), weight(24)],
        }
    }

    #[inline(always)]
    unsafe fn pair(
        &self,
        token_local: u32,
        column_local: u32,
        acc: [f32; 2],
        activation: f32,
        weight: [f32; 2],
    ) {
        let [acc0, acc1] = acc;
        let token = self.token_begin + token_local;
        let column = self.row_begin + column_local;
        let (v0, v1) = if token < self.m {
            let v0 = scale(acc0, activation, weight[0]);
            let v1 = scale(acc1, activation, weight[1]);
            let index = u64::from(token) * u64::from(self.n) + u64::from(column);
            // A null plane means the host has no FP32 reader; BF16 output is unchanged.
            if !self.unrounded.is_null() {
                // SAFETY: Accumulator mapping gives each FP32 output one writer.
                unsafe {
                    self.unrounded.add(index as usize).write(v0);
                    self.unrounded.add((index + 1) as usize).write(v1);
                }
            }
            (v0, v1)
        } else {
            (0.0, 0.0)
        };
        let destination = self.shared + (token_local * 136 + column_local) * 2;
        // SAFETY: Unique BF16 pair in the aliased shared epilogue after all MMA reads.
        unsafe {
            asm!(
                "{{ .reg .b16 h0, h1; .reg .b32 pair;",
                "cvt.rn.bf16.f32 h0, {v0};", "cvt.rn.bf16.f32 h1, {v1};",
                "mov.b32 pair, {{h0, h1}};", "st.shared.b32 [{destination}], pair; }}",
                v0 = in(reg32) v0, v1 = in(reg32) v1,
                destination = in(reg32) destination, options(nostack));
        }
    }

    /// # Safety
    /// Every MMA read of the aliased stage retired; each `(TOKEN, ROW)` is staged once per lane.
    #[inline(always)]
    unsafe fn stage<const TOKEN: u32, const ROW: u32>(&self, scales: &Scales, acc: [f32; 4]) {
        let [acc0, acc1, acc2, acc3] = acc;
        let token = self.warp_token * 32 + TOKEN * 16 + (self.lane >> 2);
        let column = self.warp_row * 32 + ROW * 8 + 2 * (self.lane & 3);
        let weight = scales.weight[ROW as usize];
        // SAFETY: Literal fragment offsets describe disjoint pairs inside the tile.
        unsafe {
            self.pair(
                token,
                column,
                [acc0, acc1],
                scales.activation[(2 * TOKEN) as usize],
                weight,
            );
            self.pair(
                token + 8,
                column,
                [acc2, acc3],
                scales.activation[(2 * TOKEN + 1) as usize],
                weight,
            );
        }
    }

    /// Stage all eight accumulators of this lane in ascending order.
    ///
    /// # Safety
    /// As `stage`; called once per lane after the CTA barrier that retires every MMA read.
    #[inline(always)]
    pub(crate) unsafe fn stage_all(&self, scales: &Scales, acc: &[[f32; 4]; 8]) {
        // SAFETY: Each lane owns distinct accumulator coordinates; M tails are guarded.
        unsafe {
            self.stage::<0, 0>(scales, acc[0]);
            self.stage::<0, 1>(scales, acc[1]);
            self.stage::<0, 2>(scales, acc[2]);
            self.stage::<0, 3>(scales, acc[3]);
            self.stage::<1, 0>(scales, acc[4]);
            self.stage::<1, 1>(scales, acc[5]);
            self.stage::<1, 2>(scales, acc[6]);
            self.stage::<1, 3>(scales, acc[7]);
        }
    }

    /// # Safety
    /// A CTA barrier separates every `stage_all` from this call.
    #[inline(always)]
    pub(crate) unsafe fn finish(&self, thread: u32) {
        let mut task = thread;
        while task < 1024 {
            let token_local = task / 16;
            let column_local = (task % 16) * 8;
            let token = self.token_begin + token_local;
            if token < self.m {
                let source = self.shared + (token_local * 136 + column_local) * 2;
                let index =
                    u64::from(token) * u64::from(self.n) + u64::from(self.row_begin + column_local);
                // SAFETY: Full 8-element vector, 16-byte aligned globally and in shared.
                let destination = unsafe { self.out.add(index as usize) };
                // SAFETY: CTA barrier precedes reads; every task writes a distinct vector.
                unsafe {
                    asm!(
                        "{{ .reg .b32 v0, v1, v2, v3;",
                        "ld.shared.v4.b32 {{v0, v1, v2, v3}}, [{source}];",
                        "st.global.v4.b32 [{destination}], {{v0, v1, v2, v3}}; }}",
                        source = in(reg32) source, destination = in(reg64) destination,
                        options(nostack));
                }
            }
            task += 256;
        }
    }
}
