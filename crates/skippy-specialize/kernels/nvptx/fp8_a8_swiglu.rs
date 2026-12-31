// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu and
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh.
// Modification notice: Rust NVPTX fusion of two A8 mainloops (gate and up as separate E4M3
// tensors, 64x128x128 tile, 64 output channels per CTA) with the SwiGLU epilogue, issuing the
// block-scaled `kind::mxf8f6f4` MMA at unit UE8M0 scales; gate and up scale exactly as the A8
// projection, `x / (1 + expf(-x))` uses ex2.approx.f32 for expf, and silu(gate) * up rounds
// once to BF16 through a 64x64 shared tile (row stride 72).
use crate::fp8_a8_mma::{self as mma, Layout, swizzle};
use core::arch::asm;

/// BF16 row stride in elements (64 channels + 8 padding), as NInfer's `rows + 8`.
const STRIDE: u32 = 72;

include!("fp8_a8_swiglu_math.rs");

/// Widen the BF16 scale at `channel`.
///
/// # Safety
/// `scales + channel` is a readable, aligned BF16 element.
#[inline(always)]
pub(crate) unsafe fn bf16_weight(scales: *const u16, channel: u32) -> f32 {
    // SAFETY: Forwarded from the caller; BF16 widens by a 16-bit shift.
    f32::from_bits(u32::from(unsafe { *scales.add(channel as usize) }) << 16)
}

#[derive(Clone, Copy)]
struct Tile {
    a: *const u8,
    gate_w: *const u8,
    up_w: *const u8,
    m: u32,
    k: u32,
    token_begin: u32,
    channel_begin: u32,
    thread: u32,
    shared: u32,
}

impl Tile {
    /// Stage K128 tile `tile_k`: warp block `local / 32` owns channels
    /// `channel_begin + 16 * block + 0..16`, its rows 0..16 gate and 16..32 up (NInfer
    /// `SwiGluTokenMajorMmaRows::weight_row`).
    ///
    /// # Safety
    /// `stage` in 0..2, `tile_k < k/128`, aligned full matrices and `channel_begin + 64 <= n`.
    #[inline(always)]
    unsafe fn stage(self, stage: u32, tile_k: u32) {
        let mut task = self.thread;
        while task < 1536 {
            let (pointer, base, row, global_row, valid) = if task < 512 {
                let row = task / 8;
                let token = self.token_begin + row;
                (
                    self.a,
                    self.shared + stage * 8192,
                    row,
                    if token < self.m { token } else { 0 },
                    token < self.m,
                )
            } else {
                let row = (task - 512) / 8;
                let within = row % 32;
                let pointer = if within >= 16 { self.up_w } else { self.gate_w };
                let channel = self.channel_begin + (row / 32) * 16 + within % 16;
                (
                    pointer,
                    self.shared + 16384 + stage * 16384,
                    row,
                    channel,
                    true,
                )
            };
            let byte = (task & 7) * 16;
            let destination = base + row * 128 + swizzle(row, byte);
            // SAFETY: Invalid tokens use row zero's in-allocation source with zero fill.
            let source = unsafe {
                pointer.add(
                    (u64::from(global_row) * u64::from(self.k) + u64::from(tile_k * 128 + byte))
                        as usize,
                )
            };
            let bytes = if valid { 16_u32 } else { 0_u32 };
            // SAFETY: Unique aligned shared vectors and aligned readable global sources.
            unsafe {
                asm!(
                    "cvta.to.global.u64 {global}, {source};",
                    "cp.async.cg.shared.global [{destination}], [{global}], 16, {bytes};",
                    global = out(reg64) _, source = in(reg64) source,
                    destination = in(reg32) destination, bytes = in(reg32) bytes,
                    options(nostack),
                );
            }
            task += 256;
        }
        // SAFETY: Every thread commits one group for this complete stage.
        unsafe { asm!("cp.async.commit_group;", options(nostack)) };
    }
}

struct Output {
    row_scales: *const f32,
    gate_scales: *const u16,
    up_scales: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    shared: u32,
    token_begin: u32,
    channel_begin: u32,
    lane: u32,
    warp_token: u32,
    warp_row: u32,
}

impl Output {
    #[inline(always)]
    unsafe fn pair(
        &self,
        [token_local, column_local]: [u32; 2],
        acc: [[f32; 2]; 2],
        weights: [[f32; 2]; 2],
    ) {
        let token = self.token_begin + token_local;
        let (v0, v1) = if token < self.m {
            // SAFETY: Guarded token keeps the row scale in bounds.
            let activation = unsafe { *self.row_scales.add(token as usize) };
            let v0 = swiglu(
                acc[0][0],
                acc[1][0],
                activation,
                [weights[0][0], weights[1][0]],
            );
            let v1 = swiglu(
                acc[0][1],
                acc[1][1],
                activation,
                [weights[0][1], weights[1][1]],
            );
            (v0, v1)
        } else {
            (0.0, 0.0)
        };
        let destination = self.shared + (token_local * STRIDE + column_local) * 2;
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

    /// Stage row fragment `ROW` (channels `16*warp_row + ROW*8 + 0..8`) of token tile `TOKEN`:
    /// `gate` holds the gate accumulators and `up` those of the same channels.
    ///
    /// # Safety
    /// Every MMA read retired; each lane owns distinct pairs; `channel_begin + 64 <= n`.
    #[inline(always)]
    unsafe fn stage<const TOKEN: u32, const ROW: u32>(&self, gate: [f32; 4], up: [f32; 4]) {
        let token = self.warp_token * 32 + TOKEN * 16 + (self.lane >> 2);
        let column = self.warp_row * 16 + ROW * 8 + 2 * (self.lane & 3);
        let channel = self.channel_begin + column;
        // SAFETY: channel and channel + 1 are inside the admitted n for both scale vectors.
        let weights = unsafe {
            [
                [
                    bf16_weight(self.gate_scales, channel),
                    bf16_weight(self.gate_scales, channel + 1),
                ],
                [
                    bf16_weight(self.up_scales, channel),
                    bf16_weight(self.up_scales, channel + 1),
                ],
            ]
        };
        // SAFETY: Forward the caller's disjoint-ownership contract.
        unsafe {
            self.pair(
                [token, column],
                [[gate[0], gate[1]], [up[0], up[1]]],
                weights,
            );
            self.pair(
                [token + 8, column],
                [[gate[2], gate[3]], [up[2], up[3]]],
                weights,
            );
        }
    }

    /// # Safety
    /// A CTA barrier separates all `stage` calls from this call; `out` covers m*n BF16,
    /// 16-byte aligned, and `n % 64 == 0`.
    #[inline(always)]
    unsafe fn finish(&self, thread: u32) {
        let mut task = thread;
        while task < 512 {
            let token_local = task / 8;
            let vector = task % 8;
            let token = self.token_begin + token_local;
            if token < self.m {
                let source = self.shared + token_local * STRIDE * 2 + vector * 16;
                let index = u64::from(token) * u64::from(self.n)
                    + u64::from(self.channel_begin + vector * 8);
                // SAFETY: A full in-range 8-channel vector inside the m * n output.
                let destination = unsafe { self.out.add(index as usize) };
                // SAFETY: 144-byte rows keep shared reads 16-byte aligned; distinct vectors.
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

/// Fused FP8 A8 gate/up GEMM with SwiGLU, NInfer's 64x128x128 schedule on two cp.async
/// stages and the block-scaled MMA at unit scales.
///
/// `out[t * n + c] = bf16_rne(silu(g) * u)` with `g = (acc_gate * row_scales[t]) *
/// gate_scale[c]` and `u = (acc_up * row_scales[t]) * up_scale[c]`, all `mul.rn.f32`.
///
/// # Safety
/// SM120a. Grid `[n/64 * ceil(m/64),1,1]`, block `[256,1,1]`, 49,152 static shared bytes.
/// Returns CTA-uniformly unless `9 <= m <= 2048` and `(n, k) == (17408, 5120)`. `a` covers
/// row-major E4M3FN `[m,k]`; `gate_w` and `up_w` each `[n,k]`; all 16-byte aligned and finite.
/// `row_scales` covers m FP32, `gate_scales` and `up_scales` n BF16 each; `out` m*n BF16,
/// 16-byte aligned. All allocations are disjoint and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_swiglu_prefill_mxf8(
    a: *const u8,
    gate_w: *const u8,
    gate_scales: *const u16,
    up_w: *const u8,
    up_scales: *const u16,
    row_scales: *const f32,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
) {
    if !(9..=2048).contains(&m) || n != 17408 || k != 5120 {
        return;
    }
    let (thread, block, shared) = mma::coordinates();
    let token_tiles = m.div_ceil(64);
    // TokenFast raster, as in the pinned instance; a row tile covers 64 output channels.
    let token_begin = (block % token_tiles) * 64;
    let channel_begin = (block / token_tiles) * 64;
    if channel_begin >= n {
        return;
    }
    let tile = Tile {
        a,
        gate_w,
        up_w,
        m,
        k,
        token_begin,
        channel_begin,
        thread,
        shared,
    };
    // SAFETY: k = 5120 gives at least two complete K128 tiles; channel_begin + 64 <= n.
    unsafe {
        tile.stage(0, 0);
        tile.stage(1, 1);
    }
    let lane = thread & 31;
    let warp = thread / 32;
    let layout = Layout {
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    let mut acc = [[0.0_f32; 4]; 8];
    let tiles_k = k / 128;
    for tile_k in 0..tiles_k {
        mma::wait(tile_k + 2 <= tiles_k);
        mma::barrier();
        let activation = shared + (tile_k & 1) * 8192;
        mma::stage(
            &mut acc,
            &layout,
            activation,
            shared + 16384 + (tile_k & 1) * 16384,
        );
        mma::barrier();
        if tile_k + 2 < tiles_k {
            // SAFETY: Readers have finished; the recycled stage receives a full K tile.
            unsafe { tile.stage(tile_k & 1, tile_k + 2) };
        }
    }
    let output = Output {
        row_scales,
        gate_scales,
        up_scales,
        out,
        m,
        n,
        shared,
        token_begin,
        channel_begin,
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    // Accumulator index = token * 4 + row fragment; fragments 0..2 are gate and 2..4 the up
    // rows of the same channels, so gate and up meet in the same thread.
    // SAFETY: Each lane owns distinct pairs; M tails are guarded; channels are in range.
    unsafe {
        output.stage::<0, 0>(acc[0], acc[2]);
        output.stage::<0, 1>(acc[1], acc[3]);
        output.stage::<1, 0>(acc[4], acc[6]);
        output.stage::<1, 1>(acc[5], acc[7]);
    }
    mma::barrier();
    // SAFETY: All BF16 pairs are staged; vector stores guard the public token extent.
    unsafe { output.finish(thread) };
}
