// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' dc60e8e94c3562386389b3ded024223e7000ffd1,
// src/ops/linear_attention/gated_delta_net/recurrence/chunked/chunk_prepare.cuh.
// Modified for a single sequence, 16 grouped Q/K heads, 48 BF16 beta heads,
// packed convolution rows and Skippy's single reusable workspace.
use super::{
    CONTROL_BYTES, GROUP, K, KEY_PREFIX, KEYS, MQK, PREFIX, QK_BYTES, QUERY_PREFIX, ROWS, STRIDE,
    SUFFIX, VALUES, WIDTH, fragment, ptx::*, vector,
};
use core::arch::asm;

const QS: u32 = QK_BYTES;
const KS: u32 = QS + ROWS * 4;
const KK: u32 = KS + ROWS * 4;
const QK: u32 = KK + ROWS * ROWS * 4;
const LOG: u32 = QK + ROWS * ROWS * 4;
const BETA: u32 = LOG + 2 * ROWS * 4;
const LOWER: u32 = BETA + 2 * ROWS * 4;
const BYTES: u32 = LOWER + 2 * ROWS * ROWS * 4;

#[inline(always)]
fn shared() -> u32 {
    let base;
    // SAFETY: Each block has a separate 16-byte-aligned workspace.
    unsafe {
        asm!(".shared .align 16 .b8 chunk16_prep[{size}];",
            "mov.u32 {base}, chunk16_prep;",
            size=const BYTES, base=out(reg32) base, options(nostack));
    }
    base
}

#[inline(always)]
fn scaled(words: [u32; 4]) -> ([u32; 4], f32) {
    let mut sum = 0.0;
    for pair in words {
        let a = decode_bf16(pair as u16);
        let b = f32::from_bits(pair & 0xffff_0000);
        sum = fma_rn(a, a, sum);
        sum = fma_rn(b, b, sum);
    }
    let inverse = norm_inverse(sum).to_bits();
    // Scale only the exponent in BF16. The remaining FP32 factor is applied
    // to Gram entries, state products and the suffix of the rank-16 update.
    let power = f32::from_bits(inverse & 0x7f80_0000);
    let mantissa = f32::from_bits((inverse & 0x007f_ffff) | 0x3f80_0000);
    let scaled = words.map(|pair| {
        pack_bf16x2(
            decode_bf16(pair as u16) * power,
            f32::from_bits(pair & 0xffff_0000) * power,
        )
    });
    (scaled, mantissa)
}

struct Tile {
    sm: u32,
    thread: u32,
    head: u32,
    start: u32,
    length: u32,
}

impl Tile {
    #[inline(always)]
    unsafe fn normalize(&self, conv: *const u16, packet: *mut u8) {
        let row = self.thread / 16;
        let col = (self.thread & 15) * 8;
        let (q, k) = if row < self.length {
            let offset = (self.start + row) * STRIDE + self.head * WIDTH + col;
            // SAFETY: This row exists and both vector offsets are multiples of eight words.
            unsafe {
                (
                    load_vector(conv.add(offset as usize)),
                    load_vector(conv.add((offset + KEYS * WIDTH) as usize)),
                )
            }
        } else {
            ([0; 4], [0; 4])
        };
        let (q, qs) = scaled(q);
        let (k, ks) = scaled(k);
        if col == 0 {
            st_shared_f32(self.sm + QS + 4 * row, qs);
            st_shared_f32(self.sm + KS + 4 * row, ks);
        }
        let offset = vector(row, col);
        st_shared_v4_u32(self.sm + offset, q);
        st_shared_v4_u32(self.sm + K + offset, k);
        // SAFETY: Each lane owns one aligned 16-byte run in each packed plane.
        unsafe {
            st_global_v4_u32(packet.add(offset as usize), q);
            st_global_v4_u32(packet.add((K + offset) as usize), k);
        }
    }

    /// Warps 0–1 compute KKᵀ, warps 2–3 compute QKᵀ once per Q/K head.
    #[inline(always)]
    fn gram(&self) {
        let warp = self.thread / 32;
        let lane = self.thread & 31;
        if warp >= 4 {
            return;
        }
        let query = warp >= 2;
        let first = (warp & 1) * 8;
        let left = self.sm + if query { 0 } else { K };
        let score = self.sm + if query { QK } else { KK };
        let scale = self.sm + if query { QS } else { KS };
        let mut acc = [0.0; 4];
        unroll8!(I, {
            let k = I as u32 * 16;
            let a = ldmatrix_x4(left + vector(lane & 15, k + (lane >> 4) * 8));
            let b =
                ldmatrix_x2(self.sm + K + vector(first + (lane & 7), k + ((lane >> 3) & 1) * 8));
            acc = mma_bf16(acc, a, b);
        });
        for (i, value) in acc.into_iter().enumerate() {
            let row = lane / 4 + (i as u32 / 2) * 8;
            let col = first + (lane & 3) * 2 + i as u32 % 2;
            let product =
                value * ld_shared_f32(scale + 4 * row) * ld_shared_f32(self.sm + KS + 4 * col);
            st_shared_f32(score + 4 * (row * ROWS + col), product);
        }
    }
}

struct Gate {
    sm: u32,
    log: u32,
    beta: u32,
    lower: u32,
    control: *mut u8,
    lane: u32,
}

impl Gate {
    #[inline(always)]
    unsafe fn write(&self, offset: u32, x: f32) {
        // SAFETY: The caller owns the aligned element in this head's control packet.
        unsafe { self.control.add(offset as usize).cast::<f32>().write(x) }
    }

    #[inline(always)]
    unsafe fn prefix(&self, mut log: f32, beta: f32) {
        let row = self.lane;
        for shift in 0..4 {
            let stride = 1 << shift;
            let previous = shfl_up_16(log, stride);
            if row >= stride {
                log += previous;
            }
        }
        st_shared_f32(self.log + 4 * row, log);
        st_shared_f32(self.beta + 4 * row, beta);
        let prefix = exp2_approx(log * core::f32::consts::LOG2_E);
        let last = shfl_idx_16(log, ROWS - 1);
        let suffix = exp2_approx((last - log) * core::f32::consts::LOG2_E);
        let key = ld_shared_f32(self.sm + KS + 4 * row);
        let query = ld_shared_f32(self.sm + QS + 4 * row);
        // SAFETY: Only lanes 0–15 of the live head's first warp enter here.
        unsafe {
            self.write(PREFIX + 4 * row, prefix);
            self.write(SUFFIX + 4 * row, suffix * key);
            self.write(KEY_PREFIX + 4 * row, prefix * key);
            self.write(QUERY_PREFIX + 4 * row, prefix * query);
        }
    }

    #[inline(always)]
    unsafe fn products(&self, row: u32, col: u32) {
        let element = 4 * (row * ROWS + col);
        let decay = if row >= col {
            let gap = ld_shared_f32(self.log + 4 * row) - ld_shared_f32(self.log + 4 * col);
            exp2_approx(gap * core::f32::consts::LOG2_E)
        } else {
            0.0
        };
        let lower = if row > col {
            ld_shared_f32(self.beta + 4 * row) * ld_shared_f32(self.sm + KK + element) * decay
        } else {
            0.0
        };
        st_shared_f32(self.lower + element, lower);
        let dot = ld_shared_f32(self.sm + QK + element);
        // SAFETY: The fragment mapping is bijective for each 16x16 plane.
        unsafe { self.write(MQK + fragment(row, col), dot * decay) };
    }

    #[inline(always)]
    unsafe fn solve(&self, row: u32, col: u32) {
        let mut v = if row == col { 1.0 } else { 0.0 };
        let mask = 0xffff_u32 << (self.lane & 16);
        for j in (1..=row).rev() {
            let coeff = coefficient(v, j, mask);
            v = fma_rn(-coeff, ld_shared_f32(self.lower + 4 * (j * ROWS + col)), v);
        }
        let result = v * ld_shared_f32(self.beta + 4 * col);
        // SAFETY: Same ownership as products, in the disjoint solve plane.
        unsafe { self.write(fragment(row, col), result) }
    }
}

/// Prepare one swizzled Q/K packet and three independent gate packets per CTA.
///
/// # Safety
/// Launch ceil(rows/16)*16 blocks of 256 threads, 16..=2048 rows. The convolution
/// holds aligned BF16 [rows,80,128]. Beta and log decay are [rows,48] BF16 and
/// FP32. The disjoint 16-byte-aligned workspace covers ceil(rows/16)*241664
/// bytes. Inputs must be finite, and all allocations live through the drain.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk16_prepare(
    conv: *const u16,
    beta: *const u16,
    log_decay: *const f32,
    workspace: *mut u8,
    rows: u32,
) {
    let thread = thread_x();
    let block = block_x();
    let chunk = block / KEYS;
    let chunks = rows.div_ceil(ROWS);
    #[allow(
        clippy::manual_range_contains,
        reason = "Range containment changes the row offset and comparison in the chunk preparation PTX."
    )]
    if rows < ROWS || rows > 2048 || chunk >= chunks {
        // SAFETY: Invalid geometry cannot touch a tensor.
        unsafe { asm!("trap;", options(noreturn)) }
    }
    let start = chunk * ROWS;
    let tile = Tile {
        sm: shared(),
        thread,
        head: block % KEYS,
        start,
        length: (rows - start).min(ROWS),
    };
    let qk_offset = (tile.head * chunks + chunk) * QK_BYTES;
    // SAFETY: One disjoint Q/K packet belongs to this block.
    unsafe { tile.normalize(conv, workspace.add(qk_offset as usize)) };
    bar_sync();
    tile.gram();
    // Two 128-thread heads followed by one 256-thread head. All threads
    // perform products and solves on both passes, so the optimizer need
    // not clone an aligned CTA barrier onto an inactive half-block path.
    const { assert!(GROUP == 3 && ROWS == 16) }
    for group in 0..2 {
        let paired = group == 0;
        let workers = if paired { 128 } else { 256 };
        let h = thread / workers;
        let lane = thread % workers;
        let row = lane / ROWS;
        let col = lane % ROWS;
        let head = tile.head * GROUP + group * 2 + h;
        let offset = KEYS * chunks * QK_BYTES + (head * chunks + chunk) * CONTROL_BYTES;
        let gate = Gate {
            sm: tile.sm,
            log: tile.sm + LOG + h * ROWS * 4,
            beta: tile.sm + BETA + h * ROWS * 4,
            lower: tile.sm + LOWER + h * ROWS * ROWS * 4,
            lane,
            // SAFETY: group * 2 + h is 0 or 1 on the first pass and 2 on the last.
            control: unsafe { workspace.add(offset as usize) },
        };
        if lane < ROWS {
            let (g, b) = if lane < tile.length {
                let i = ((start + lane) * VALUES + head) as usize;
                // SAFETY: A live row and value head index the time-major gate planes.
                unsafe { (*log_decay.add(i), decode_bf16(*beta.add(i))) }
            } else {
                (0.0, 0.0)
            };
            // SAFETY: First half-warp writes the gate prefix and suffix arrays.
            unsafe { gate.prefix(g, b) }
        }
        bar_sync();
        // SAFETY: All Gram and prefix writes complete. Each 16x16 plane
        // has exactly one writer per cell in either thread partition.
        unsafe {
            gate.products(row, col);
            if paired {
                gate.products(row + 8, col);
            }
        }
        bar_sync();
        // SAFETY: Lower triangular matrix ready. Each half-warp solves
        // its own rows, with the same sixteen columns in the same lanes.
        unsafe {
            gate.solve(row, col);
            if paired {
                gate.solve(row + 8, col);
            }
        }
        bar_sync();
    }
}
