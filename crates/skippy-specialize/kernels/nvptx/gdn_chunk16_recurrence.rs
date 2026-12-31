// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' dc60e8e94c3562386389b3ded024223e7000ffd1,
// src/ops/linear_attention/gated_delta_net/recurrence/chunked/chunk_recurrence.cuh.
// Rust NVPTX port of the DV=32 register-direct route, FP32 [head,key,value]
// in-place state.
use super::{
    DV, K, KEY_PREFIX, MQK, PREFIX, QK_BYTES, QUERY_PREFIX, ROWS, SUFFIX, VALUES, WIDTH,
    pipeline::{CONSUMERS, Ring, Source, VALUE},
    ptx::*,
    vector,
};
use core::arch::asm;

type Fragment = [f32; 4];
type State = [Fragment; 8];
const SCALE: f32 = core::f32::consts::FRAC_1_SQRT_2 / 8.0;

#[inline(always)]
fn pairs(values: Fragment) -> [u32; 2] {
    [
        pack_bf16x2(values[0], values[1]),
        pack_bf16x2(values[2], values[3]),
    ]
}

/// The native reference passes the FP32 bit patterns straight to TF32 MMA.
#[inline(always)]
fn triangular(mut acc: Fragment, right: Fragment, matrix: u32, lane: u32) -> Fragment {
    let mut product = |k: u32, b: [u32; 2]| {
        let a = ld_shared_v4_u32(matrix + (k * 32 + lane) * 16);
        acc = mma_tf32(acc, a, b);
    };
    product(0, transpose_fp32(right[0], right[1]));
    product(1, transpose_fp32(right[2], right[3]));
    acc
}

#[inline(always)]
fn project(state: &State, stage: u32, lane: u32) -> [Fragment; 2] {
    let mut prediction = [0.0; 4];
    let mut history = [0.0; 4];
    unroll8!(I, {
        let offset = vector(lane & 15, I as u32 * 16 + (lane >> 4) * 8);
        let k = ldmatrix_x4(stage + K + offset);
        let q = ldmatrix_x4(stage + offset);
        let packed = pairs(state[I]);
        let b = packed.map(transpose);
        prediction = mma_bf16(prediction, k, b);
        history = mma_bf16(history, q, b);
    });
    [prediction, history]
}

#[inline(always)]
fn row_scale(control: u32, row: u32) -> Fragment {
    let first = ld_shared_f32(control + row * 4);
    let second = ld_shared_f32(control + (row + 8) * 4);
    [first, first, second, second]
}

#[inline(always)]
fn scaled(values: Fragment, scale: Fragment) -> Fragment {
    core::array::from_fn(|i| values[i] * scale[i])
}

#[inline(always)]
fn update(state: &mut State, stage: u32, delta: Fragment, lane: u32) {
    let control = stage + QK_BYTES;
    let decay = ld_shared_f32(control + PREFIX + 4 * (ROWS - 1));
    let update = scaled(delta, row_scale(control + SUFFIX, lane / 4));
    let packed = pairs(update);
    let b = packed.map(transpose);
    unroll8!(I, {
        let row = (lane & 7) + (lane >> 4) * 8;
        let col = I as u32 * 16 + ((lane >> 3) & 1) * 8;
        let keys = ldmatrix_x4_t(stage + K + vector(row, col));
        let damped = state[I].map(|x| x * decay);
        state[I] = mma_bf16(damped, keys, b);
    });
}

struct Consumer {
    lane: u32,
    column: u32,
    state: *mut f32,
    output: *mut u16,
    rows: u32,
}

impl Consumer {
    #[inline(always)]
    fn residual(&self, stage: u32, prediction: Fragment) -> Fragment {
        let row = self.lane / 4;
        let key = row_scale(stage + QK_BYTES + KEY_PREFIX, row);
        let src = stage + VALUE + (row * DV + self.column) * 2;
        let v0 = ld_shared_u32(src);
        let v1 = ld_shared_u32(src + 8 * DV * 2);
        [
            fma_rn(-key[0], prediction[0], decode_bf16(v0 as u16)),
            fma_rn(-key[1], prediction[1], f32::from_bits(v0 & 0xffff_0000)),
            fma_rn(-key[2], prediction[2], decode_bf16(v1 as u16)),
            fma_rn(-key[3], prediction[3], f32::from_bits(v1 & 0xffff_0000)),
        ]
    }

    #[inline(always)]
    unsafe fn write_output(&self, chunk: u32, output: Fragment) {
        let first = chunk * ROWS + self.lane / 4;
        let values = pairs(output.map(|v| v * SCALE));
        let store = |token: u32, pair: u32| {
            if token < self.rows {
                // SAFETY: One writer per live row and pair. All columns are even.
                unsafe { st_global_b32(self.output.add((token * VALUES * WIDTH) as usize), pair) }
            }
        };
        store(first, values[0]);
        store(first + 8, values[1]);
    }

    #[inline(always)]
    unsafe fn run(&self, ring: Ring) {
        let row = self.lane / 4;
        let mut state = [[0.0; 4]; 8];
        // SAFETY: Each lane owns two columns in two rows of each state fragment.
        unsafe {
            unroll8!(I, {
                let base = self.state.add((I * 16 + row as usize) * WIDTH as usize);
                let [a, b] = ld_global_v2_f32(base);
                let [c, d] = ld_global_v2_f32(base.add(8 * WIDTH as usize));
                state[I] = [a, b, c, d];
            });
        }
        for chunk in 0..self.rows.div_ceil(ROWS) {
            let stage = ring.acquire(chunk);
            let control = stage + QK_BYTES;
            let [prediction, history] = project_state(&state, stage, self.lane);
            let residual = self.residual(stage, prediction);
            let delta = triangular([0.0; 4], residual, control, self.lane);
            let initial = scaled(history, row_scale(control + QUERY_PREFIX, row));
            let out = triangular(initial, delta, control + MQK, self.lane);
            // SAFETY: This thread's unique output elements are bounded by self.rows.
            unsafe { self.write_output(chunk, out) }
            update_state(&mut state, stage, delta, self.lane);
            ring.release(chunk);
        }
        // SAFETY: Only this consumer owns these columns, all their reads are complete.
        unsafe {
            unroll8!(I, {
                let base = self.state.add((I * 16 + row as usize) * WIDTH as usize);
                let [a, b, c, d] = state[I];
                st_global_v2_f32(base, [a, b]);
                st_global_v2_f32(base.add(8 * WIDTH as usize), [c, d]);
            });
        }
    }
}

#[inline(always)]
unsafe fn recurrent(
    workspace: *const u8,
    conv: *const u16,
    state: *mut f32,
    out: *mut u16,
    rows: u32,
) {
    let block = block_x();
    let thread = thread_x();
    let warp = thread / 32;
    let lane = thread & 31;
    let head = block / (WIDTH / DV);
    #[allow(
        clippy::manual_range_contains,
        reason = "Range containment changes the row offset and comparison in all three recurrence PTX entries."
    )]
    if head >= VALUES || rows < ROWS || rows > 2048 {
        // SAFETY: Invalid geometry cannot access tensors.
        unsafe { asm!("trap;", options(noreturn)) }
    }
    let column = block % (WIDTH / DV) * DV;
    let ring = Ring::new(thread);
    // SAFETY: The single producer and four consumers share only the packet ring.
    // Each consumer lane starts on an aligned pair in its own value stripe.
    unsafe {
        if warp == CONSUMERS {
            ring.produce(
                &Source {
                    workspace,
                    conv,
                    head,
                    column,
                    rows,
                },
                lane,
            );
        } else {
            let local = warp * 8 + (lane & 3) * 2;
            let col = column + local;
            let consumer = Consumer {
                lane,
                column: local,
                state: state.add((head * WIDTH * WIDTH + col) as usize),
                output: out.add((head * WIDTH + col) as usize),
                rows,
            };
            consumer.run(ring);
        }
    }
    bar_sync();
}

/// Apply all prepared packets to the model's in-place master state.
///
/// # Safety
/// Launch 192 CTAs of 160 threads for 16..=2048 rows. Workspace and
/// convolution inputs must match the completed prepare call. The
/// disjoint state is aligned FP32 [48,128,128], output aligned BF16
/// [rows,48,128]. All allocations must remain live through the drain.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk16_recurrence(
    workspace: *const u8,
    conv: *const u16,
    state: *mut f32,
    out: *mut u16,
    rows: u32,
) {
    // SAFETY: The public entry inherits the internal contract exactly.
    unsafe { recurrent(workspace, conv, state, out, rows) }
}
