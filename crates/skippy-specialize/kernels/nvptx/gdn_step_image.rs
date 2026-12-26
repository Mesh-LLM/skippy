// SPDX-License-Identifier: Apache-2.0
//! GDN recurrence on the [head,key,column] state, for one row or five recorded rows.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod gdn_recurrent_ninfer;
mod gdn_step_exchange;
mod gdn_step_qk;
mod prefill_small_ops;

// `gdn_recurrent_ninfer` imports `warp_sum::add_rn`. This image serves it with the
// scalar add.rn.f32 of the normalization helper.
mod warp_sum {
    pub(super) use super::prefill_small_ops::add as add_rn;
}

use core::arch::asm;
use gdn_recurrent_ninfer::{apply_gdn_transition, encode_bf16_rne, lane_value, readout};
use gdn_step_exchange::{Exchange, barrier, shared4};
use prefill_small_ops::{bf16, coordinates};

const WIDTH: usize = 128;
const KEYS: usize = 16 * WIDTH;
const OUTPUT: usize = 48 * WIDTH;
const QKV: usize = 2 * KEYS + OUTPUT;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate without unwinding on an unexpected panic.
    unsafe { asm!("trap;", options(noreturn)) }
}

struct Inputs {
    q: *mut f32,
    k: *mut f32,
    conv: *const u16,
    beta: *const u16,
    decay: *const f32,
    state: *mut f32,
    out: *mut u16,
    raw: *mut f32,
}

#[inline(always)]
unsafe fn run<const ROWS: usize, const RECORD: bool>(
    p: &Inputs,
    saved: *mut f32,
    delta: *mut f32,
    rows: u32,
) {
    const {
        assert!((ROWS == 5 && RECORD) || (ROWS == 1 && !RECORD));
    }
    let (block, thread) = coordinates();
    if rows != ROWS as u32 || block >= 48 * 8 {
        return;
    }
    let shared: u32;
    // SAFETY: Static CTA storage is 16-byte aligned for all vector accesses.
    unsafe {
        asm!(".shared .align 16 .b8 gdn_step_storage[{bytes}];",
            "mov.u32 {v}, gdn_step_storage;",
            bytes=const (gdn_step_exchange::BYTES+ROWS*gdn_step_qk::ROW_BYTES),
            v=out(reg32) shared,options(nostack));
    }
    let warp = thread as usize / 32;
    let lane = thread as usize % 32;
    let tile = block as usize % 8;
    let head = block as usize / 8;
    let start = head * WIDTH * WIDTH + tile * 16;
    let state = p.state.wrapping_add(start);
    let swap = Exchange { shared, warp, lane };
    let qk = shared + gdn_step_exchange::BYTES as u32;
    // SAFETY: Every tile covers 128 keys by 16 values, within one head.
    // The optional snapshot has exactly the same shape as the state.
    unsafe {
        swap.gather::<RECORD>(state, saved.wrapping_add(start));
        gdn_step_qk::stage::<ROWS>(
            p,
            qk,
            head / 3,
            head.is_multiple_of(3) && tile == 0,
            warp,
            lane,
        );
    }
    barrier();
    // SAFETY: Both the input rows and the incoming state are resident.
    let mut current = unsafe { swap.unpack() };
    let dv = head * WIDTH + tile * 16 + warp * 4;
    let mut row = 0;
    while row < ROWS {
        let offset = qk + (row * gdn_step_qk::ROW_BYTES + lane * 16) as u32;
        let gate = row * 48 + head;
        // SAFETY: Each row has one gate per head and a complete input V.
        let (query, key, alpha, beta, value) = {
            unsafe {
                (
                    shared4(offset),
                    shared4(offset + (WIDTH * 4) as u32),
                    *p.decay.add(gate),
                    bf16(*p.beta.add(gate)),
                    if lane < 4 {
                        bf16(*p.conv.add(row * QKV + 2 * KEYS + dv + lane))
                    } else {
                        0.0
                    },
                )
            }
        };
        let update = apply_gdn_transition::<RECORD>(&mut current, &key, value, alpha, beta);
        let attention = readout::<RECORD>(&current, &query, lane as u32);
        if lane < 4 {
            let index = row * OUTPUT + dv + lane;
            // SAFETY: Each warp is the only writer of these four outputs.
            unsafe {
                p.raw.add(index).write(attention);
                p.out.add(index).write(encode_bf16_rne(attention));
                if RECORD {
                    delta.add(index).write(lane_value(&update, lane as u32));
                }
            }
        }
        row += 1;
    }
    // SAFETY: Reverse the private transpose and publish each value once.
    unsafe {
        swap.publish(state, &current);
    }
}

/// Prepare Q/K and consume one ordinary step.
///
/// # Safety
/// Launch 384 CTAs of 128 threads. Each row has BF16 Conv[10240] aligned to
/// 4 bytes, BF16 beta[48], FP32 decay[48], FP32 Q and K outputs of 2048 each,
/// and 6144 raw FP32 and rounded BF16 outputs. State has 48 × 128 × 128 FP32
/// elements aligned to 16. All planes are disjoint and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_transition_one(
    q: *mut f32,
    k: *mut f32,
    conv: *const u16,
    beta: *const u16,
    decay: *const f32,
    state: *mut f32,
    out: *mut u16,
    raw: *mut f32,
    rows: u32,
) {
    let p = Inputs {
        q,
        k,
        conv,
        beta,
        decay,
        state,
        out,
        raw,
    };
    // SAFETY: The non-recording specialization never touches saved or delta.
    unsafe {
        run::<1, false>(&p, core::ptr::null_mut(), core::ptr::null_mut(), rows);
    }
}

/// Prepare Q/K and record five sequential steps.
///
/// # Safety
/// Use the same grid, alignment, lifetime and disjointness requirements as
/// gdn_transition_one with five rows. Saved and delta must additionally cover
/// a full aligned FP32 pre-state and the five rows of FP32 updates.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_transition_five(
    q: *mut f32,
    k: *mut f32,
    conv: *const u16,
    beta: *const u16,
    decay: *const f32,
    state: *mut f32,
    out: *mut u16,
    raw: *mut f32,
    saved: *mut f32,
    delta: *mut f32,
    rows: u32,
) {
    let p = Inputs {
        q,
        k,
        conv,
        beta,
        decay,
        state,
        out,
        raw,
    };
    // SAFETY: The fifth-row entry has two additional disjoint record planes.
    unsafe {
        run::<5, true>(&p, saved, delta, rows);
    }
}
