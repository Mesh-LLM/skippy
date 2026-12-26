// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer BF16 causal prompt attention at dc60e8e9. Same full-tile
// arithmetic as the aligned panel, shared across CTA orders.
include!("attention_prompt.rs");
include!("attention_aligned_fragments.rs");

const _: () = assert!(BR == BC && BR == 64 && THREADS / CHUNKS_PER_ROW == 4);

#[inline(always)]
fn panel_scores(b: Bases) -> [[f32; 4]; 8] {
    let mut score = [[0.0_f32; 4]; 8];
    self::unroll!(K in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15] {
        const HI: u32 = (K as u32 / 4) * 128;
        const LO: u32 = (K as u32 % 4) * 32;
        let q = ops::swizzle_address(b.q, LO, b.q_as, b.q_r);
        let k = ops::swizzle_address(b.k, LO, b.k_as, b.k_r);
        let a = panel_matrix::<HI,false>(q);
        self::unroll!(N in [0,2,4,6] {
            let v=panel_matrix::<{N as u32 * 4096 + HI},false>(k);
            ops::mma_bf16(&mut score[N],a,v[0],v[1]);
            ops::mma_bf16(&mut score[N+1],a,v[2],v[3]);
        });
    });
    score
}

/// Copy one full tile using two alternating swizzle addresses. Each warp
/// reads rows w, w+4, w+8, ... w+60. The swizzle repeats after eight rows.
///
/// # Safety
/// `src` points at the first of 64 initialized rows, STRIDE elements
/// apart. All 128 threads participate and dst is a complete shared tile.
#[inline(always)]
unsafe fn copy_tile<const STRIDE: u32>(dst: u32, src: *const u16, tid: u32) {
    let row = tid >> 5;
    let d = (tid & 31) << 3;
    let first = dst + ops::swizzle(row, d);
    let second = dst + ops::swizzle(row + 4, d);
    // SAFETY: One aligned 16-byte segment per lane in this warp's row.
    let origin = unsafe { src.add((row * STRIDE + d) as usize) };
    self::unroll!(I in [0, 1, 2, 3, 4, 5, 6, 7] {
        // SAFETY: The largest source and destination row is 3 + 4 + 7*8.
        // Each source is 16-byte aligned and every destination has one writer.
        unsafe {
            core::arch::asm!(
                "cvta.to.global.u64 {g}, {origin};",
                "cp.async.cg.shared.global [{lo}+{s}], [{g}+{a}], 16;",
                "cp.async.cg.shared.global [{hi}+{s}], [{g}+{b}], 16;",
                g = out(reg64) _,
                origin = in(reg64) origin as u64,
                lo = in(reg32) first,
                hi = in(reg32) second,
                s = const (I as u32 * 8 * ops::ROW_BYTES),
                a = const (I as u32 * 8 * STRIDE * 2),
                b = const ((I as u32 * 8 + 4) * STRIDE * 2),
                options(nostack),
            )
        };
    });
}

/// # Safety
/// Each exported reader must enforce the full tile ABI described at its entry.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the aligned and balanced PTX entries' panel operands in identical ABI order."
)]
unsafe fn read_panel(
    q: *const u16,
    cache_k: *const u16,
    panel: *const u16,
    output: *mut u16,
    raw: *mut f32,
    rows: u32,
    past: u32,
    capacity: u32,
    scale: f32,
) {
    if !valid_launch(rows, past, capacity, scale) || !(rows | past).is_multiple_of(BR) {
        return;
    }
    let (x, y, tid) = ops::coordinates();
    let blocks = rows / BR;
    if x >= blocks || y >= Q_HEADS {
        return;
    }
    let index = order(y * blocks + x, rows, past);
    let q_head = index % Q_HEADS;
    let q0 = (blocks - 1 - index / Q_HEADS) * BR;
    let kv = q_head / GROUP;
    let lane = tid & 31;
    let warp_row = (tid >> 5) * 16;
    let qrow0 = q0 + warp_row + (lane >> 2);
    let lid = lane & 3;
    let shared = ops::shared_base();
    let b = Bases::new(shared, lane, warp_row);
    let (keys, values) = (shared + TILE_BYTES, shared + 2 * TILE_BYTES);
    let terminal = (past + q0) / BC;

    // SAFETY: The aligned extent always has this Q tile and the first
    // K tile. Only initialized rows of the selected KV head are read.
    unsafe {
        copy_tile::<{ Q_HEADS * D }>(shared, q.add(((q0 * Q_HEADS + q_head) * D) as usize), tid);
        ops::commit();
        copy_tile::<{ KV_HEADS * D }>(keys, cache_k.add((kv * D) as usize), tid);
        ops::commit();
    }
    let scale_l2 = scale * LOG2E;
    let mut acc = [[0.0_f32; 4]; 32];
    let mut state = RowState {
        m0: f32::NEG_INFINITY,
        m1: f32::NEG_INFINITY,
        l0: 0.0,
        l1: 0.0,
    };
    macro_rules! step {
        ($kb:expr, $full:literal) => {{
            let k0 = $kb * BC;
            ops::wait_all();
            ops::barrier(); // K ready and every previous PV reader finished.
            // SAFETY: The final key row of every tile is strictly below past+rows.
            unsafe {
                let source = panel.add(((kv * (past + rows) + k0) * D) as usize);
                copy_tile::<D>(values, source, tid);
            }
            ops::commit();
            let mut score = panel_scores(b);
            ops::wait_all();
            ops::barrier(); // V ready and every QK reader finished.
            if $full {
                // SAFETY: Exactly one or more complete key tiles follow this one.
                unsafe {
                    let source = cache_k.add((((k0 + BC) * KV_HEADS + kv) * D) as usize);
                    copy_tile::<{ KV_HEADS * D }>(keys, source, tid);
                }
                ops::commit();
            }
            let tile = TileRows {
                rows,
                qrow0,
                qrow1: qrow0 + 8,
                qabs0: past + qrow0,
                qabs1: past + qrow0 + 8,
                k0,
                lid,
                full: $full,
            };
            let p = softmax_tile(&mut score, tile, &mut state, &mut acc, scale_l2);
            panel_values::<16>(b, &p, &mut acc);
        }};
    }
    for kb in 0..terminal {
        step!(kb, true);
    }
    step!(terminal, false);
    let out = Output {
        bf16: output,
        raw,
        rows,
        q_head,
    };
    // SAFETY: The grid partitions all valid row and head slices.
    unsafe { epilogue(out, &state, &acc, qrow0, lid) };
}
