// SPDX-License-Identifier: Apache-2.0
//! Derived from the NInfer BF16 tiled attention schedule (dc60e8e9).
//! Modification notice: Rust NVPTX port using a contiguous head-major V panel.
//! FP16 prompt read view. BF16 K and V remain authoritative across forwards.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod attention_prompt_ops;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Stop this GPU thread without unwinding.
    unsafe { core::arch::asm!("trap;", options(noreturn)) }
}

mod prompt {
    include!("attention_prompt.rs");

    /// # Safety
    /// As for attention_prompt_bf16. The FP16 panel is head-major and has
    /// exactly (past + rows) initialized rows per head. Null raw skips FP32 stores.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn attention_prompt_panel(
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
        if !valid_launch(rows, past, capacity, scale) {
            return;
        }
        let (block, q_head, tid) = ops::coordinates();
        let q0 = block * BR;
        // Uniform per CTA, before any barrier.
        if q_head >= Q_HEADS || q0 >= rows {
            return;
        }
        let kv_head = q_head / GROUP;
        let (lane, warp) = (tid & 31, tid >> 5);
        let (gid, lid) = (lane >> 2, lane & 3);
        let warp_row0 = warp * 16;
        let shared = ops::shared_base();
        let b = Bases::new(shared, lane, warp_row0);
        let (k_s, v_s) = (shared + TILE_BYTES, shared + 2 * TILE_BYTES);

        // SAFETY: Launch contract bounds Q rows and the visible cache prefix.
        unsafe { stage_q(shared, q, q_head, q0, rows, tid) };
        let mut acc = [[0.0_f32; 4]; 32];
        let mut state = RowState {
            m0: f32::NEG_INFINITY,
            m1: f32::NEG_INFINITY,
            l0: 0.0,
            l1: 0.0,
        };
        let tile_rows = if rows - q0 < BR { rows - q0 } else { BR };
        let max_query_abs = past + q0 + tile_rows - 1;
        let n_block_max = max_query_abs / BC + 1;
        let scale_l2 = scale * LOG2E;

        ops::commit();
        // SAFETY: Key 0 <= max_query_abs < past + rows <= capacity.
        unsafe { stage_kv(k_s, cache_k, kv_head, 0, max_query_abs, tid) };
        ops::commit();

        let qrow0 = q0 + warp_row0 + gid;
        let qrow1 = qrow0 + 8;
        let mut kb = 0;
        // A full tile ends no later than the earliest query in this CTA.
        // Tile order, QK/PV and all masked tails keep the same arithmetic.
        let complete = if q0 + BR <= rows {
            n_block_max.min((past + q0 + 1) / BC)
        } else {
            0
        };
        macro_rules! step {
            ($complete:literal) => {{
                let k0 = kb * BC;
                ops::wait_all(); // K(kb) landed (also Q and previous PV complete after barrier).
                ops::barrier();
                // SAFETY: The FP16 plane uses [head, past + rows, 256] layout.
                unsafe {
                    let base = panel.add((kv_head * (past + rows) * D) as usize);
                    stage_panel(v_s, base, k0, max_query_abs, tid);
                }
                ops::commit();

                let mut score = scores(b);
                ops::wait_all(); // V(kb) landed; this thread's chunks are visible to it.
                ops::barrier(); // QK done reading k_s; FP16 V published.
                if kb + 1 < n_block_max {
                    // SAFETY: Same bound for the next key tile.
                    unsafe { stage_kv(k_s, cache_k, kv_head, (kb + 1) * BC, max_query_abs, tid) };
                    ops::commit();
                }
                let tile = TileRows {
                    rows,
                    qrow0,
                    qrow1,
                    qabs0: if qrow0 < rows { past + qrow0 } else { 0 },
                    qabs1: if qrow1 < rows { past + qrow1 } else { 0 },
                    k0,
                    lid,
                    full: $complete,
                };
                let p = softmax_tile(&mut score, tile, &mut state, &mut acc, scale_l2);

                accumulate_values(b, &p, &mut acc);
                kb += 1;
            }};
        }
        while kb < complete {
            step!(true);
        }
        while kb < n_block_max {
            step!(false);
        }
        let out = Output {
            bf16: output,
            raw,
            rows,
            q_head,
        };
        // SAFETY: Launch contract covers both output extents; rows are bounds-checked.
        unsafe { epilogue(out, &state, &acc, qrow0, lid) };
    }

    #[inline(always)]
    unsafe fn stage_panel(dst: u32, base: *const u16, k0: u32, last: u32, tid: u32) {
        let mut chunk = tid;
        while chunk < BC * CHUNKS_PER_ROW {
            let key = chunk >> 5;
            let d = (chunk & 31) << 3;
            let address = dst + ops::swizzle(key, d);
            if k0 + key <= last {
                // SAFETY: Caller bounds every visible row of this head, 16-byte aligned.
                unsafe { ops::copy_16(address, base.add(((k0 + key) * D + d) as usize)) };
            } else {
                ops::store_zero_16(address);
            }
            chunk += THREADS;
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    struct Chunk([u32; 4]);

    /// Append unmodified K,V and make one rounded FP16 view of the live V prefix.
    /// Each warp owns 256 elements in a single head of one row.
    ///
    /// # Safety
    /// 256 threads per CTA, grid ceil((past + rows) / 2). All five arrays
    /// are disjoint and aligned to 16 bytes. Inputs cover [rows, 4, 256] BF16,
    /// each cache covers [capacity, 4, 256] with the first past rows initialized,
    /// and panel covers [4, past + rows, 256] FP16.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn attention_kv_append_panel(
        k: *const u16,
        v: *const u16,
        cache_k: *mut u16,
        cache_v: *mut u16,
        panel: *mut u16,
        rows: u32,
        past: u32,
        capacity: u32,
    ) {
        if rows == 0
            || rows > MAX_ROWS
            || capacity > MAX_CAPACITY
            || past > capacity
            || rows > capacity - past
        {
            return;
        }
        let (block, _, tid) = ops::coordinates();
        let index = block * 256 + tid;
        let row = index >> 7;
        let live = past + rows;
        if row >= live {
            return;
        }
        let head = index >> 5 & 3;
        let lane = index & 31;
        let out = (head * live + row) * CHUNKS_PER_ROW + lane;
        let cache_index = index as usize;
        // SAFETY: Each lane owns its own 16 bytes. No lane reads from the
        // portion of cache_v being written by this launch.
        let Chunk(mut words) = unsafe {
            if row < past {
                cache_v.cast::<Chunk>().add(cache_index).read()
            } else {
                let src = (index - past * 128) as usize;
                let kw = k.cast::<Chunk>().add(src).read();
                let vw = v.cast::<Chunk>().add(src).read();
                cache_k.cast::<Chunk>().add(cache_index).write(kw);
                cache_v.cast::<Chunk>().add(cache_index).write(vw);
                vw
            }
        };
        self::unroll!(PAIR in [0, 1, 2, 3] {
            let word = words[PAIR];
            words[PAIR] = ops::pack_f16x2(
                f32::from_bits(word << 16),
                f32::from_bits(word & 0xffff_0000),
            );
        });
        // SAFETY: Head-major destination index is inside the live panel.
        unsafe { panel.cast::<Chunk>().add(out as usize).write(Chunk(words)) };
    }
}
