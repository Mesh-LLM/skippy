// SPDX-License-Identifier: Apache-2.0
//! Port of the paired 16-head, 128-token NInfer control projection at
//! dc60e8e9. The two projected matrices use the same staged token fragment.
use core::arch::asm;

pub(super) const TILES: u32 = 5120 / 64;
const X_BYTES: u32 = 128 * 64 * 2;
const W_BYTES: u32 = 16 * 64 * 2;
const STAGE: u32 = X_BYTES + 2 * W_BYTES;

pub(super) struct Operand {
    pub input: *const u16,
    pub a: *const u16,
    pub b: *const u16,
    pub rows: u32,
    pub token: u32,
    pub head: u32,
}

#[inline(always)]
fn addr(base: u32, row: u32, col: u32) -> u32 {
    base + 128 * row + 2 * (col ^ ((row & 7) << 3))
}

#[inline(always)]
unsafe fn copy(dst: u32, src: *const u16) {
    // SAFETY: Caller assigns 16 disjoint aligned bytes in this shared stage.
    unsafe {
        asm!("{{ .reg .b64 p; cvta.to.global.u64 p, {src};",
        "cp.async.cg.shared.global [{dst}], [p], 16; }}",
        src=in(reg64) src,dst=in(reg32) dst,options(nostack))
    };
}

#[inline(always)]
unsafe fn stage(t: &Operand, base: u32, tid: u32, k: u32) {
    let col = (tid % 8) * 8;
    for half in 0..2 {
        let r = tid / 8 + half * 64;
        // Padded tokens read the last valid input. Their outputs are masked.
        let row = (t.token + r).min(t.rows - 1);
        // SAFETY: k indexes a whole 64-element tile; col is a multiple of 8.
        unsafe {
            copy(
                addr(base, r, col),
                t.input.add((row * 5120 + k * 64 + col) as usize),
            )
        };
    }
    if tid < 256 {
        let r = (tid / 8) % 16;
        let start = base + X_BYTES + (tid / 128) * W_BYTES;
        let weight = if tid < 128 { t.a } else { t.b };
        // SAFETY: The first eight warps cover two 16 x 64 BF16 matrices.
        unsafe {
            copy(
                addr(start, r, col),
                weight.add(((t.head + r) * 5120 + k * 64 + col) as usize),
            )
        };
    }
}

#[inline(always)]
fn weight(addr: u32) -> [u32; 4] {
    let (a, b, c, d);
    // SAFETY: A full warp reads four 8x8 fragments of the synchronized stage.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a=out(reg32) a,b=out(reg32) b,c=out(reg32) c,d=out(reg32) d,p=in(reg32) addr,options(nostack))
    };
    [a, b, c, d]
}

#[inline(always)]
fn tokens(addr: u32) -> [u32; 2] {
    let (a, b);
    // SAFETY: The warp has one aligned shared row address per fragment row.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{a}, {b}}}, [{p}];",
        a=out(reg32) a,b=out(reg32) b,p=in(reg32) addr,options(nostack))
    };
    [a, b]
}

#[inline(always)]
fn mma(d: &mut [f32; 4], w: [u32; 4], x: [u32; 2]) {
    // SAFETY: The whole warp supplies matching ldmatrix fragments.
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ",
        "{{{d0}, {d1}, {d2}, {d3}}}, {{{w0}, {w1}, {w2}, {w3}}}, ",
        "{{{x0}, {x1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
        d0=inout(reg32) d[0],d1=inout(reg32) d[1],d2=inout(reg32) d[2],d3=inout(reg32) d[3],
        w0=in(reg32) w[0],w1=in(reg32) w[1],w2=in(reg32) w[2],w3=in(reg32) w[3],
        x0=in(reg32) x[0],x1=in(reg32) x[1],options(nomem,nostack))
    };
}

#[inline(always)]
pub(super) unsafe fn project(t: &Operand, tid: u32, split: u32, count: u32) -> [[f32; 4]; 2] {
    let smem: u32;
    // SAFETY: Two disjoint stages of 20480 bytes, at CTA scope.
    unsafe {
        asm!(".shared .align 16 .b8 ab_tensor_tiles[40960];",
        "mov.u32 {p}, ab_tensor_tiles;",p=out(reg32) smem,options(nostack))
    };
    let first = split * count;
    for i in 0..2 {
        // SAFETY: Even the shortest split has ten full K tiles.
        unsafe {
            stage(t, smem + i * STAGE, tid, first + i);
            asm!("cp.async.commit_group;", options(nostack));
        }
    }
    let (mut a, mut b) = ([0.0; 4], [0.0; 4]);
    let lane = tid % 32;
    let wr = lane % 16;
    let wc = (lane / 16) * 8;
    let xr = (tid / 32) * 8 + lane % 8;
    let xc = (lane / 8 % 2) * 8;
    for i in 0..count {
        let base = smem + (i & 1) * STAGE;
        // SAFETY: Wait for the older of two committed groups in every lane.
        unsafe { asm!("cp.async.wait_group 1; bar.sync 0;", options(nostack)) };
        let mut fragment = |col: u32| {
            let x = tokens(addr(base, xr, xc + col));
            let w = addr(base + X_BYTES, wr, wc + col);
            mma(&mut a, weight(w), x);
            mma(&mut b, weight(w + W_BYTES), x);
        };
        fragment(0);
        fragment(16);
        fragment(32);
        fragment(48);
        // SAFETY: No warp overwrites a stage still being read. Empty commits
        // keep the wait_group distance valid through the final drain.
        unsafe {
            asm!("bar.sync 0;", options(nostack));
            if i + 2 < count {
                stage(t, base, tid, first + i + 2);
            }
            asm!("cp.async.commit_group;", options(nostack));
        }
    }
    [a, b]
}
