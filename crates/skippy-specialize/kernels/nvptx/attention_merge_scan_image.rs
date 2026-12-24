//! Exact split attention merge for an ordinary query or recorded verification.
//! Only maxima are scanned. Rescaled sums and values keep the left fold.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

use core::arch::asm;

const RECORD: usize = 258;
const SLOTS: u32 = 85;
const WARP: u32 = 32;
const SCALES: u32 = 96 * 4;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A device panic cannot unwind.
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    let y;
    // SAFETY: Same nonpositive FP32 input and instruction as the canonical reducer.
    unsafe {
        asm!("ex2.approx.f32 {y}, {x};",y=out(reg32)y,
            x=in(reg32)(x * core::f32::consts::LOG2_E),options(nomem,nostack));
    }
    y
}

#[inline(always)]
fn prefix(mut x: f32) -> f32 {
    for step in [1u32, 2, 4, 8, 16] {
        let previous: f32;
        // SAFETY: Full warp, reading our own lane when there is no predecessor.
        unsafe {
            asm!("shfl.sync.up.b32 {y}, {x}, {d}, 0, -1;",
                x=in(reg32)x,d=in(reg32)step,y=out(reg32)previous,options(nomem,nostack));
        }
        x = x.max(previous);
    }
    x
}

#[inline(always)]
fn read_prefix(base: u32, index: u32) -> f32 {
    let result;
    // SAFETY: Published private CTA array of 96 warp-local prefix maxima.
    unsafe {
        asm!("ld.shared.f32 {v}, [{p}];", v=out(reg32)result, p=in(reg32)(base+4*index),options(nostack));
    }
    result
}

#[inline(always)]
unsafe fn publish(ptr: *const f32, slots: u32, tid: u32, base: u32) {
    let mut maximum = f32::NEG_INFINITY;
    let mut sum = 0f32;
    if tid < slots {
        // SAFETY: Each participating lane reads one precomputed split record.
        unsafe {
            let record = ptr.add(tid as usize * RECORD);
            sum = *record.add(1);
            if sum != 0.0 {
                maximum = *record;
            }
        }
    }
    if tid < 96 {
        let x = prefix(maximum);
        // SAFETY: One writer per warp-local maximum.
        unsafe {
            asm!("st.shared.f32 [{p}], {x};",p=in(reg32)(base+4*tid),x=in(reg32)x,options(nostack));
        }
    }
    // SAFETY: All eight warps participate. The scan area stays read-only.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
    if tid < slots {
        let mut prev = f32::NEG_INFINITY;
        if !tid.is_multiple_of(WARP) {
            prev = read_prefix(base, tid - 1);
        }
        if tid >= WARP {
            prev = prev.max(read_prefix(base, 31));
        }
        if tid >= WARP * 2 {
            prev = prev.max(read_prefix(base, 63));
        }
        let next = maximum.max(prev);
        let live = u32::from(sum != 0.0);
        let alpha = if prev == f32::NEG_INFINITY || live == 0 {
            0.0
        } else {
            exp(prev - next)
        };
        let beta = if live == 0 { 0.0 } else { exp(maximum - next) };
        // SAFETY: 96 naturally aligned 16-byte records follow the 96 prefixes.
        unsafe {
            asm!("st.shared.v4.b32 [{p}], {{{a}, {b}, {d}, {live}}};",
                p=in(reg32)(base+SCALES+16*tid), a=in(reg32)alpha,b=in(reg32)beta,
                d=in(reg32)(sum*beta),live=in(reg32)live,options(nostack));
        }
    }
    // SAFETY: Each split's factors are now visible to all channels.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[derive(Default)]
struct Sum {
    numerator: f32,
    denominator: f32,
}

impl Sum {
    #[inline(always)]
    fn push(&mut self, value: f32, addr: u32) {
        let (alpha, beta, scaled, live): (f32, f32, f32, u32);
        // SAFETY: addr indexes one aligned split published by the metadata warps.
        unsafe {
            asm!("ld.shared.v4.b32 {{{a}, {b}, {d}, {live}}}, [{p}];",
                 p=in(reg32)addr,a=out(reg32)alpha,b=out(reg32)beta,d=out(reg32)scaled,
                 live=out(reg32)live,options(nostack));
        }
        if live != 0 {
            self.numerator = self.numerator * alpha + value * beta;
            self.denominator = self.denominator * alpha + scaled;
        }
    }
}

/// # Safety
/// Grid [rows*24,1,1] with 256 threads. Disjoint aligned buffers of FP32
/// [rows,24,slots,258] and BF16/FP32 [rows,24,256]. All partial records are
/// initialized, with zero mass for inactive splits and finite nonempty splits.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_reduce_scan(
    partial: *const f32,
    output: *mut u16,
    raw: *mut f32,
    rows: u32,
    slots: u32,
) {
    let (tid, query, base, threads): (u32, u32, u32, u32);
    // SAFETY: CTA coordinates, private prefix and factor arrays.
    unsafe {
        asm!(".shared .align 16 .b8 merge_scan[1920];",
            "mov.u32 {p}, merge_scan; mov.u32 {tid}, %tid.x; mov.u32 {q}, %ctaid.x;",
            "mov.u32 {n}, %ntid.x;",p=out(reg32)base,tid=out(reg32)tid,q=out(reg32)query,
            n=out(reg32)threads,options(nomem,nostack));
    }
    if threads != 256
        || !(1..=5).contains(&rows)
        || query >= rows * 24
        || !(1..=SLOTS).contains(&slots)
    {
        return;
    }
    let mut sum = Sum::default();
    let factors = base + SCALES;
    // SAFETY: The caller provides every slot, including initialized neutral records.
    unsafe {
        let p = partial.add((query * slots) as usize * RECORD);
        publish(p, slots, tid, base);
        let first = p.add(2 + tid as usize);
        let mut i = 0;
        while i + 8 <= slots {
            let mut values = [0f32; 8];
            for (n, value) in values.iter_mut().enumerate() {
                *value = *first.add((i as usize + n) * RECORD);
            }
            for (n, &value) in values.iter().enumerate() {
                sum.push(value, factors + (i + n as u32) * 16);
            }
            i += 8;
        }
        while i < slots {
            sum.push(*first.add(i as usize * RECORD), factors + i * 16);
            i += 1;
        }
    }
    let (value, bits): (f32, u16);
    // SAFETY: Nonempty causal rows have positive total mass. Exactly one
    // thread writes each unrounded and rounded result, both in range.
    unsafe {
        asm!("div.rn.f32 {v}, {a}, {b}; cvt.rn.bf16.f32 {bits}, {v};",
            a=in(reg32)sum.numerator,b=in(reg32)sum.denominator,v=out(reg32)value,
            bits=out(reg16)bits,options(nomem,nostack));
        let out = (query * 256 + tid) as usize;
        output.add(out).write(bits);
        raw.add(out).write(value);
    }
}
