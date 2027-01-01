use core::arch::asm;

#[inline(always)]
pub(super) fn base() -> usize {
    let address: usize;
    // SAFETY: One aligned CTA-local allocation covers every staged operand.
    unsafe {
        asm!("{{ .shared .align 16 .b8 fc_mma[46080]; mov.u64 {address}, fc_mma; }}",
            address = out(reg64) address, options(nostack))
    };
    address
}

#[inline(always)]
pub(super) unsafe fn copy(destination: usize, source: *const u8, bytes: u32) {
    // SAFETY: Caller supplies aligned 16-byte shared/global ranges; bytes is 0
    // or 16. A zero-size source is valid and cp.async initializes the whole slot.
    unsafe {
        asm!("{{ .reg .b64 global; cvta.to.global.u64 global, {source};",
            "cp.async.cg.shared.global [{destination}], [global], 16, {bytes}; }}",
            destination = in(reg64) destination, source = in(reg64) source,
            bytes = in(reg32) bytes, options(nostack))
    };
}

#[inline(always)]
pub(super) fn commit() {
    // SAFETY: Commits this thread's valid asynchronous operand copies.
    unsafe { asm!("cp.async.commit_group;", options(nostack)) };
}

#[inline(always)]
pub(super) fn wait() {
    // SAFETY: Waits for all committed copies before the uniform CTA barrier.
    unsafe { asm!("cp.async.wait_group 0;", options(nostack)) };
}

#[inline(always)]
pub(super) fn scale(address: usize) -> f32 {
    let value: f32;
    // SAFETY: Initialized aligned FP16 scale in the current cache tile.
    unsafe {
        asm!("{{ .reg .b16 bits; ld.shared.b16 bits, [{address}]; cvt.f32.f16 {value}, bits; }}",
            address = in(reg64) address, value = out(reg32) value, options(nostack))
    };
    value
}

#[inline(always)]
pub(super) fn scaled_pair(address: usize, scale: f32) -> u32 {
    let pair: u32;
    // SAFETY: Initialized signed code pair. FP32 multiplication precedes BF16
    // RNE, matching the wide arithmetic rather than C8's post-dot scale FMA.
    unsafe {
        asm!("{{ .reg .b32 bits, lo, hi; .reg .f32 flo, fhi; .reg .b16 blo, bhi;",
            "ld.shared.u16 bits, [{address}];",
            "shl.b32 lo, bits, 24; shr.s32 lo, lo, 24;",
            "shl.b32 hi, bits, 16; shr.s32 hi, hi, 24;",
            "cvt.rn.f32.s32 flo, lo; cvt.rn.f32.s32 fhi, hi;",
            "mul.rn.f32 flo, flo, {scale}; mul.rn.f32 fhi, fhi, {scale};",
            "cvt.rn.bf16.f32 blo, flo; cvt.rn.bf16.f32 bhi, fhi;",
            "mov.b32 {pair}, {{blo, bhi}}; }}",
            address = in(reg64) address, scale = in(reg32) scale,
            pair = out(reg32) pair, options(nostack))
    };
    pair
}

#[inline(always)]
pub(super) fn store_pair(address: usize, value: u32) {
    // SAFETY: This loader exclusively owns the aligned decoded-weight pair.
    unsafe {
        asm!("st.shared.b32 [{address}], {value};", address = in(reg64) address,
            value = in(reg32) value, options(nostack))
    };
}

#[inline(always)]
pub(super) fn matrix4(address: usize) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Full warp supplies aligned row addresses of initialized BF16 tiles.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
            address = in(reg64) address, options(nostack))
    };
    [a, b, c, d]
}

#[inline(always)]
pub(super) fn matrix2(address: usize) -> [u32; 2] {
    let (a, b): (u32, u32);
    // SAFETY: Full warp supplies aligned row addresses of initialized BF16 tiles.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{a}, {b}}}, [{address}];",
            a = out(reg32) a, b = out(reg32) b,
            address = in(reg64) address, options(nostack))
    };
    [a, b]
}

#[inline(always)]
pub(super) fn widen(value: u32) -> usize {
    let result: usize;
    // SAFETY: NVPTX64 pointer-sized integer widening is exact.
    unsafe {
        asm!("cvt.u64.u32 {result}, {value};", result = out(reg64) result,
        value = in(reg32) value, options(nomem, nostack))
    };
    result
}

#[inline(always)]
pub(super) fn coordinates() -> (usize, usize, usize) {
    let (thread, block, window): (u32, u32, u32);
    // SAFETY: Read-only special-register access.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
        "mov.u32 {window}, %ctaid.y;", thread = out(reg32) thread,
        block = out(reg32) block, window = out(reg32) window, options(nomem, nostack))
    };
    (widen(thread), widen(block), widen(window))
}

#[inline(always)]
pub(super) fn barrier() {
    // SAFETY: Every thread executes both barriers in each uniform staging iteration.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(super) fn mma(weights: [u32; 4], input: [u32; 2], dot: [f32; 4]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = dot;
    // SAFETY: Full warp uses m16n8k16 row.col BF16 register fragments.
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}},",
        "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
        d0 = inout(reg32) d0, d1 = inout(reg32) d1, d2 = inout(reg32) d2, d3 = inout(reg32) d3,
        a0 = in(reg32) weights[0], a1 = in(reg32) weights[1],
        a2 = in(reg32) weights[2], a3 = in(reg32) weights[3],
        b0 = in(reg32) input[0], b1 = in(reg32) input[1], options(nomem, nostack))
    };
    [d0, d1, d2, d3]
}

#[inline(always)]
pub(super) fn bf16(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Register-only RNE final output conversion.
    unsafe {
        asm!("cvt.rn.bf16.f32 {bits}, {value};", bits = out(reg16) bits,
        value = in(reg32) value, options(nomem, nostack))
    };
    bits
}
