// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh.
// Modification notice: separate gate/up maps, paired scale slots and Skippy's
// rounded LUT product. Eight consumer warps cover 32 output channels each.
#[path = "nvfp4_a4_swiglu_tma_lut.rs"]
mod nvfp4_a4_swiglu_tma;
mod nvfp4_decode_store;
mod nvfp4_linear;
mod nvfp4_vector_fragment;

use crate::nvfp4_a4_swiglu_tma::{
    fragment::{Origin, Tile, WEIGHT_REGION_BYTES, Who},
    ptx,
};
use core::arch::asm;
use nvfp4_vector_fragment::{Lanes, accumulate_loaded};
include!("nvfp4_a4_swiglu_tile.rs");
const SECOND_ROWS: u32 = CHANNELS;
include!("nvfp4_pair_ldm.rs");
include!("nvfp4_tma_warp_group.rs");

const N: u32 = 17_408;
const K: u32 = 5120;
const K_TILES: u32 = K / 128;
const _: () = assert!(K_TILES == 40 && N.is_multiple_of(CHANNELS));

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate this thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

macro_rules! swiglu_warp_group {
    ($symbol:ident $(, $gain:ident)?) => {
        swiglu_warp_group!(@paired false, $symbol $(, $gain)?);
    };
    (@paired $paired:literal, $symbol:ident $(, $gain:ident)?) => {
        swiglu_warp_group!(@layout $paired, 64, $symbol $(, $gain)?);
    };
    (@layout $paired:literal, $box:literal, $symbol:ident $(, $gain:ident)?) => {
        const PAIRED_WEIGHTS:bool=$paired;
        const WEIGHT_BOX_ROWS: u32 = $box;
        const _: () = assert!(WEIGHT_BOX_ROWS == 64 || (WEIGHT_BOX_ROWS == 128 && CHANNELS == 128));
        const _:()=assert!(!PAIRED_WEIGHTS||SECOND_ROWS==128);
        /// # Safety
        /// SM120a. Grid [N/CHANNELS, m/TOKENS, 1], 384 threads and SHARED_BYTES.
        /// Same six descriptors as nvfp4_a4_swiglu_prefill_tma_lut except
        /// activation codes and scales have box height TOKENS and both
        /// code weight boxes use height WEIGHT_BOX_ROWS. Disjoint
        /// 16-byte-aligned output and initialized T16 table. The ordinary
        /// output holds m*n BF16. With a down gain the output holds m*n/2
        /// code bytes immediately followed by m*n/16 E4M3 scale bytes.
        /// Use finite E2M1 codes and UE4M3 scales with positive factor at most
        /// 2^64 for BF16 output or 2^8 for packed output. Packed output
        /// requires down gain in [2^-32, 2^32]. Keep descriptors and
        /// operands live until completion.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $symbol(
            _a: *const u8,
            _sa: *const u8,
            _gate_w: *const u8,
            _gate_sw: *const u8,
            _up_w: *const u8,
            _up_sw: *const u8,
            out: *mut u16,
            m: u32,
            n: u32,
            k: u32,
            global_factor: f32,
            $( $gain: f32, )?
            map_a: *const u8,
            map_sa: *const u8,
            map_gate: *const u8,
            map_gate_sw: *const u8,
            map_up: *const u8,
            map_up_sw: *const u8,
            table: *const u32,
        ) {
            if !matches!(m, 1024 | 2048) || n != N || k != K {
                return;
            }
            $(
                if !((f32::from_bits(95 << 23))..=f32::from_bits(159 << 23)).contains(&$gain)
                    || !(global_factor > 0.0 && global_factor <= 256.0)
                {
                    return;
                }
            )?
            let [thread, x, y, gx, _] = ptx::coordinates();
            let block = y * gx + x;
            let tiles = if m == 1024 {
                1024 / TOKENS
            } else {
                2048 / TOKENS
            };
            if block >= tiles * (N / CHANNELS) {
                return;
            }
            let base = (ptx::shared_base() + 1023) & !1023;
            let work = Work {
                base,
                row: (block % tiles) * TOKENS,
                channel: (block / tiles) * CHANNELS,
                k: K,
            };
            let maps = Maps {
                a: map_a,
                sa: map_sa,
                w: [map_gate, map_up],
                sw: [map_gate_sw, map_up_sw],
            };
            claim_consumer!(maps, work, thread, base);
            let consumer = thread - 128;
            let lane = consumer & 31;
            let warp = consumer / 32;
            let who = Who {
                warp_n: warp % (CHANNELS / 32),
                token: (warp / (CHANNELS / 32)) * 64 + lane / 4,
            };
            let lanes = Lanes::new(
                lane,
                Origin {
                    token_row: (warp / (CHANNELS / 32)) * 64,
                    weight_row: who.warp_n * 32,
                    scale_block: (work.channel % 128) / 32 + who.warp_n,
                },
            );
            let mut acc = [[ZERO; 8]; 4];
            for kt in 0..K_TILES {
                let stage = kt % STAGES;
                ptx::wait_barrier(full(work.base, stage), (kt / STAGES) & 1);
                ptx::sync_warp();
                let tile = tile_at(work.base, kt);
                consumer_half!(acc, lanes, tile, 0, lane);
                consumer_half!(acc, lanes, tile, 1, lane);
                ptx::sync_warp();
                if lane == 0 {
                    ptx::arrive(empty(work.base, stage));
                }
            }
            // Exactly the 256 consumers participate in both counted barriers.
            ptx::sync_consumers();
            let output = Output {
                work,
                factor: global_factor,
                table,
                out,
                $( $gain, rows: m, )?
            };
            $(
                if CACHED_DIVISORS {
                    // SAFETY: The first consumer barrier retired the entire
                    // code ring. Publish with the products at the next one.
                    unsafe { output.stage_divisors(consumer, $gain) };
                }
            )?
            let channel = who.warp_n * 32 + (lane & 3) * 2;
            channels!(stage_pair, acc, output, who, channel, 0);
            channels!(stage_pair, acc, output, who, channel, 1);
            channels!(stage_pair, acc, output, who, channel, 2);
            channels!(stage_pair, acc, output, who, channel, 3);
            ptx::sync_consumers();
            // SAFETY: The second barrier publishes every BF16 product.
            unsafe { output.finish::<256>(consumer) };
        }
    };
}
