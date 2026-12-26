//! Rank-2 byte maps for the resident FP8 and NVFP4 TMA entries.
use super::{Buffer, Context, CuDevicePtr, check_cuda};
use anyhow::{Result, ensure};
use std::{cell::RefCell, collections::HashMap, ffi::c_uint};

/// `CUtensorMap`: 128 opaque bytes, 64-byte aligned.
#[repr(C, align(64))]
pub(super) struct TensorMap([u8; 128]);

const DATA_TYPE_UINT8: c_uint = 0;
const INTERLEAVE_NONE: c_uint = 0;
const SWIZZLE_128B: c_uint = 3;
const SWIZZLE_64B: c_uint = 2;
const SWIZZLE_NONE: c_uint = 0;
const PROMOTION_NONE: c_uint = 0;
const PROMOTION_128B: c_uint = 2;
const OOB_FILL_ZERO: c_uint = 0;
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::kernels::cuda) enum MapKind {
    Fp8,
    Nvfp4ActivationCodes,
    Nvfp4WeightCodes,
    Nvfp4DownWeightCodes,
    Nvfp4ActivationScales,
    Nvfp4WeightScales,
}

impl MapKind {
    const fn encoding(self) -> [u32; 3] {
        match self {
            Self::Fp8 => [128, SWIZZLE_128B, PROMOTION_NONE],
            Self::Nvfp4ActivationCodes => [64, SWIZZLE_64B, PROMOTION_NONE],
            Self::Nvfp4WeightCodes => [64, SWIZZLE_64B, PROMOTION_128B],
            Self::Nvfp4DownWeightCodes => [64, SWIZZLE_64B, PROMOTION_NONE],
            Self::Nvfp4ActivationScales => [16, SWIZZLE_NONE, PROMOTION_NONE],
            Self::Nvfp4WeightScales => [256, SWIZZLE_NONE, PROMOTION_NONE],
        }
    }
}

/// Encoded device maps keyed by address, extent, box rows, and kind; kept for the
/// owner's lifetime, which outlives every launch that reads them (owners drain before drop).
pub(in crate::kernels::cuda) struct TensorMaps<'ctx> {
    context: &'ctx Context,
    maps: RefCell<HashMap<([u64; 4], MapKind), Buffer<'ctx>>>,
}

impl<'ctx> TensorMaps<'ctx> {
    pub(in crate::kernels::cuda) fn new(context: &'ctx Context) -> Self {
        Self {
            context,
            maps: RefCell::default(),
        }
    }

    /// Device address of the map over row-major `[rows, width]` bytes at `address`.
    pub(in crate::kernels::cuda) fn map(
        &self,
        address: CuDevicePtr,
        shape: [usize; 2],
        box_rows: u32,
    ) -> Result<CuDevicePtr> {
        self.map_bytes(address, shape, box_rows, MapKind::Fp8)
    }

    pub(in crate::kernels::cuda) fn map_bytes(
        &self,
        address: CuDevicePtr,
        [rows, width]: [usize; 2],
        box_rows: u32,
        kind: MapKind,
    ) -> Result<CuDevicePtr> {
        let key = [
            address,
            u64::try_from(rows)?,
            u64::try_from(width)?,
            box_rows.into(),
        ];
        if let Some(buffer) = self.maps.borrow().get(&(key, kind)) {
            return Ok(buffer.pointer());
        }
        let map = self.encode(key, kind)?;
        let buffer = Buffer::new(self.context, map.0.len())?;
        buffer.upload(&map.0)?;
        let pointer = buffer.pointer();
        self.maps.borrow_mut().insert((key, kind), buffer);
        Ok(pointer)
    }

    /// Initialize a new, previously unused slot in the resident weight arena.
    /// The caller publishes the uploads before launching and never rewrites a slot.
    pub(in crate::kernels::cuda) fn init_fp8_weight(
        &self,
        arena: &Buffer<'ctx>,
        region: crate::kernels::resident::Region,
        key: [u64; 4],
    ) -> Result<CuDevicePtr> {
        let map = self.encode(key, MapKind::Fp8)?;
        let pointer = arena.address(region)?;
        ensure!(
            pointer.is_multiple_of(align_of::<TensorMap>() as u64)
                && region.bytes() == size_of::<TensorMap>(),
            "invalid immutable FP8 tensor map slot"
        );
        arena.upload_at(region.offset(), &map.0)?;
        Ok(pointer)
    }

    fn encode(
        &self,
        [address, rows, width, box_rows]: [u64; 4],
        kind: MapKind,
    ) -> Result<TensorMap> {
        ensure!(
            address.is_multiple_of(16) && width.is_multiple_of(16) && rows > 0,
            "tensor map needs a 16-byte-aligned base and stride and at least one row"
        );
        ensure!(
            (1..=256).contains(&box_rows),
            "tensor map box rows must be in 1..=256"
        );
        let dims = [width, rows];
        let strides = [width];
        let [box_columns, swizzle, promotion] = kind.encoding();
        let boxes = [box_columns, u32::try_from(box_rows)?];
        let element_strides = [1_u32, 1];
        let mut map = TensorMap([0; 128]);
        let _current_context = self.context.activate()?;
        // SAFETY: `map` is a writable 64-byte-aligned `CUtensorMap`; the rank-2 dimension, box
        // and element-stride arrays and the rank-1 stride array outlive the call. Encoding is
        // host-only; `address` is dereferenced only by later launches that the owner drains.
        check_cuda(
            unsafe {
                (self.context.api.cu_tensor_map_encode_tiled)(
                    &raw mut map,
                    DATA_TYPE_UINT8,
                    2,
                    address as *mut _,
                    dims.as_ptr(),
                    strides.as_ptr(),
                    boxes.as_ptr(),
                    element_strides.as_ptr(),
                    INTERLEAVE_NONE,
                    swizzle,
                    promotion,
                    OOB_FILL_ZERO,
                )
            },
            "cuTensorMapEncodeTiled",
        )?;
        Ok(map)
    }
}
