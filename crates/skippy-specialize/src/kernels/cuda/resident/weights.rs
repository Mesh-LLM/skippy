use super::super::{
    driver::{Buffer, Context, TensorMaps},
    resident::launch::complete,
};
use crate::{
    kernels::{
        entry::Entry,
        resident::{
            Region,
            layout::{BoundObject, Tensor, WeightsLayout},
        },
    },
    packages::qwen3_8_27b::native_source::NativeModelSource,
};
use anyhow::{Context as _, Result, ensure};
use std::{
    collections::BTreeMap,
    io::{self, Write},
};

pub(in crate::kernels::cuda) struct Weights<'ctx> {
    arena: Buffer<'ctx>,
    fp8_large_maps: BTreeMap<(usize, Tensor), u64>,
    tensors: BTreeMap<(Option<usize>, Tensor), (Region, Vec<u8>)>,
}

impl<'ctx> Weights<'ctx> {
    pub(in crate::kernels::cuda) fn model(
        context: &'ctx Context,
        source: &mut NativeModelSource,
    ) -> Result<Self> {
        let layout = WeightsLayout::model(&source.directory().objects)?;
        let weights = Self::upload(context, source, layout)?;
        use Tensor as T;
        for layer in 0..crate::kernels::resident::layout::NVFP4_LAYERS {
            for scales in [
                [T::GateInput, T::GateWeight],
                [T::UpInput, T::UpWeight],
                [T::DownInput, T::DownWeight],
            ] {
                weights.nvfp4_scale(layer, scales)?;
            }
        }
        Ok(weights)
    }

    fn upload(
        context: &'ctx Context,
        source: &mut NativeModelSource,
        layout: WeightsLayout,
    ) -> Result<Self> {
        let arena = Buffer::new(context, layout.bytes)?;
        let mut tensors = BTreeMap::new();
        let mut readback = vec![0; 1024 * 1024];
        for BoundObject {
            layer,
            tensor,
            name,
            region,
        } in layout.objects
        {
            let capture =
                (region.bytes() == size_of::<f32>()).then(|| Vec::with_capacity(size_of::<f32>()));
            let mut upload = Upload {
                arena: &arena,
                region,
                position: 0,
                readback: &mut readback,
                capture,
            };
            let copied = source
                .copy_object(&name, &mut upload)
                .with_context(|| format!("upload and read back {name}"))?;
            region.require_written(usize::try_from(copied)?)?;
            region.require_written(upload.position)?;
            tensors.insert(
                (layer, tensor),
                (region, upload.capture.unwrap_or_default()),
            );
        }
        Ok(Self {
            arena,
            fp8_large_maps: BTreeMap::new(),
            tensors,
        })
    }

    pub(in crate::kernels::cuda) fn bind_fp8_large_maps(
        &mut self,
        maps: &TensorMaps<'ctx>,
    ) -> Result<()> {
        ensure!(
            self.fp8_large_maps.is_empty(),
            "FP8 weight maps already bound"
        );
        let [_, height] = Entry::Fp8TmaProducer
            .fp8_tma_boxes()
            .context("missing large FP8 box")?;
        let tensors = self
            .tensors
            .iter()
            .map(|(&(layer, tensor), &(region, _))| (layer, tensor, region));
        let slots = WeightsLayout::fp8_large_map_slots(tensors)?;
        let uploads = slots.into_iter().try_for_each(|map| {
            let [channels, width] = map.shape;
            let weight = self.ptr_at(map.layer, map.tensor)?;
            let key = [
                weight,
                u64::try_from(channels)?,
                u64::try_from(width)?,
                u64::from(height),
            ];
            let pointer = maps.init_fp8_weight(&self.arena, map.region, key)?;
            self.fp8_large_maps.insert((map.layer, map.tensor), pointer);
            Ok(())
        });
        // The weight arena is populated on the default stream; publish all new
        // slots before any nonblocking-stream launch can read them.
        complete(uploads, self.arena.context().retire())
    }

    pub(in crate::kernels::cuda) fn fp8_large_map(
        &self,
        layer: usize,
        tensor: Tensor,
    ) -> Result<u64> {
        self.fp8_large_maps
            .get(&(layer, tensor))
            .copied()
            .context("missing immutable large FP8 weight map")
    }

    fn tensor(&self, layer: Option<usize>, tensor: Tensor) -> Result<&(Region, Vec<u8>)> {
        self.tensors
            .get(&(layer, tensor))
            .or_else(|| self.tensors.get(&(None, tensor)))
            .with_context(|| format!("unbound resident tensor {tensor:?} at layer {layer:?}"))
    }

    pub(in crate::kernels::cuda) fn ptr_at(&self, layer: usize, tensor: Tensor) -> Result<u64> {
        self.arena.address(self.tensor(Some(layer), tensor)?.0)
    }

    fn scalar_at(&self, layer: usize, tensor: Tensor) -> Result<f32> {
        let value = f32::from_le_bytes(self.tensor(Some(layer), tensor)?.1.as_slice().try_into()?);
        ensure!(
            value.is_finite() && value > 0.0,
            "nonpositive or nonfinite scalar {tensor:?}"
        );
        Ok(value)
    }

    pub(in crate::kernels::cuda) fn nvfp4_scale(
        &self,
        layer: usize,
        [input_divisor, weight_divisor]: [Tensor; 2],
    ) -> Result<[f32; 2]> {
        let input = self.scalar_at(layer, input_divisor)?;
        let weight = self.scalar_at(layer, weight_divisor)?;
        let factor = 1.0 / (input * weight);
        ensure!(
            factor.is_finite() && factor > 0.0,
            "invalid NVFP4 global scale factor"
        );
        Ok([input, factor])
    }

    pub(in crate::kernels::cuda) fn nvfp4_inverse_weight_divisor(
        &self,
        layer: usize,
        tensor: Tensor,
    ) -> Result<f32> {
        let inverse = 1.0 / self.scalar_at(layer, tensor)?;
        ensure!(
            inverse.is_finite() && inverse > 0.0,
            "invalid NVFP4 reciprocal weight divisor"
        );
        Ok(inverse)
    }
}

struct Upload<'a, 'ctx> {
    arena: &'a Buffer<'ctx>,
    region: Region,
    position: usize,
    readback: &'a mut [u8],
    /// Host copy of a scalar tensor; `None` for bulk weights.
    capture: Option<Vec<u8>>,
}

impl Write for Upload<'_, '_> {
    fn write(&mut self, source: &[u8]) -> io::Result<usize> {
        self.transfer(source)
            .map_err(|e| io::Error::other(format!("{e:#}")))?;
        Ok(source.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Upload<'_, '_> {
    fn transfer(&mut self, source: &[u8]) -> Result<()> {
        Region::new(self.position, source.len(), self.region.bytes())?;
        for chunk in source.chunks(self.readback.len()) {
            let offset = self.region.offset() + self.position;
            self.arena.upload_at(offset, chunk)?;
            let actual = &mut self.readback[..chunk.len()];
            self.arena.download_at(offset, actual)?;
            ensure!(
                actual == chunk,
                "device readback differs at source chunk offset {}",
                self.position
            );
            if let Some(values) = &mut self.capture {
                values.extend_from_slice(chunk);
            }
            self.position += chunk.len();
        }
        Ok(())
    }
}
