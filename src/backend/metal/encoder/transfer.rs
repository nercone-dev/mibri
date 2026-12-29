//! Copies and fills.
//!
//! Metal has commands for them, but in an encoder of their own. Small ones among kernels are therefore
//! kernels, too ([`TransferKernels`](super::super::context::TransferKernels)). So are those that
//! Metal does not have: fills with words whose bytes differ, and copies of parts of words.

use super::{Encoder, OpenEncoder};
use crate::backend::{Allocation, TextureMemory};
use crate::error::Result;
use crate::texture::{TextureDescriptor, TextureKind, TextureRegion};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::Arc;

/// One of the images that a region of a texture consists of, and where it is in packed memory.
struct Slice {
    /// The layer, or the side of a cube.
    index: usize,
    origin: MTLOrigin,
    size: MTLSize,
    /// In memory, from the start of the region.
    offset: usize,
    row_bytes: usize,
    image_bytes: usize,
}

impl Slice {
    /// The slices of a region: one for each layer, or a single one for a volume.
    fn of(texture: &TextureDescriptor, region: &TextureRegion) -> impl Iterator<Item = Self> {
        let [width, height, depth] = region.size;
        let [x, y, z] = region.origin.map(|place| place as usize);
        let row_bytes = width as usize * texture.format.size() as usize;
        let image_bytes = row_bytes * height as usize;
        let is_volume = texture.kind == TextureKind::D3;
        (0..if is_volume { 1 } else { depth as usize }).map(move |layer| Self {
            index: if is_volume { 0 } else { z + layer },
            origin: MTLOrigin { x, y, z: if is_volume { z } else { 0 } },
            size: Encoder::size([width, height, if is_volume { depth } else { 1 }]),
            offset: layer * image_bytes,
            row_bytes,
            image_bytes,
        })
    }
}

impl Encoder<'_> {
    /// Bytes that are copied and filled by kernels among other kernels. To change
    /// between encoders takes the device longer than to copy so few.
    const SMALL: u64 = 1 << 20;
    /// What one dispatch copies or fills at most, as its kernel counts with 32 bits.
    const MOST_ELEMENTS: u64 = 1 << 30;

    pub(super) fn copy(
        &mut self,
        from: &(Arc<dyn Allocation>, u64),
        to: &(Arc<dyn Allocation>, u64),
        size: u64,
    ) -> Result<()> {
        // On macOS, copies of Metal itself are for multiples of four. (Others were
        // right on every GPU that was tried, which is what is left without kernels.)
        let has_words = (from.1 | to.1 | size) % 4 == 0;
        if self.has_transfer_kernels() && (self.suits_kernels(size) || !has_words) {
            return self.copy_by_kernel(from, to, size, has_words);
        }
        let encoder = self.blit()?;
        // SAFETY: the frontend checked both ranges.
        unsafe {
            encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                Self::memory(&from.0)?,
                from.1 as usize,
                Self::memory(&to.0)?,
                to.1 as usize,
                size as usize,
            );
        }
        Ok(())
    }

    fn copy_by_kernel(
        &mut self,
        from: &(Arc<dyn Allocation>, u64),
        to: &(Arc<dyn Allocation>, u64),
        size: u64,
        has_words: bool,
    ) -> Result<()> {
        let (source, target) = (Self::memory(&from.0)?, Self::memory(&to.0)?);
        let kernels = self.context.transfer_kernels()?;
        let (unit, pipeline) = if has_words { (4, &kernels.copy) } else { (1, &kernels.copy_bytes) };
        let encoder = self.compute(pipeline)?;
        let most = unit * Self::MOST_ELEMENTS;
        for start in (0..size.div_ceil(most)).map(|part| part * most) {
            // SAFETY: the frontend checked both ranges.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(target), (to.1 + start) as usize, 0);
                encoder.setBuffer_offset_atIndex(Some(source), (from.1 + start) as usize, 3);
            }
            Self::dispatch_elements(&encoder, (size - start).min(most) / unit);
        }
        Ok(())
    }

    pub(super) fn fill(&mut self, memory: &Arc<dyn Allocation>, offset: u64, size: u64, value: u32) -> Result<()> {
        let buffer = Self::memory(memory)?;
        let byte = value as u8;
        let is_byte = value == u32::from_ne_bytes([byte; 4]);
        if is_byte && !(self.has_transfer_kernels() && self.suits_kernels(size)) {
            self.blit()?.fillBuffer_range_value(buffer, NSRange::new(offset as usize, size as usize), byte);
            return Ok(());
        }
        let pipeline = &self.context.transfer_kernels()?.fill;
        let encoder = self.compute(pipeline)?;
        // SAFETY: the value is copied.
        unsafe { encoder.setBytes_length_atIndex(NonNull::from(&value).cast(), 4, 3) };
        let most = 4 * Self::MOST_ELEMENTS;
        for start in (0..size.div_ceil(most)).map(|part| part * most) {
            // SAFETY: the range was checked by the frontend.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), (offset + start) as usize, 0) };
            Self::dispatch_elements(&encoder, (size - start).min(most) / 4);
        }
        Ok(())
    }

    /// Whether the device may compile kernels of Mibri's own.
    fn has_transfer_kernels(&self) -> bool {
        self.context.supply.engines().jit
    }

    /// Whether so few bytes come right after kernels.
    fn suits_kernels(&self, size: u64) -> bool {
        matches!(self.open, OpenEncoder::Compute(_)) && (1..=Self::SMALL).contains(&size)
    }

    /// Starts the kernel that is set once for each element.
    fn dispatch_elements(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, count: u64) {
        let threads = MTLSize { width: count as usize, height: 1, depth: 1 };
        encoder.dispatchThreads_threadsPerThreadgroup(threads, Self::size([256, 1, 1]));
    }

    pub(super) fn copy_to_texture(
        &mut self,
        from: &(Arc<dyn Allocation>, u64),
        texture: &TextureMemory,
        region: &TextureRegion,
    ) -> Result<()> {
        let encoder = self.blit()?;
        for slice in Slice::of(&texture.descriptor, region) {
            // SAFETY: the frontend checked the size of the buffer.
            unsafe {
                encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    Self::memory(&from.0)?,
                    from.1 as usize + slice.offset,
                    slice.row_bytes,
                    slice.image_bytes,
                    slice.size,
                    Self::texture(texture)?,
                    slice.index,
                    region.level as usize,
                    slice.origin,
                );
            }
        }
        Ok(())
    }

    pub(super) fn copy_from_texture(
        &mut self,
        texture: &TextureMemory,
        region: &TextureRegion,
        to: &(Arc<dyn Allocation>, u64),
    ) -> Result<()> {
        let encoder = self.blit()?;
        for slice in Slice::of(&texture.descriptor, region) {
            // SAFETY: the frontend checked the size of the buffer.
            unsafe {
                encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    Self::texture(texture)?,
                    slice.index,
                    region.level as usize,
                    slice.origin,
                    slice.size,
                    Self::memory(&to.0)?,
                    to.1 as usize + slice.offset,
                    slice.row_bytes,
                    slice.image_bytes,
                );
            }
        }
        Ok(())
    }
}
