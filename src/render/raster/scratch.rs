//! Memory between the kernels of a batch.

use super::batch::Batch;
use super::edges::Shape;
use super::masks::Masks;
use crate::backend::Allocation;
use crate::device::Device;
use crate::error::Result;
use crate::invocation::Invocation;
use crate::ir::Access;
use crate::kernel::{Float4, View};
use std::sync::Arc;

/// What setup finds out about the triangles of a batch. The batches of a pass share it.
pub(super) struct Scratch {
    /// A [`Shape`] for each triangle.
    shapes: Arc<dyn Allocation>,
    /// The [flags](Shape::flags) of each triangle.
    flags: Arc<dyn Allocation>,
    /// The bits of what vertex shaders pass on, corner after corner.
    varyings: Arc<dyn Allocation>,
    pub(super) masks: Arc<dyn Allocation>,
    /// Which tiles are filled, see [`Masks::measure`].
    pub(super) extent: Arc<dyn Allocation>,
}

impl Scratch {
    /// Bytes for each triangle besides its bits in the masks.
    pub(super) fn record_size(varyings: u32) -> u64 {
        Shape::ROWS as u64 * size_of::<Float4>() as u64 + 4 + 12 * varyings.max(1) as u64
    }

    /// Room for a batch of `count` triangles. Of `old` only what is too small is replaced: work holds
    /// it until it is done.
    pub(super) fn with_room(
        device: &Device,
        old: Option<&Self>,
        batch: &Batch,
        count: u32,
        varyings: u32,
    ) -> Result<Self> {
        let room = |old: Option<&Arc<dyn Allocation>>, size: u64| match old {
            Some(memory) if memory.size() >= size => Ok(memory.clone()),
            _ => device.scratch(size),
        };
        let triangles = count as u64;
        Ok(Self {
            shapes: room(old.map(|old| &old.shapes), triangles * Shape::ROWS as u64 * size_of::<Float4>() as u64)?,
            flags: room(old.map(|old| &old.flags), triangles * 4)?,
            varyings: room(old.map(|old| &old.varyings), triangles * 12 * varyings.max(1) as u64)?,
            masks: room(old.map(|old| &old.masks), batch.mask_words() as u64 * 4)?,
            extent: room(old.map(|old| &old.extent), Masks::EXTENT as u64 * 4)?,
        })
    }

    /// The next arguments of a kernel, for the parameters in [`ScratchViews`].
    pub(super) fn bind(&self, kernel: &mut Invocation, batch: &Batch, count: u32, varyings: u32, access: Access) {
        kernel.memory::<Float4>(&self.shapes, count * Shape::ROWS, access);
        kernel.memory::<u32>(&self.flags, count, access);
        kernel.memory::<u32>(&self.varyings, count * 3 * varyings.max(1), access);
        kernel.memory::<u32>(&self.masks, batch.mask_words(), access);
    }
}

/// The same inside of a kernel.
#[derive(Clone, Copy)]
pub(super) struct ScratchViews {
    pub(super) shapes: View<Float4>,
    pub(super) flags: View<u32>,
    pub(super) varyings: View<u32>,
    pub(super) masks: View<u32>,
}

impl ScratchViews {
    pub(super) fn parameters(access: Access) -> Self {
        Self {
            shapes: View::parameter(access),
            flags: View::parameter(access),
            varyings: View::parameter(access),
            masks: View::parameter(access),
        }
    }
}
