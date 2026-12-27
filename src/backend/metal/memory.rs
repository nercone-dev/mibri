//! Buffers, textures and samplers.

use super::super::{Allocation, SamplerObject, Slots, TextureObject};
use super::Object;
use super::context::{Context, Pooled};
use crate::buffer::MemoryLocation;
use crate::device::Lock;
use crate::error::{Error, Result};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::any::Any;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

pub(super) struct MetalAllocation {
    pub(super) buffer: Object<dyn MTLBuffer>,
    pub(super) location: MemoryLocation,
    pub(super) size: u64,
}

// SAFETY: Metal's buffers can be used from any thread.
unsafe impl Send for MetalAllocation {}
// SAFETY: as above.
unsafe impl Sync for MetalAllocation {}

impl Allocation for MetalAllocation {
    fn address(&self) -> u64 {
        self.buffer.gpuAddress()
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        (self.buffer.storageMode() == MTLStorageMode::Shared).then(|| self.buffer.contents().cast())
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn is_slow_to_read(&self) -> bool {
        // (Shared memory is kept in the caches of the processor.)
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Ids of resources in memory, where kernels find them by number.
pub(super) struct Table {
    pub(super) buffer: Object<dyn MTLBuffer>,
    slots: Mutex<Slots>,
}

impl Table {
    pub(super) fn new(device: &ProtocolObject<dyn MTLDevice>, length: u32) -> Result<Self> {
        let bytes = length as usize * size_of::<MTLResourceID>();
        let buffer = device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared);
        let buffer = buffer.ok_or(Error::OutOfMemory { bytes: bytes as u64 })?;
        Ok(Self { buffer, slots: Mutex::new(Slots::new(length)) })
    }

    fn insert(&self, id: MTLResourceID) -> Result<u32> {
        let slot = Lock::get(&self.slots).take();
        // (Finished work may still hold some, which the frontend lets go of.)
        let slot = slot.ok_or(Error::OutOfMemory { bytes: 0 })?;
        // SAFETY: the slot is inside of the buffer, and no work uses it.
        unsafe { self.buffer.contents().cast::<MTLResourceID>().add(slot as usize).write(id) };
        Ok(slot)
    }
}

/// A place in one of the tables, free again when dropped.
pub(super) struct TablePlace {
    pub(super) context: Arc<Context>,
    table: fn(&Context) -> &Table,
    slot: u32,
}

impl TablePlace {
    pub(super) fn new(context: &Arc<Context>, table: fn(&Context) -> &Table, id: MTLResourceID) -> Result<Self> {
        let slot = table(context).insert(id)?;
        Ok(Self { context: context.clone(), table, slot })
    }
}

impl Drop for TablePlace {
    fn drop(&mut self) {
        Lock::get(&(self.table)(&self.context).slots).give(self.slot);
    }
}

pub(super) struct MetalTexture {
    pub(super) texture: Object<dyn MTLTexture>,
    /// What kernels sample, if it is not the texture itself.
    pub(super) _view: Option<Object<dyn MTLTexture>>,
    /// `None` if kernels cannot use it.
    pub(super) place: Option<TablePlace>,
}

// SAFETY: Metal's textures can be used from any thread.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl TextureObject for MetalTexture {
    fn handle(&self, _storage: bool) -> Option<u64> {
        self.place.as_ref().map(|place| place.slot as u64)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub(super) struct MetalSampler {
    pub(super) _sampler: Pooled<Object<dyn MTLSamplerState>>,
    pub(super) place: TablePlace,
}

// SAFETY: samplers never change.
unsafe impl Send for MetalSampler {}
// SAFETY: as above.
unsafe impl Sync for MetalSampler {}

impl SamplerObject for MetalSampler {
    fn handle(&self) -> u64 {
        self.place.slot as u64
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
