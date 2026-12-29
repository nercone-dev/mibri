//! The tables where kernels find textures and samplers.

use super::Object;
use super::context::Context;
use crate::backend::Slots;
use crate::error::{Error, Result};
use crate::system::Lock;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::sync::{Arc, Mutex};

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
pub(super) struct TableEntry {
    context: Arc<Context>,
    table: fn(&Context) -> &Table,
    /// The number that kernels use.
    pub(super) slot: u32,
}

impl TableEntry {
    pub(super) fn new(context: &Arc<Context>, table: fn(&Context) -> &Table, id: MTLResourceID) -> Result<Self> {
        let slot = table(context).insert(id)?;
        Ok(Self { context: context.clone(), table, slot })
    }
}

impl Drop for TableEntry {
    fn drop(&mut self) {
        Lock::get(&(self.table)(&self.context).slots).give(self.slot);
    }
}
