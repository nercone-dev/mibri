//! Memory of the host as that of a device: for processors, and for devices that compute nothing.

use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use crate::system::AlignedMemory;
use std::any::Any;
use std::ptr::NonNull;

/// Memory that the host has allocated, or that belongs to the program.
pub struct HostAllocation {
    pointer: NonNull<u8>,
    size: u64,
    location: MemoryLocation,
    /// `None` for memory that belongs to someone else.
    _memory: Option<AlignedMemory>,
}

// SAFETY: plain memory; who may touch it when is up to the frontend.
unsafe impl Send for HostAllocation {}
// SAFETY: as above.
unsafe impl Sync for HostAllocation {}

impl HostAllocation {
    pub fn new(size: u64, location: MemoryLocation) -> Result<Self> {
        let bytes = usize::try_from(size).ok().and_then(|size| size.checked_next_multiple_of(16));
        let memory = AlignedMemory::new(bytes.ok_or(Error::OutOfMemory { bytes: size })?)?;
        Ok(Self { pointer: memory.pointer(), size, location, _memory: Some(memory) })
    }

    /// # Safety
    ///
    /// The memory must stay valid until the allocation is dropped.
    pub unsafe fn import(pointer: NonNull<u8>, size: u64) -> Self {
        Self { pointer, size, location: MemoryLocation::HostRead, _memory: None }
    }
}

impl Allocation for HostAllocation {
    fn address(&self) -> u64 {
        self.pointer.as_ptr().expose_provenance() as u64
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        Some(self.pointer)
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn is_slow_to_read(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
