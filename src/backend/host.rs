//! Memory of the host as that of a device.

use super::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use std::alloc::Layout;
use std::any::Any;
use std::ptr::NonNull;

/// Zeroed memory of the host, aligned for vectors and caches.
pub struct AlignedMemory {
    pointer: NonNull<u8>,
    size: usize,
    /// What the allocator gave, which `pointer` is inside of.
    start: NonNull<u8>,
    layout: Layout,
}

impl AlignedMemory {
    pub const ALIGN: usize = 128;
    /// What every allocator aligns to by itself. Asked for more, Rust's writes
    /// the zeros itself, so that all of the memory is taken from the system at
    /// once; otherwise a page is taken when it is first used.
    const NATURAL: usize = 8;

    pub fn new(size: usize) -> Result<Self> {
        let failed = Error::OutOfMemory { bytes: size as u64 };
        let layout = size.checked_add(Self::ALIGN).map(|bytes| Layout::from_size_align(bytes, Self::NATURAL));
        let Some(Ok(layout)) = layout else { return Err(failed) };
        // SAFETY: the layout has a size.
        let start = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).ok_or(failed)?;
        let before = start.addr().get().next_multiple_of(Self::ALIGN) - start.addr().get();
        // SAFETY: less than `ALIGN` bytes on, `size` bytes are left.
        let pointer = unsafe { start.add(before) };
        Ok(Self { pointer, size, start, layout })
    }

    pub fn pointer(&self) -> NonNull<u8> {
        self.pointer
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for AlignedMemory {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout, and nothing else frees it.
        unsafe { std::alloc::dealloc(self.start.as_ptr(), self.layout) };
    }
}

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

    fn as_any(&self) -> &dyn Any {
        self
    }
}
