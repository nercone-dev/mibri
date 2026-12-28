//! Buffers, and memory of the host that the device may use.

use super::Object;
use super::context::Context;
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::error::{Error, Result};
use objc2::rc::autoreleasepool;
use objc2_foundation::NSPageSize;
use objc2_metal::*;
use std::any::Any;
use std::ptr::NonNull;

pub(super) struct MetalAllocation {
    pub(super) buffer: Object<dyn MTLBuffer>,
    location: MemoryLocation,
    size: u64,
}

// SAFETY: Metal's buffers can be used from any thread.
unsafe impl Send for MetalAllocation {}
// SAFETY: as above.
unsafe impl Sync for MetalAllocation {}

impl MetalAllocation {
    pub(super) fn new(context: &Context, size: u64, location: MemoryLocation) -> Result<Self> {
        autoreleasepool(|_| {
            // Kernels read small elements as part of whole words.
            let bytes = (size as usize).next_multiple_of(16);
            let buffer = context.device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared);
            let buffer = buffer.ok_or(Error::OutOfMemory { bytes: size })?;
            Ok(Self { buffer, location, size })
        })
    }

    /// Memory of the host, which belongs to someone else.
    ///
    /// # Safety
    ///
    /// The memory must stay valid until the allocation is dropped.
    pub(super) unsafe fn import(context: &Context, pointer: NonNull<u8>, size: u64) -> Result<Self> {
        let page = NSPageSize() as u64;
        if !(pointer.as_ptr() as u64).is_multiple_of(page) || !size.is_multiple_of(page) {
            return Err(Error::Invalid(format!("imported memory must start and end at a multiple of {page} bytes")));
        }
        // SAFETY: the caller keeps the memory valid.
        let buffer = autoreleasepool(|_| unsafe {
            context.device.newBufferWithBytesNoCopy_length_options_deallocator(
                pointer.cast(),
                size as usize,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        });
        let buffer = buffer.ok_or_else(|| Context::failed("the memory cannot be imported"))?;
        Ok(Self { buffer, location: MemoryLocation::HostRead, size })
    }
}

impl Allocation for MetalAllocation {
    fn address(&self) -> u64 {
        self.buffer.gpuAddress()
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        Some(self.buffer.contents().cast())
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
