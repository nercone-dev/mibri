//! Memory of the device, and of the host for the device.

use super::device::StreamDevice;
use super::driver::StreamDriver;
use super::reclaimer::{DroppedMemory, Reclaimer};
use crate::backend::Allocation;
use crate::buffer::MemoryLocation;
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::system::Lock;
use std::any::Any;
use std::ffi::{c_int, c_uint};
use std::ptr::{NonNull, null_mut};
use std::sync::Arc;

pub(super) struct StreamAllocation {
    device: StreamDevice,
    /// Who frees it. `None` for memory that belongs to someone else.
    reclaimer: Option<Arc<Reclaimer>>,
    address: u64,
    mapped: Option<NonNull<u8>>,
    size: u64,
    /// What the driver gave, which may be a little more.
    room: u64,
    location: MemoryLocation,
}

// SAFETY: plain memory; who may touch it when is up to the frontend.
unsafe impl Send for StreamAllocation {}
// SAFETY: as above.
unsafe impl Sync for StreamAllocation {}

impl StreamAllocation {
    pub(super) fn new(reclaimer: &Arc<Reclaimer>, size: u64, location: MemoryLocation) -> Result<Self> {
        const MAPPED: c_uint = 2;
        const WRITE_COMBINED: c_uint = 4;
        let device = reclaimer.device();
        let functions = device.functions()?;
        if let Some(DroppedMemory { address, host, size: room, .. }) = reclaimer.reuse(size, location) {
            let (reclaimer, mapped) = (Some(reclaimer.clone()), NonNull::new(host.cast()));
            return Ok(Self { device, reclaimer, address, mapped, size, room, location });
        }
        let bytes = usize::try_from(size).map_err(|_| Error::OutOfMemory { bytes: size })?;
        let mut address = 0;
        let mut mapped = None;
        // SAFETY: the functions write one address each.
        unsafe {
            if location == MemoryLocation::Device {
                Self::allocate(reclaimer, size, || (functions.allocate)(&mut address, bytes))?;
            } else {
                let flags = if location == MemoryLocation::HostRead { MAPPED } else { MAPPED | WRITE_COMBINED };
                let mut host = null_mut();
                Self::allocate(reclaimer, size, || (functions.allocate_host)(&mut host, bytes, flags))?;
                mapped = NonNull::new(host.cast());
                let found = device.check((functions.host_address)(&mut address, host, 0));
                if let Err(error) = found {
                    (functions.free_host)(host);
                    return Err(error);
                }
            }
        }
        let reclaimer = Some(reclaimer.clone());
        Ok(Self { device, reclaimer, address, mapped, size, room: size, location })
    }

    /// Asks the driver for `size` bytes with `make`, and once more if there is no room: dropped
    /// memory may still be on its way back, or another thread have freed some just now.
    fn allocate(reclaimer: &Reclaimer, size: u64, mut make: impl FnMut() -> c_int) -> Result<()> {
        let device = reclaimer.device();
        let result = match make() {
            StreamDriver::OUT_OF_MEMORY => {
                reclaimer.free_now();
                device.check(make())
            }
            code => device.check(code),
        };
        result.map_err(|error| match error {
            Error::OutOfMemory { .. } => Error::OutOfMemory { bytes: size },
            error => error,
        })
    }

    /// Memory of the host, which belongs to someone else.
    ///
    /// # Safety
    ///
    /// The memory must stay valid until the allocation is dropped.
    pub(super) unsafe fn import(device: StreamDevice, pointer: NonNull<u8>, size: u64) -> Result<Self> {
        const MAPPED: c_uint = 2;
        const READ_ONLY: c_uint = 8;
        let functions = device.functions()?;
        let host = pointer.as_ptr().cast();
        let mut address = 0;
        let (start, bytes) = (pointer.addr().get(), size as usize);
        // (Locked until the end, as another thread may be about to import the same.)
        let mut imported = Lock::get(&device.driver.imported);
        if imported.iter().any(|other| other.start < start + bytes && start < other.end) {
            let message = format!("{} takes the same memory only once at a time", device.driver.kind);
            return Err(Error::Invalid(message));
        }
        // SAFETY: the memory is valid as the caller says.
        unsafe {
            let register = |flags: c_uint| device.check((functions.register_host)(host, size as usize, flags));
            match register(MAPPED) {
                // CUDA has to be told if the host cannot write to it itself. (To
                // HIP the number says something else.)
                Err(error) if device.driver.kind == BackendKind::CUDA => {
                    register(MAPPED | READ_ONLY).map_err(|_| error)
                }
                registered => registered,
            }?;
            if let Err(error) = device.check((functions.host_address)(&mut address, host, 0)) {
                (functions.unregister_host)(host);
                return Err(error);
            }
        }
        imported.push(start..start + bytes);
        let (mapped, location) = (Some(pointer), MemoryLocation::HostRead);
        Ok(Self { device, reclaimer: None, address, mapped, size, room: size, location })
    }
}

impl Allocation for StreamAllocation {
    fn address(&self) -> u64 {
        self.address
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        self.mapped
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamAllocation {
    fn drop(&mut self) {
        let host = self.mapped.map_or(null_mut(), |p| p.as_ptr().cast());
        match &self.reclaimer {
            Some(reclaimer) => {
                let (address, size, location) = (self.address, self.room, self.location);
                reclaimer.free(DroppedMemory { address, host, size, location });
            }
            // At once: its owner may free it as soon as this returns.
            None => {
                let mut imported = Lock::get(&self.device.driver.imported);
                if let Ok(functions) = self.device.functions() {
                    // SAFETY: this is the only owner, and the frontend dropped
                    // it after all work that uses it.
                    unsafe { (functions.unregister_host)(host) };
                }
                imported.retain(|range| range.start != host.addr());
            }
        }
    }
}
