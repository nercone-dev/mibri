//! What CUDA and HIP have in common, which is nearly everything: memory with
//! addresses, streams of work and events in them.
//!
//! The vendors give the same functions other names ([`StreamFunctions`](driver::StreamFunctions)), and have
//! compilers of their own ([`StreamCompiler`]). `cuda` and `hip` find the devices and describe them, and
//! make a [`StreamBackend`] of each that is opened.

mod device;
mod driver;
mod event;
mod memory;
mod program;
mod queue;
mod reclaimer;

pub use driver::StreamDriver;
pub use program::{ModuleCode, StreamCompiler};

use super::{Allocation, Backend, Program, QueueObject};
use crate::buffer::MemoryLocation;
use crate::device::{DeviceInfo, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
use crate::system::MemoryStatus;
use device::StreamDevice;
use memory::StreamAllocation;
use program::StreamProgram;
use queue::StreamQueue;
use reclaimer::Reclaimer;
use std::any::Any;
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

pub struct StreamBackend {
    device: StreamDevice,
    reclaimer: Arc<Reclaimer>,
    compiler: Box<dyn StreamCompiler>,
    info: DeviceInfo,
    target: Target,
    max_workgroup: [u32; 3],
}

impl StreamBackend {
    /// `context` is CUDA's context of the device, and null for HIP.
    pub fn new(
        driver: &'static StreamDriver,
        context: *mut c_void,
        compiler: Box<dyn StreamCompiler>,
        info: DeviceInfo,
        target: Target,
        max_workgroup: [u32; 3],
    ) -> Self {
        let device = StreamDevice { driver, index: info.index as c_int, context };
        // Dropped memory counts as free. An eighth of all may stay so for a while.
        let reclaimer = Arc::new(Reclaimer::new(device, info.memory / 8));
        Self { device, reclaimer, compiler, info, target, max_workgroup }
    }
}

impl Backend for StreamBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn profile(&self) -> Option<Profile> {
        let (info, target) = (self.info.clone(), self.target.clone());
        Some(Profile { info, target, format: self.compiler.format().clone() })
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        Ok(Arc::new(StreamAllocation::new(&self.reclaimer, size, location)?))
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        // SAFETY: passed on to the caller.
        Ok(Arc::new(unsafe { StreamAllocation::import(self.device, pointer, size) }?))
    }

    fn memory(&self) -> Result<MemoryStatus> {
        let functions = self.device.functions()?;
        let (mut available, mut total) = (0, 0);
        // SAFETY: writes two numbers.
        self.device.check(unsafe { (functions.memory_left)(&mut available, &mut total) })?;
        let (total, available) = (total as u64, available as u64);
        Ok(MemoryStatus { total, available: (available + self.reclaimer.waiting()).min(total) })
    }

    fn settle(&self) {
        self.reclaimer.free_if_idle();
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        let (size, most) = (kernel.workgroup, self.max_workgroup);
        if size.iter().zip(most).any(|(size, most)| *size > most) {
            return Err(Error::Kernel(format!("{}: a workgroup of {size:?}; the device allows {most:?}", kernel.name)));
        }
        Ok(Arc::new(StreamProgram::new(self.device, &*self.compiler, kernel)?))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(StreamQueue::new(self.device, &self.reclaimer)?))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
