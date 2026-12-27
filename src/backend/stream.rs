//! What CUDA and HIP have in common, which is nearly everything: memory with
//! addresses, streams of work and events in them.

mod driver;
mod memory;
mod queue;

pub use driver::StreamDriver;

use super::{Allocation, Backend, Program, QueueObject};
use crate::buffer::MemoryLocation;
use crate::device::{BackendKind, DeviceInfo, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::memory::MemoryStatus;
use crate::precompile::{Format, Profile};
use driver::StreamDevice;
use memory::{Reclaimer, StreamAllocation};
use queue::StreamQueue;
use std::any::Any;
use std::borrow::Cow;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, Mutex};

struct StreamProgram {
    device: StreamDevice,
    module: *mut c_void,
    function: *mut c_void,
    /// What the module was loaded from. HIP makes no copy of it.
    _code: Cow<'static, [u8]>,
}

// SAFETY: modules can be used from any thread.
unsafe impl Send for StreamProgram {}
// SAFETY: as above.
unsafe impl Sync for StreamProgram {}

impl Program for StreamProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamProgram {
    fn drop(&mut self) {
        if let Ok(functions) = self.device.functions() {
            // SAFETY: the frontend drops programs after the work that runs them.
            unsafe { (functions.unload_module)(self.module) };
        }
    }
}

/// Turns kernels into something the driver can load.
pub trait StreamCompiler: Send + Sync {
    /// The code of a module whose entry point is called
    /// [`Self::ENTRY`](StreamCompiler::entry). If it has to be `fresh`, none
    /// that was kept from before.
    fn compile(&self, kernel: &Kernel, fresh: bool) -> Result<ModuleCode>;
    fn entry(&self) -> &'static str;
    fn format(&self) -> &Format;
}

/// What a [`StreamCompiler`] gives.
pub struct ModuleCode {
    pub bytes: Cow<'static, [u8]>,
    /// Whether it was made earlier, perhaps for another version of the driver, and
    /// can be made again.
    pub kept: bool,
}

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
        const MAPPED: c_uint = 2;
        const READ_ONLY: c_uint = 8;
        let functions = self.device.functions()?;
        let host = pointer.as_ptr().cast();
        let mut address = 0;
        // SAFETY: the memory is valid as the caller says.
        unsafe {
            let register = |flags: c_uint| self.device.check((functions.register_host)(host, size as usize, flags));
            let registered = match register(MAPPED) {
                // CUDA has to be told if the host cannot write to it itself. (To
                // HIP the number says something else.)
                Err(error) if self.info.backend == BackendKind::CUDA => register(MAPPED | READ_ONLY).map_err(|_| error),
                registered => registered,
            };
            registered?;
            if let Err(error) = self.device.check((functions.host_address)(&mut address, host, 0)) {
                (functions.unregister_host)(host);
                return Err(error);
            }
        }
        Ok(Arc::new(StreamAllocation {
            device: self.device,
            reclaimer: None,
            address,
            mapped: Some(pointer),
            size,
            room: size,
            location: MemoryLocation::HostRead,
        }))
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
        self.reclaimer.yard.try_free();
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        let failed = |error: Error| match error {
            // The frontend can make room, and a lost device is no fault of the
            // kernel.
            Error::OutOfMemory { .. } | Error::DeviceLost { .. } => error,
            error => {
                Error::Compile { backend: self.info.backend, kernel: kernel.name.clone(), message: error.to_string() }
            }
        };
        if kernel.workgroup.iter().zip(self.max_workgroup).any(|(size, most)| *size > most) {
            let (size, most) = (kernel.workgroup, self.max_workgroup);
            return Err(Error::Kernel(format!("{}: a workgroup of {size:?}; the device allows {most:?}", kernel.name)));
        }
        let entry = CString::new(self.compiler.entry()).map_err(|e| Error::Kernel(e.to_string()))?;
        let functions = self.device.functions()?;
        let load = |code: Cow<'static, [u8]>| {
            let mut module = null_mut();
            // SAFETY: the code is complete and, if it is text, ends with a zero. The program
            // keeps it until the module is unloaded.
            let loaded = unsafe { self.device.driver.load_module(&mut module, &code) };
            match loaded {
                Ok(()) => Ok((module, code)),
                Err(error @ Error::DeviceLost { .. }) => Err(self.device.lose(error)),
                Err(error) => Err(error),
            }
        };
        let code = self.compiler.compile(kernel, false)?;
        let (module, code) = match load(code.bytes) {
            // Code that was kept may no longer suit the driver.
            Err(Error::Driver { .. }) if code.kept => load(self.compiler.compile(kernel, true)?.bytes),
            loaded => loaded,
        }
        .map_err(failed)?;
        let mut program = StreamProgram { device: self.device, module, function: null_mut(), _code: code };
        // SAFETY: the module was just loaded.
        let code = unsafe { (functions.find_function)(&mut program.function, module, entry.as_ptr()) };
        self.device.check(code).map_err(failed)?;
        Ok(Arc::new(program))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        let functions = self.device.functions()?;
        let mut stream = null_mut();
        // SAFETY: writes one pointer.
        self.device.check(unsafe { (functions.create_stream)(&mut stream, 0) })?;
        Ok(Arc::new(StreamQueue {
            device: self.device,
            reclaimer: self.reclaimer.clone(),
            stream,
            turn: Mutex::default(),
            state: Mutex::default(),
        }))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
