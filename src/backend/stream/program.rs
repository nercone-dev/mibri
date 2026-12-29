//! Modules of code, each with one kernel.

use super::device::StreamDevice;
use crate::backend::Program;
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::precompile::Format;
use std::any::Any;
use std::borrow::Cow;
use std::ffi::{CString, c_void};
use std::ptr::null_mut;

pub(super) struct StreamProgram {
    device: StreamDevice,
    module: *mut c_void,
    pub(super) function: *mut c_void,
    /// What the module was loaded from. HIP makes no copy of it.
    _code: Cow<'static, [u8]>,
}

// SAFETY: modules can be used from any thread.
unsafe impl Send for StreamProgram {}
// SAFETY: as above.
unsafe impl Sync for StreamProgram {}

impl StreamProgram {
    pub(super) fn new(device: StreamDevice, compiler: &dyn StreamCompiler, kernel: &Kernel) -> Result<Self> {
        let failed = |error: Error| match error {
            // The frontend can make room, and a lost device is no fault of the
            // kernel.
            Error::OutOfMemory { .. } | Error::DeviceLost { .. } => error,
            error => {
                Error::Compile { backend: device.driver.kind, kernel: kernel.name.clone(), message: error.to_string() }
            }
        };
        let entry = CString::new(compiler.entry()).map_err(|e| Error::Kernel(e.to_string()))?;
        let functions = device.functions()?;
        let code = compiler.compile(kernel, false)?;
        let loaded = match Self::load(device, code.bytes) {
            // Code that was kept may no longer suit the driver.
            Err(Error::Driver { .. }) if code.kept => Self::load(device, compiler.compile(kernel, true)?.bytes),
            loaded => loaded,
        };
        let mut program = loaded.map_err(failed)?;
        // SAFETY: the module was just loaded.
        let found = unsafe { (functions.find_function)(&mut program.function, program.module, entry.as_ptr()) };
        device.check(found).map_err(failed)?;
        Ok(program)
    }

    /// Loads a module, without a function yet.
    fn load(device: StreamDevice, code: Cow<'static, [u8]>) -> Result<Self> {
        let mut module = null_mut();
        // SAFETY: the code is complete and, if it is text, ends with a zero. The program
        // keeps it until the module is unloaded.
        match unsafe { device.driver.load_module(&mut module, &code) } {
            Ok(()) => Ok(Self { device, module, function: null_mut(), _code: code }),
            Err(error @ Error::DeviceLost { .. }) => Err(device.lose(error)),
            Err(error) => Err(error),
        }
    }
}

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
    /// The code of a module with the kernel. If it has to be `fresh`, none
    /// that was kept from before.
    fn compile(&self, kernel: &Kernel, fresh: bool) -> Result<ModuleCode>;

    /// What the kernel is called in its module.
    fn entry(&self) -> &'static str;

    /// What kernels are translated to.
    fn format(&self) -> &Format;
}

/// What a [`StreamCompiler`] gives.
pub struct ModuleCode {
    pub bytes: Cow<'static, [u8]>,
    /// Whether it was made earlier, perhaps for another version of the driver, and
    /// can be made again.
    pub kept: bool,
}
