//! CUDA, on NVIDIA's GPUs, with nothing but their driver. What it has in common
//! with HIP is in [`super::stream`].
//!
//! A device needs a compute capability of 7.0 or more (Volta, 2017).

use super::stream::{Driver, Names, StreamBackend, Vendor};
use crate::compile::Format;
use crate::compile::ptx::Writer;
use crate::device::{BackendKind, DeviceInfo, DeviceOptions};
use crate::error::{Error, Result};
use crate::ir::Kernel;
use crate::system::Library;
use std::ffi::{CString, c_int, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;

/// What is CUDA's own.
pub struct CUDABackend {
    attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    retain_context: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int,
    enter_context: unsafe extern "C" fn(*mut c_void) -> c_int,
}

impl CUDABackend {
    #[cfg(not(windows))]
    const LIBRARIES: [&'static str; 2] = ["libcuda.so.1", "libcuda.so"];
    #[cfg(windows)]
    const LIBRARIES: [&'static str; 1] = ["nvcuda.dll"];

    const NAMES: Names = Names {
        initialize: c"cuInit",
        error_string: c"cuGetErrorString",
        device_count: c"cuDeviceGetCount",
        device: c"cuDeviceGet",
        device_name: c"cuDeviceGetName",
        device_memory: c"cuDeviceTotalMem_v2",
        load_module: c"cuModuleLoadDataEx",
        unload_module: c"cuModuleUnload",
        module_function: c"cuModuleGetFunction",
        function_attribute: c"cuFuncGetAttribute",
        launch: c"cuLaunchKernel",
        allocate: c"cuMemAlloc_v2",
        free: c"cuMemFree_v2",
        allocate_host: c"cuMemHostAlloc",
        free_host: c"cuMemFreeHost",
        create_stream: c"cuStreamCreate",
        destroy_stream: c"cuStreamDestroy_v2",
        query_stream: c"cuStreamQuery",
        fill: c"cuMemsetD32Async",
        copy_to_device: c"cuMemcpyHtoDAsync_v2",
        copy_to_host: c"cuMemcpyDtoHAsync_v2",
    };

    /// The number of the attribute of a device that holds the major number of its
    /// compute capability, and the least that kernels are written for.
    const CAPABILITY: c_int = 75;
    const LEAST_CAPABILITY: c_int = 7;

    fn driver() -> Result<&'static Driver> {
        static DRIVER: OnceLock<Result<Driver>> = OnceLock::new();
        let vendor = |library: &Library| -> Result<Box<dyn Vendor>> {
            // SAFETY: the types follow `cuda.h`.
            Ok(Box::new(unsafe {
                Self {
                    attribute: library.function(c"cuDeviceGetAttribute")?,
                    retain_context: library.function(c"cuDevicePrimaryCtxRetain")?,
                    enter_context: library.function(c"cuCtxSetCurrent")?,
                }
            }))
        };
        // SAFETY: the types follow `cuda.h`.
        let load = || unsafe { Driver::load(BackendKind::CUDA, &Self::LIBRARIES, &Self::NAMES, vendor) };
        DRIVER.get_or_init(load).as_ref().map_err(Clone::clone)
    }

    /// The devices of this machine that kernels can run on. None where the driver is
    /// missing.
    pub fn list() -> Vec<DeviceInfo> {
        Self::driver().map(Driver::list).unwrap_or_default()
    }

    /// Opens a device that [`CUDABackend::list`] gave.
    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<StreamBackend> {
        StreamBackend::open(Self::driver()?, info, options)
    }
}

impl Vendor for CUDABackend {
    fn format(&self) -> Format {
        Format::PTX
    }

    fn parameter(&self) -> usize {
        Writer::PARAMETER
    }

    fn entry(&self) -> &'static str {
        Writer::ENTRY
    }

    fn supports(&self, device: c_int) -> bool {
        let mut capability = 0;
        // SAFETY: writes one number.
        let code = unsafe { (self.attribute)(&mut capability, Self::CAPABILITY, device) };
        code == 0 && capability >= Self::LEAST_CAPABILITY
    }

    /// The primary context of the device, which other users of CUDA in the process
    /// have, too. It is never given back: making it takes long, and a program that
    /// opened a device once may do so again.
    fn context(&self, driver: &Driver, device: c_int) -> Result<*mut c_void> {
        let mut context = null_mut();
        // SAFETY: writes one pointer.
        driver.check(unsafe { (self.retain_context)(&mut context, device) }, "making a context")?;
        Ok(context)
    }

    unsafe fn enter(&self, _: c_int, context: *mut c_void) -> c_int {
        // SAFETY: as the caller says; the context is never given back.
        unsafe { (self.enter_context)(context) }
    }

    fn write(&self, kernel: &Kernel) -> Result<String> {
        Writer::write(kernel)
    }

    /// The driver compiles the text itself. It has to end with zero.
    fn assemble(&self, text: String) -> Result<Vec<u8>> {
        let text = CString::new(text).map_err(|_| Error::Compile("the text of the kernel has a zero".to_owned()))?;
        Ok(text.into_bytes_with_nul())
    }
}
