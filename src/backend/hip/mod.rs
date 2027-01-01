//! HIP, on AMD's GPUs, through the runtime of ROCm. What it has in common with
//! CUDA is in [`super::stream`].

mod compiler;

use super::stream::{Driver, Names, StreamBackend, Vendor};
use crate::compile::Format;
use crate::compile::c::{Dialect, Writer};
use crate::device::{BackendKind, DeviceInfo, DeviceOptions};
use crate::error::Result;
use crate::ir::Kernel;
use crate::system::Library;
use compiler::Compiler;
use std::ffi::{CStr, c_int, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;

/// What is HIP's own.
pub struct HIPBackend {
    set_device: unsafe extern "C" fn(c_int) -> c_int,
    properties: unsafe extern "C" fn(*mut Properties, c_int) -> c_int,
    compiler: Compiler,
}

/// `hipDeviceProp_tR0600`, of which only the name of the architecture is of
/// interest.
#[repr(C, align(8))]
struct Properties([u8; Self::SIZE]);

impl Properties {
    const SIZE: usize = 1472;
    /// Where the member `gcnArchName` begins.
    const ARCHITECTURE: usize = 1160;
}

impl HIPBackend {
    /// Compiles a kernel to machine code for an architecture, such as `gfx1201`. This
    /// takes ROCm's compiler, and no GPU.
    pub fn compile(kernel: &Kernel, architecture: &str) -> Result<Vec<u8>> {
        // (Never unloaded, as the driver: ROCm has threads of its own.)
        static COMPILER: OnceLock<Result<(Compiler, Library)>> = OnceLock::new();
        let load = || {
            let runtime = Library::open(&Self::LIBRARIES)?;
            Ok((Compiler::load(&runtime)?, runtime))
        };
        let (compiler, _) = COMPILER.get_or_init(load).as_ref().map_err(Clone::clone)?;
        compiler.compile(Writer::hip(kernel)?, Some(architecture))
    }

    #[cfg(not(windows))]
    const LIBRARIES: [&'static str; 2] = ["libamdhip64.so.7", "libamdhip64.so.6"];
    #[cfg(windows)]
    const LIBRARIES: [&'static str; 2] = ["amdhip64_7.dll", "amdhip64_6.dll"];

    const NAMES: Names = Names {
        initialize: c"hipInit",
        error_string: c"hipDrvGetErrorString",
        device_count: c"hipGetDeviceCount",
        device: c"hipDeviceGet",
        device_name: c"hipDeviceGetName",
        device_memory: c"hipDeviceTotalMem",
        load_module: c"hipModuleLoadDataEx",
        unload_module: c"hipModuleUnload",
        module_function: c"hipModuleGetFunction",
        function_attribute: c"hipFuncGetAttribute",
        launch: c"hipModuleLaunchKernel",
        allocate: c"hipMalloc",
        free: c"hipFree",
        allocate_host: c"hipHostMalloc",
        free_host: c"hipHostFree",
        create_stream: c"hipStreamCreateWithFlags",
        destroy_stream: c"hipStreamDestroy",
        query_stream: c"hipStreamQuery",
        fill: c"hipMemsetD32Async",
        copy_to_device: c"hipMemcpyHtoDAsync",
        copy_to_host: c"hipMemcpyDtoHAsync",
    };

    fn driver() -> Result<&'static Driver> {
        static DRIVER: OnceLock<Result<Driver>> = OnceLock::new();
        let vendor = |library: &Library| -> Result<Box<dyn Vendor>> {
            // SAFETY: the types follow `hip_runtime_api.h`.
            let (set_device, properties) =
                unsafe { (library.function(c"hipSetDevice")?, library.function(c"hipGetDevicePropertiesR0600")?) };
            Ok(Box::new(Self { set_device, properties, compiler: Compiler::load(library)? }))
        };
        // SAFETY: the types follow `hip_runtime_api.h`.
        let load = || unsafe { Driver::load(BackendKind::HIP, &Self::LIBRARIES, &Self::NAMES, vendor) };
        DRIVER.get_or_init(load).as_ref().map_err(Clone::clone)
    }

    /// The devices of this machine. None where the runtime or its compiler is
    /// missing.
    pub fn list() -> Vec<DeviceInfo> {
        Self::driver().map(Driver::list).unwrap_or_default()
    }

    /// Opens a device that [`HIPBackend::list`] gave.
    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<StreamBackend> {
        StreamBackend::open(Self::driver()?, info, options)
    }
}

impl Vendor for HIPBackend {
    fn format(&self) -> Format {
        Format::HIP
    }

    fn parameter(&self) -> usize {
        Dialect::PARAMETER
    }

    fn entry(&self) -> &'static str {
        Writer::ENTRY
    }

    /// The runtime lists no GPU that it does not support.
    fn supports(&self, _: c_int) -> bool {
        true
    }

    /// HIP keeps one for each device by itself.
    fn context(&self, _: &Driver, _: c_int) -> Result<*mut c_void> {
        Ok(null_mut())
    }

    unsafe fn enter(&self, device: c_int, _: *mut c_void) -> c_int {
        // SAFETY: takes any number.
        unsafe { (self.set_device)(device) }
    }

    fn write(&self, kernel: &Kernel) -> Result<String> {
        Writer::hip(kernel)
    }

    fn assemble(&self, text: String) -> Result<Vec<u8>> {
        self.compiler.compile(text, None)
    }

    fn machine(&self, device: c_int) -> Option<String> {
        let mut properties = Properties([0; Properties::SIZE]);
        // SAFETY: the structure has the size and the alignment that the function
        // expects under this name.
        let code = unsafe { (self.properties)(&mut properties, device) };
        // (What follows a colon are settings of the GPU. Code that was compiled
        // without them runs with any.)
        let name = CStr::from_bytes_until_nul(&properties.0[Properties::ARCHITECTURE..]).ok()?.to_str().ok()?;
        let name = name.split(':').next().filter(|name| code == 0 && !name.is_empty())?;
        Some(Format::machine(name))
    }
}
