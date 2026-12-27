//! AMD's GPUs, through ROCm.

use super::Backend;
use super::stream::{ModuleCode, StreamBackend, StreamCompiler, StreamDriver};
use crate::cache::FileCache;
use crate::compile::c::CWriter;
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions};
use crate::engine::Supply;
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::library::Library;
use crate::precompile::{Format, PrecompiledCode, Profile};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, OnceLock};

/// HIPRTC, the compiler that comes with the driver.
struct RuntimeCompiler {
    create: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    message: unsafe extern "C" fn(c_int) -> *const c_char,
}

impl RuntimeCompiler {
    fn load() -> Result<Self> {
        let missing = |error: String| Error::Unavailable(format!("no HIPRTC: {error}"));
        let library = HIPBackend::compiler()?;
        // SAFETY: the declarations follow `hiprtc.h`.
        unsafe {
            Ok(Self {
                create: library.get(c"hiprtcCreateProgram").map_err(missing)?,
                compile: library.get(c"hiprtcCompileProgram").map_err(missing)?,
                log_size: library.get(c"hiprtcGetProgramLogSize").map_err(missing)?,
                log: library.get(c"hiprtcGetProgramLog").map_err(missing)?,
                code_size: library.get(c"hiprtcGetCodeSize").map_err(missing)?,
                code: library.get(c"hiprtcGetCode").map_err(missing)?,
                destroy: library.get(c"hiprtcDestroyProgram").map_err(missing)?,
                message: library.get(c"hiprtcGetErrorString").map_err(missing)?,
            })
        }
    }

    fn check(&self, code: c_int) -> std::result::Result<(), String> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: gives a constant string for any number.
        let text = unsafe { (self.message)(code) };
        if text.is_null() {
            return Err(format!("HIPRTC error {code}"));
        }
        // SAFETY: as above.
        Err(unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned())
    }

    fn compile(&self, source: &[u8], options: &[String]) -> std::result::Result<Vec<u8>, String> {
        let source = CString::new(source).map_err(|e| e.to_string())?;
        let options: Vec<_> = options.iter().filter_map(|o| CString::new(o.as_str()).ok()).collect();
        let pointers: Vec<_> = options.iter().map(|o| o.as_ptr()).collect();
        let mut program = null_mut();
        let none = std::ptr::null();
        // SAFETY: the strings live until the call returns; no headers.
        self.check(unsafe { (self.create)(&mut program, source.as_ptr(), none, 0, none.cast(), none.cast()) })?;
        // SAFETY: the program exists until it is destroyed below, and the
        // buffers have the sizes HIPRTC asked for.
        unsafe {
            let compiled = self.check((self.compile)(program, pointers.len() as c_int, pointers.as_ptr()));
            let result = match compiled {
                Ok(()) => {
                    let mut size = 0;
                    self.check((self.code_size)(program, &mut size)).and_then(|()| {
                        let mut code = vec![0u8; size];
                        self.check((self.code)(program, code.as_mut_ptr().cast())).map(|()| code)
                    })
                }
                Err(error) => {
                    let mut size = 0;
                    let mut log = Vec::new();
                    if (self.log_size)(program, &mut size) == 0 {
                        log.resize(size + 1, 0u8);
                        (self.log)(program, log.as_mut_ptr().cast());
                    }
                    let log = String::from_utf8_lossy(&log);
                    Err(format!("{error}\n{}", log.trim_end_matches('\0')))
                }
            };
            (self.destroy)(&mut program);
            result
        }
    }
}

struct HIPCompiler {
    supply: Supply,
    /// Where code is kept, and the version of ROCm that makes it.
    cache: Option<(FileCache, c_int)>,
}

impl StreamCompiler for HIPCompiler {
    fn compile(&self, kernel: &Kernel, fresh: bool) -> Result<ModuleCode> {
        let format = self.supply.format();
        // (Code that the driver refused is compiled again, from the source.)
        if !fresh && let Some(PrecompiledCode::Bytes(bytes)) = self.supply.precompiled(kernel) {
            return Ok(ModuleCode { bytes: bytes.into(), kept: self.supply.engines().jit });
        }
        let source = self.supply.source(kernel)?;
        let options = format.options();
        // Everything the code depends on.
        let key = |version: &c_int| [format!("HIP {version}\n{}\n", options.join("\n")).as_bytes(), &source].concat();
        let kept = self.cache.as_ref().map(|(cache, version)| (cache, key(version)));
        if !fresh && let Some(bytes) = kept.as_ref().and_then(|(cache, key)| cache.get(key)) {
            return Ok(ModuleCode { bytes: bytes.into(), kept: true });
        }
        let bytes = HIPBackend::compile_source(&kernel.name, &source, &options)?;
        if let Some((cache, key)) = kept {
            // The kernel runs all the same when it cannot be kept.
            let _ = cache.put(&key, &bytes);
        }
        Ok(ModuleCode { bytes: bytes.into(), kept: false })
    }

    fn entry(&self) -> &'static str {
        CWriter::ENTRY
    }

    fn format(&self) -> &Format {
        self.supply.format()
    }
}

/// What the driver says about a device, in the layout it has had since HIP 6.
#[repr(C, align(8))]
struct Properties([u8; 4096]);

impl Properties {
    const SHARED_MEMORY: usize = 296;
    const MAX_INVOCATIONS: usize = 320;
    const MAX_WORKGROUP: usize = 324;
    const MAX_GROUPS: usize = 336;
    const INTEGRATED: usize = 396;
    const ARCHITECTURE: usize = 1160;

    fn number(&self, offset: usize) -> u32 {
        u32::from_ne_bytes(std::array::from_fn(|i| self.0[offset + i]))
    }

    fn numbers(&self, offset: usize) -> [u32; 3] {
        std::array::from_fn(|i| self.number(offset + i * 4))
    }

    fn architecture(&self) -> String {
        let name = self.0[Self::ARCHITECTURE..Self::ARCHITECTURE + 256].iter().take_while(|byte| **byte != 0);
        name.map(|byte| char::from(*byte)).collect()
    }
}

pub struct HIPBackend;

impl HIPBackend {
    #[cfg(not(windows))]
    const DRIVERS: [&'static CStr; 2] = [c"libamdhip64.so.7", c"libamdhip64.so.6"];
    #[cfg(not(windows))]
    fn compiler() -> Result<Library> {
        StreamDriver::library("HIPRTC", &[c"libhiprtc.so.7", c"libhiprtc.so.6"])
    }

    /// There, its name has both numbers of the driver's version: `hiprtc0602.dll` belongs
    /// to `amdhip64_6.dll` of HIP 6.2.
    #[cfg(windows)]
    fn compiler() -> Result<Library> {
        let version = Self::version(Self::driver()?);
        let version =
            version.ok_or_else(|| Error::Unavailable("the HIP driver does not tell its version".to_owned()))?;
        let name = Self::compiler_name(version);
        let name = CString::new(name).map_err(|error| Error::Unavailable(error.to_string()))?;
        StreamDriver::library("HIPRTC", &[&name])
    }

    /// As HIP's build scripts put it together. (The version is ten million times the first
    /// number, a hundred thousand times the second, and the build.)
    #[cfg(any(windows, test))]
    fn compiler_name(version: c_int) -> String {
        let (major, minor) = (version / 10_000_000, version / 100_000 % 100);
        format!("hiprtc{major:02}0{minor}.dll")
    }
    #[cfg(windows)]
    const DRIVERS: [&'static CStr; 2] = [c"amdhip64_7.dll", c"amdhip64_6.dll"];

    fn driver() -> Result<&'static StreamDriver> {
        static DRIVER: OnceLock<Result<StreamDriver>> = OnceLock::new();
        DRIVER.get_or_init(|| StreamDriver::load(BackendKind::HIP, &Self::DRIVERS)).as_ref().map_err(Clone::clone)
    }

    fn runtime_compiler() -> Result<&'static RuntimeCompiler> {
        static COMPILER: OnceLock<Result<RuntimeCompiler>> = OnceLock::new();
        COMPILER.get_or_init(RuntimeCompiler::load).as_ref().map_err(Clone::clone)
    }

    fn properties(driver: &StreamDriver, index: usize) -> Result<Box<Properties>> {
        let mut properties = Box::new(Properties([0; 4096]));
        // SAFETY: the function exists since HIP 6 and writes 1472 bytes.
        unsafe {
            let function: unsafe extern "C" fn(*mut Properties, c_int) -> c_int = driver
                .library
                .get(c"hipGetDevicePropertiesR0600")
                .map_err(|e| Error::Unavailable(format!("the HIP driver is older than 6: {e}")))?;
            driver.check(function(&mut *properties, index as c_int))?;
        }
        Ok(properties)
    }

    /// Compiles source code for HIP to machine code, which needs no GPU.
    pub fn compile_source(name: &str, source: &[u8], options: &[String]) -> Result<Vec<u8>> {
        Self::runtime_compiler()?.compile(source, options).map_err(|message| Error::Compile {
            backend: BackendKind::HIP,
            kernel: name.to_owned(),
            message,
        })
    }

    fn describe(driver: &StreamDriver, index: usize) -> Result<(DeviceInfo, Box<Properties>)> {
        let properties = Self::properties(driver, index)?;
        let architecture = properties.architecture();
        let subgroup_size = Profile::hip(&architecture)?.info.subgroup_size;
        let integrated = properties.number(Properties::INTEGRATED) != 0;
        let memory = driver.device_memory(index)?;
        let info = DeviceInfo {
            backend: BackendKind::HIP,
            index,
            name: driver.device_name(index)?,
            kind: if integrated { DeviceKind::Integrated } else { DeviceKind::Discrete },
            memory,
            unified_memory: false,
            subgroup_size,
            max_workgroup_invocations: properties.number(Properties::MAX_INVOCATIONS),
            max_shared_memory: properties.number(Properties::SHARED_MEMORY),
            max_allocation: memory,
            float64: true,
            float16: true,
            atomic64: true,
            float32_filter: true,
            indirect_draws: false,
        };
        Ok((info, properties))
    }

    pub fn list() -> Vec<DeviceInfo> {
        let Ok(driver) = Self::driver() else { return Vec::new() };
        if Self::runtime_compiler().is_err() {
            return Vec::new();
        }
        (0..driver.device_count()).filter_map(|index| Some(Self::describe(driver, index).ok()?.0)).collect()
    }

    /// The version of ROCm, with the number of its build. (HIPRTC has a
    /// version, too, but it has been 9.0 in all of them.)
    fn version(driver: &StreamDriver) -> Option<c_int> {
        let mut version = 0;
        // SAFETY: the declaration follows `hip_runtime_api.h`, and one number
        // is written.
        let code = unsafe {
            let function: unsafe extern "C" fn(*mut c_int) -> c_int =
                driver.library.get(c"hipRuntimeGetVersion").ok()?;
            function(&mut version)
        };
        (code == 0 && version > 0).then_some(version)
    }

    pub fn open(index: usize, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let driver = Self::driver()?;
        if index >= driver.device_count() {
            return Err(Error::Unavailable(format!("no HIP device {index}")));
        }
        let (info, properties) = Self::describe(driver, index)?;
        // Without the version nobody knows whether kept code is still right.
        let cache = options.program_cache.clone().zip(Self::version(driver));
        let max_workgroup = properties.numbers(Properties::MAX_WORKGROUP);
        let Profile { target, format, .. } = Profile::hip(&properties.architecture())?;
        let target = Target { checked, max_groups: properties.numbers(Properties::MAX_GROUPS), ..target };
        let compiler = HIPCompiler { supply: Supply::new(format, options), cache };
        Ok(Arc::new(StreamBackend::new(driver, null_mut(), Box::new(compiler), info, target, max_workgroup)))
    }
}

#[cfg(test)]
mod tests {
    use super::HIPBackend;

    #[test]
    fn compilers_have_the_names_of_amd() {
        assert_eq!(HIPBackend::compiler_name(60_241_512), "hiprtc0602.dll");
        assert_eq!(HIPBackend::compiler_name(70_051_831), "hiprtc0700.dll");
    }
}
