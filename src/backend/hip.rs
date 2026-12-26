//! AMD's GPUs, through ROCm.

use super::Backend;
use super::stream::{ModuleCode, StreamBackend, StreamCompiler, StreamDriver};
use crate::cache::FileCache;
use crate::compile::c::{CWriter, Dialect};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Scalar, Target, TextureModel, TileShape};
use libloading::Symbol;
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
        let missing = |error: libloading::Error| Error::Unavailable(format!("no HIPRTC: {error}"));
        let library = StreamDriver::library("HIPRTC", &HIPBackend::COMPILERS)?;
        // SAFETY: the declarations follow `hiprtc.h`.
        unsafe {
            Ok(Self {
                create: *library.get(b"hiprtcCreateProgram").map_err(missing)?,
                compile: *library.get(b"hiprtcCompileProgram").map_err(missing)?,
                log_size: *library.get(b"hiprtcGetProgramLogSize").map_err(missing)?,
                log: *library.get(b"hiprtcGetProgramLog").map_err(missing)?,
                code_size: *library.get(b"hiprtcGetCodeSize").map_err(missing)?,
                code: *library.get(b"hiprtcGetCode").map_err(missing)?,
                destroy: *library.get(b"hiprtcDestroyProgram").map_err(missing)?,
                message: *library.get(b"hiprtcGetErrorString").map_err(missing)?,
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

    fn compile(&self, source: &str, options: &[String]) -> std::result::Result<Vec<u8>, String> {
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
    options: Vec<String>,
    /// Where code is kept, and the version of ROCm that makes it.
    cache: Option<(FileCache, c_int)>,
}

impl StreamCompiler for HIPCompiler {
    fn compile(&self, kernel: &Kernel, fresh: bool) -> Result<ModuleCode> {
        let source = CWriter::prelude(Dialect::HIP).to_owned() + &CWriter::write(Dialect::HIP, kernel);
        let compiler = HIPBackend::runtime_compiler()?;
        // Everything the code depends on.
        let key = |version: &c_int| format!("HIP {version}\n{}\n{source}", self.options.join("\n")).into_bytes();
        let kept = self.cache.as_ref().map(|(cache, version)| (cache, key(version)));
        if !fresh && let Some(bytes) = kept.as_ref().and_then(|(cache, key)| cache.get(key)) {
            return Ok(ModuleCode { bytes, kept: true });
        }
        let bytes = compiler.compile(&source, &self.options).map_err(|message| Error::Compile {
            backend: BackendKind::HIP,
            kernel: kernel.name.clone(),
            message,
        })?;
        if let Some((cache, key)) = kept {
            // The kernel runs all the same when it cannot be kept.
            let _ = cache.put(&key, &bytes);
        }
        Ok(ModuleCode { bytes, kept: false })
    }

    fn entry(&self) -> &'static str {
        CWriter::ENTRY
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
    const DRIVERS: [&'static str; 2] = ["libamdhip64.so.7", "libamdhip64.so.6"];
    #[cfg(not(windows))]
    const COMPILERS: [&'static str; 2] = ["libhiprtc.so.7", "libhiprtc.so.6"];
    #[cfg(windows)]
    const DRIVERS: [&'static str; 2] = ["amdhip64_7.dll", "amdhip64_6.dll"];
    /// The driver contains the compiler.
    #[cfg(windows)]
    const COMPILERS: [&'static str; 2] = Self::DRIVERS;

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
            let function: libloading::Symbol<unsafe extern "C" fn(*mut Properties, c_int) -> c_int> = driver
                .library
                .get(b"hipGetDevicePropertiesR0600")
                .map_err(|e| Error::Unavailable(format!("the HIP driver is older than 6: {e}")))?;
            driver.check(function(&mut *properties, index as c_int))?;
        }
        Ok(properties)
    }

    /// The generation of GPUs an architecture belongs to, such as 12 for
    /// `gfx1200`. The last two digits are the version within it.
    fn generation(architecture: &str) -> Option<u32> {
        let digits = architecture.strip_prefix("gfx")?.split(':').next()?;
        digits.get(..digits.len().checked_sub(2)?)?.parse().ok()
    }

    fn describe(driver: &StreamDriver, index: usize) -> Result<(DeviceInfo, Box<Properties>)> {
        let properties = Self::properties(driver, index)?;
        let architecture = properties.architecture();
        let subgroup_size = match Self::generation(&architecture) {
            Some(9) => 64,
            Some(10..=12) => 32,
            _ => return Err(Error::Unavailable(format!("GPUs of the kind {architecture} are not supported"))),
        };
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
            let function: Symbol<unsafe extern "C" fn(*mut c_int) -> c_int> =
                driver.library.get(b"hipRuntimeGetVersion").ok()?;
            function(&mut version)
        };
        (code == 0 && version > 0).then_some(version)
    }

    pub fn open(index: usize, device: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let driver = Self::driver()?;
        if index >= driver.device_count() {
            return Err(Error::Unavailable(format!("no HIP device {index}")));
        }
        let (info, properties) = Self::describe(driver, index)?;
        let architecture = properties.architecture();
        let options = vec![
            format!("--offload-arch={architecture}"),
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            // Kernels say themselves what may be contracted.
            "-ffp-contract=off".to_owned(),
            // Buffers can be seen as elements of several types.
            "-fno-strict-aliasing".to_owned(),
            // C++ lets compilers believe that loops end. This one would take
            // `while i >= x.len() {}` for a proof that `i` is inside of `x`,
            // and leave out the check that comes after it.
            "-fno-finite-loops".to_owned(),
            format!("-DMIBRI_LANES={}", info.subgroup_size),
        ];
        // Without the version nobody knows whether kept code is still right.
        let cache = device.program_cache.clone().zip(Self::version(driver));
        let max_workgroup = properties.numbers(Properties::MAX_WORKGROUP);
        let mut tiles = Vec::new();
        // Later versions of the generation have other matrix units.
        if ["gfx1200", "gfx1201"].contains(&architecture.split(':').next().unwrap_or_default()) {
            for (a, accumulator) in [(Scalar::F16, Scalar::F32), (Scalar::I8, Scalar::I32)] {
                tiles.push(TileShape { rows: 16, inner: 16, columns: 16, a, b: a, accumulator });
            }
        }
        let target = Target {
            backend: BackendKind::HIP,
            checked,
            subgroup_size: info.subgroup_size,
            textures: TextureModel::Memory,
            own_math: false,
            fma: true,
            exact_fma: true,
            reductions: &[],
            float_atomics: true,
            long_loops: false,
            tiles,
            tile_alignment: 1,
            max_groups: properties.numbers(Properties::MAX_GROUPS),
            // The driver multiplies with 32 bits, and starts what is left.
            max_invocations: Some(u32::MAX),
        };
        Ok(Arc::new(StreamBackend::new(
            driver,
            null_mut(),
            Box::new(HIPCompiler { options, cache }),
            info,
            target,
            max_workgroup,
        )))
    }
}
