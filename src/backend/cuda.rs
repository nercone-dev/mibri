//! NVIDIA's GPUs, through nothing but their driver.

use super::Backend;
use super::stream::{ModuleCode, StreamBackend, StreamCompiler, StreamDriver};
use crate::compile::ptx::PTXWriter;
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, Lock};
use crate::engine::Supply;
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::{Format, Profile};
use std::collections::HashMap;
use std::ffi::{CStr, c_int, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, OnceLock};

struct CUDACompiler {
    supply: Supply,
}

impl StreamCompiler for CUDACompiler {
    fn compile(&self, kernel: &Kernel, _fresh: bool) -> Result<ModuleCode> {
        let bytes = self.supply.code(kernel)?.into_bytes();
        Ok(ModuleCode { bytes, kept: false })
    }

    fn entry(&self) -> &'static str {
        PTXWriter::ENTRY
    }

    fn format(&self) -> &Format {
        self.supply.format()
    }
}

pub struct CUDABackend;

impl CUDABackend {
    #[cfg(not(windows))]
    const DRIVERS: [&'static CStr; 2] = [c"libcuda.so.1", c"libcuda.so"];
    #[cfg(windows)]
    const DRIVERS: [&'static CStr; 1] = [c"nvcuda.dll"];

    const MAX_INVOCATIONS: c_int = 1;
    const MAX_WORKGROUP: [c_int; 3] = [2, 3, 4];
    const MAX_GROUPS: [c_int; 3] = [5, 6, 7];
    const SHARED_MEMORY: c_int = 8;
    const WARP_SIZE: c_int = 10;
    const INTEGRATED: c_int = 18;
    const CAPABILITY_MAJOR: c_int = 75;
    const CAPABILITY_MINOR: c_int = 76;

    fn driver() -> Result<&'static StreamDriver> {
        static DRIVER: OnceLock<Result<StreamDriver>> = OnceLock::new();
        DRIVER.get_or_init(|| StreamDriver::load(BackendKind::CUDA, &Self::DRIVERS)).as_ref().map_err(Clone::clone)
    }

    fn attribute(driver: &StreamDriver, index: usize, attribute: c_int) -> Result<u32> {
        let (mut value, device) = (0, driver.device(index)?);
        // SAFETY: the declaration follows `cuda.h`, and one number is written.
        unsafe {
            let function: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int =
                driver.library.get(c"cuDeviceGetAttribute").map_err(Error::Unavailable)?;
            driver.check(function(&mut value, attribute, device))?;
        }
        Ok(value.max(0) as u32)
    }

    fn attributes(driver: &StreamDriver, index: usize, attributes: [c_int; 3]) -> Result<[u32; 3]> {
        let [x, y, z] = attributes.map(|attribute| Self::attribute(driver, index, attribute));
        Ok([x?, y?, z?])
    }

    /// What kernels are made for.
    fn profile(driver: &StreamDriver, index: usize) -> Result<Profile> {
        let major = Self::attribute(driver, index, Self::CAPABILITY_MAJOR)?;
        let minor = Self::attribute(driver, index, Self::CAPABILITY_MINOR)?;
        Profile::cuda(major * 10 + minor)
    }

    fn describe(driver: &StreamDriver, index: usize) -> Result<DeviceInfo> {
        Self::profile(driver, index)?;
        let lanes = Self::attribute(driver, index, Self::WARP_SIZE)?;
        if lanes != PTXWriter::LANES {
            return Err(Error::Unavailable(format!("warps of {lanes} lanes are not supported")));
        }
        let integrated = Self::attribute(driver, index, Self::INTEGRATED)? != 0;
        let memory = driver.device_memory(index)?;
        Ok(DeviceInfo {
            backend: BackendKind::CUDA,
            index,
            name: driver.device_name(index)?,
            kind: if integrated { DeviceKind::Integrated } else { DeviceKind::Discrete },
            memory,
            unified_memory: false,
            subgroup_size: lanes,
            max_workgroup_invocations: Self::attribute(driver, index, Self::MAX_INVOCATIONS)?,
            max_shared_memory: Self::attribute(driver, index, Self::SHARED_MEMORY)?,
            max_allocation: memory,
            float64: true,
            float16: true,
            atomic64: true,
            float32_filter: true,
            indirect_draws: false,
        })
    }

    pub fn list() -> Vec<DeviceInfo> {
        let Ok(driver) = Self::driver() else { return Vec::new() };
        (0..driver.device_count()).filter_map(|index| Self::describe(driver, index).ok()).collect()
    }

    /// The context of a device, which is kept for the whole process.
    fn context(driver: &StreamDriver, index: usize) -> Result<*mut c_void> {
        static CONTEXTS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
        let mut contexts = Lock::get(&CONTEXTS);
        let contexts = contexts.get_or_insert_default();
        if let Some(context) = contexts.get(&index) {
            return Ok(*context as *mut c_void);
        }
        let (mut context, device) = (null_mut(), driver.device(index)?);
        // SAFETY: the declaration follows `cuda.h`, and one pointer is written.
        unsafe {
            let function: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int =
                driver.library.get(c"cuDevicePrimaryCtxRetain").map_err(Error::Unavailable)?;
            driver.check(function(&mut context, device))?;
        }
        contexts.insert(index, context as usize);
        Ok(context)
    }

    pub fn open(index: usize, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let driver = Self::driver()?;
        if index >= driver.device_count() {
            return Err(Error::Unavailable(format!("no CUDA device {index}")));
        }
        let info = Self::describe(driver, index)?;
        let Profile { target, format, .. } = Self::profile(driver, index)?;
        let target = Target { checked, max_groups: Self::attributes(driver, index, Self::MAX_GROUPS)?, ..target };
        let compiler = CUDACompiler { supply: Supply::new(format, options) };
        let max_workgroup = Self::attributes(driver, index, Self::MAX_WORKGROUP)?;
        let context = Self::context(driver, index)?;
        Ok(Arc::new(StreamBackend::new(driver, context, Box::new(compiler), info, target, max_workgroup)))
    }
}
