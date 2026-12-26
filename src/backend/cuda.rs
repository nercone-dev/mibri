//! NVIDIA's GPUs, through nothing but their driver.

use super::Backend;
use super::stream::{ModuleCode, StreamBackend, StreamCompiler, StreamDriver};
use crate::compile::ptx::PTXWriter;
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, Lock};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target, TextureModel};
use libloading::Symbol;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, OnceLock};

struct CUDACompiler {
    architecture: u32,
}

impl StreamCompiler for CUDACompiler {
    fn compile(&self, kernel: &Kernel, _fresh: bool) -> Result<ModuleCode> {
        if kernel.argument_size > PTXWriter::MOST_ARGUMENTS {
            let (name, size, most) = (&kernel.name, kernel.argument_size, PTXWriter::MOST_ARGUMENTS);
            return Err(Error::Kernel(format!("{name}: arguments of {size} bytes; CUDA allows {most}")));
        }
        let mut bytes = PTXWriter::write(kernel, self.architecture).into_bytes();
        // The driver tells text from binaries by itself and reads up to here.
        bytes.push(0);
        Ok(ModuleCode { bytes, kept: false })
    }

    fn entry(&self) -> &'static str {
        PTXWriter::ENTRY
    }
}

pub struct CUDABackend;

impl CUDABackend {
    #[cfg(not(windows))]
    const DRIVERS: [&'static str; 2] = ["libcuda.so.1", "libcuda.so"];
    #[cfg(windows)]
    const DRIVERS: [&'static str; 1] = ["nvcuda.dll"];

    const MAX_INVOCATIONS: c_int = 1;
    const MAX_WORKGROUP: [c_int; 3] = [2, 3, 4];
    const MAX_GROUPS: [c_int; 3] = [5, 6, 7];
    const SHARED_MEMORY: c_int = 8;
    const WARP_SIZE: c_int = 10;
    const INTEGRATED: c_int = 18;
    const CAPABILITY_MAJOR: c_int = 75;
    const CAPABILITY_MINOR: c_int = 76;

    /// Architectures that version 7.0 of PTX knows. Code for one of them runs
    /// on all later ones. On older ones lanes can only move values between
    /// them while the whole warp is in step, which no kernel can be sure of.
    const ARCHITECTURES: [u32; 4] = [70, 72, 75, 80];

    fn driver() -> Result<&'static StreamDriver> {
        static DRIVER: OnceLock<Result<StreamDriver>> = OnceLock::new();
        DRIVER.get_or_init(|| StreamDriver::load(BackendKind::CUDA, &Self::DRIVERS)).as_ref().map_err(Clone::clone)
    }

    fn attribute(driver: &StreamDriver, index: usize, attribute: c_int) -> Result<u32> {
        let mut value = 0;
        // SAFETY: the declaration follows `cuda.h`, and one number is written.
        unsafe {
            let function: Symbol<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int> =
                driver.library.get(b"cuDeviceGetAttribute").map_err(|e| Error::Unavailable(e.to_string()))?;
            driver.check(function(&mut value, attribute, index as c_int))?;
        }
        Ok(value.max(0) as u32)
    }

    fn attributes(driver: &StreamDriver, index: usize, attributes: [c_int; 3]) -> Result<[u32; 3]> {
        let [x, y, z] = attributes.map(|attribute| Self::attribute(driver, index, attribute));
        Ok([x?, y?, z?])
    }

    /// The best architecture code can be made for.
    fn architecture(driver: &StreamDriver, index: usize) -> Result<u32> {
        let major = Self::attribute(driver, index, Self::CAPABILITY_MAJOR)?;
        let minor = Self::attribute(driver, index, Self::CAPABILITY_MINOR)?;
        let capability = major * 10 + minor;
        Self::ARCHITECTURES
            .into_iter()
            .rfind(|architecture| *architecture <= capability)
            .ok_or_else(|| Error::Unavailable(format!("GPUs of compute capability {major}.{minor} are too old")))
    }

    fn describe(driver: &StreamDriver, index: usize) -> Result<DeviceInfo> {
        Self::architecture(driver, index)?;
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
        let mut context = null_mut();
        // SAFETY: the declaration follows `cuda.h`, and one pointer is written.
        unsafe {
            let function: Symbol<unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int> =
                driver.library.get(b"cuDevicePrimaryCtxRetain").map_err(|e| Error::Unavailable(e.to_string()))?;
            driver.check(function(&mut context, index as c_int))?;
        }
        contexts.insert(index, context as usize);
        Ok(context)
    }

    pub fn open(index: usize, _options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let driver = Self::driver()?;
        if index >= driver.device_count() {
            return Err(Error::Unavailable(format!("no CUDA device {index}")));
        }
        let info = Self::describe(driver, index)?;
        let compiler = CUDACompiler { architecture: Self::architecture(driver, index)? };
        let target = Target {
            backend: BackendKind::CUDA,
            checked,
            subgroup_size: info.subgroup_size,
            textures: TextureModel::Memory,
            own_math: true,
            fma: true,
            exact_fma: true,
            reductions: &[],
            float_atomics: true,
            long_loops: false,
            tiles: PTXWriter::tiles(compiler.architecture),
            // Neighbours are read a word at a time.
            tile_alignment: 4,
            max_groups: Self::attributes(driver, index, Self::MAX_GROUPS)?,
            max_invocations: None,
        };
        let max_workgroup = Self::attributes(driver, index, Self::MAX_WORKGROUP)?;
        let context = Self::context(driver, index)?;
        Ok(Arc::new(StreamBackend::new(driver, context, Box::new(compiler), info, target, max_workgroup)))
    }
}
