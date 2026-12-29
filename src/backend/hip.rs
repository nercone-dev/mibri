//! AMD's GPUs, through ROCm. What it has in common with CUDA is in `stream`.

mod compiler;
mod properties;

use super::stream::{StreamBackend, StreamDriver};
use super::{Backend, Supply};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions};
use crate::error::{Error, Result};
use crate::ir::Target;
use crate::precompile::Profile;
use compiler::{HIPCompiler, RuntimeCompiler};
use properties::Properties;
use std::ffi::{CStr, c_int};
use std::ptr::null_mut;
use std::sync::{Arc, OnceLock};

pub struct HIPBackend;

impl HIPBackend {
    #[cfg(not(windows))]
    const DRIVERS: [&'static CStr; 2] = [c"libamdhip64.so.7", c"libamdhip64.so.6"];
    #[cfg(windows)]
    const DRIVERS: [&'static CStr; 2] = [c"amdhip64_7.dll", c"amdhip64_6.dll"];

    pub fn list() -> Vec<DeviceInfo> {
        let Ok(driver) = Self::driver() else { return Vec::new() };
        if RuntimeCompiler::get().is_err() {
            return Vec::new();
        }
        let describe = |index| Self::describe(driver, index, &*Properties::new(driver, index)?);
        (0..driver.device_count()).filter_map(|index| describe(index).ok()).collect()
    }

    pub fn open(index: usize, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let driver = Self::driver()?;
        if index >= driver.device_count() {
            return Err(Error::Unavailable(format!("no HIP device {index}")));
        }
        let properties = Properties::new(driver, index)?;
        let info = Self::describe(driver, index, &properties)?;
        // Without the version nobody knows whether kept code is still right.
        let cache = options.program_cache.clone().zip(Self::version(driver));
        let Profile { target, format, .. } = Profile::hip(&properties.architecture())?;
        let target = Target { checked, max_groups: properties.max_groups(), ..target };
        let compiler = Box::new(HIPCompiler { supply: Supply::new(format, options), cache });
        let max_workgroup = properties.max_workgroup();
        Ok(Arc::new(StreamBackend::new(driver, null_mut(), compiler, info, target, max_workgroup)))
    }

    /// Compiles source code for HIP to machine code, which needs no GPU.
    pub fn compile_source(name: &str, source: &[u8], options: &[String]) -> Result<Vec<u8>> {
        RuntimeCompiler::get()?.compile(source, options).map_err(|message| Error::Compile {
            backend: BackendKind::HIP,
            kernel: name.to_owned(),
            message,
        })
    }

    fn driver() -> Result<&'static StreamDriver> {
        static DRIVER: OnceLock<Result<StreamDriver>> = OnceLock::new();
        DRIVER.get_or_init(|| StreamDriver::load(BackendKind::HIP, &Self::DRIVERS)).as_ref().map_err(Clone::clone)
    }

    fn describe(driver: &StreamDriver, index: usize, properties: &Properties) -> Result<DeviceInfo> {
        let subgroup_size = Profile::hip(&properties.architecture())?.info.subgroup_size;
        let memory = driver.device_memory(index)?;
        Ok(DeviceInfo {
            backend: BackendKind::HIP,
            index,
            name: driver.device_name(index)?,
            kind: if properties.is_integrated() { DeviceKind::Integrated } else { DeviceKind::Discrete },
            memory,
            unified_memory: false,
            subgroup_size,
            max_workgroup_invocations: properties.max_invocations(),
            max_shared_memory: properties.shared_memory(),
            max_allocation: memory,
            float64: true,
            float16: true,
            atomic64: true,
            float32_filter: true,
            indirect_draws: false,
        })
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
}
