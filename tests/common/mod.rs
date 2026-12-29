//! What several test programs need: the devices of this machine, random numbers and directories.
#![allow(dead_code, unused_imports, reason = "each program uses a part of it")]

mod directory;
mod random;
mod recording;

pub use directory::Directory;
pub use random::Random;
pub use recording::Recording;

use mibri::compile::processor::Processor;
use mibri::{
    BackendKind, Device, DeviceInfo, DeviceKind, DeviceOptions, Engine, Engines, FileCache, Precompiled, Result,
};
use std::sync::OnceLock;

/// The kernels that an earlier run of these tests noted (`.docs/testing.md`).
#[cfg(mibri_precompiled)]
#[allow(warnings, clippy::all)]
mod kernels {
    include!(concat!(env!("MIBRI_TEST_KERNELS"), "/", env!("CARGO_CRATE_NAME"), "/mibri/kernels.rs"));
}

pub struct Devices;

impl Devices {
    /// Whether kernels become a part of the tests, which takes much longer than to compile them
    /// while these run.
    pub fn compile_ahead() -> bool {
        cfg!(mibri_precompiled) || Recording::directory().is_some()
    }

    /// Every device, or those of the backend in `MIBRI_BACKEND`.
    pub fn all() -> &'static [Device] {
        static DEVICES: OnceLock<Vec<Device>> = OnceLock::new();
        DEVICES.get_or_init(|| {
            let wanted = std::env::var("MIBRI_BACKEND").ok().map(|name| {
                BackendKind::from_name(&name).unwrap_or_else(|| panic!("MIBRI_BACKEND names no backend: {name}"))
            });
            let list = Device::list().into_iter().filter(|info| wanted.is_none_or(|b| info.backend == b));
            // HIP takes minutes to compile all kernels of the tests.
            let cache = std::env::var_os("MIBRI_TEST_CACHE").map(|path| FileCache::open(path).unwrap());
            let options = DeviceOptions { validation: true, program_cache: cache, ..DeviceOptions::default() };
            let devices: Vec<_> = list.flat_map(|info| Self::open(&info, &options)).collect();
            assert!(!devices.is_empty(), "no device to test");
            devices
        })
    }

    /// A device once for each engine that it has.
    fn open(info: &DeviceInfo, options: &DeviceOptions) -> Vec<Device> {
        if let Some(directory) = Recording::directory() {
            return vec![Recording::device(info, options.clone(), directory)];
        }
        let open = |options: DeviceOptions| {
            let device = Device::open(info, options);
            device.unwrap_or_else(|error| panic!("{} {}: {error}", info.backend, info.name))
        };
        #[cfg(mibri_precompiled)]
        return vec![open(DeviceOptions {
            precompiled: vec![&kernels::PRECOMPILED],
            engines: Engines::only(Engine::Precompiled),
            ..options.clone()
        })];
        #[cfg(not(mibri_precompiled))]
        {
            if info.backend != BackendKind::CPU {
                return vec![open(options.clone())];
            }
            let with = |engine: Engine, cpu_subgroup_size: Option<u32>| {
                open(DeviceOptions { engines: Engines::only(engine), cpu_subgroup_size, ..options.clone() })
            };
            // The interpreter has rows that not every subgroup fills.
            let mut devices = vec![with(Engine::Interpreter, None), with(Engine::Interpreter, Some(8))];
            if Processor::has_jit() {
                devices.push(with(Engine::JIT, None));
                // (As many as some kernels get by themselves.)
                devices.push(with(Engine::JIT, Some(16)));
            }
            devices
        }
    }

    /// The same hardware as another device.
    pub fn another(device: &Device) -> Device {
        Device::open(device.info(), DeviceOptions::default()).unwrap()
    }

    /// The processor, if there is a backend for it.
    pub fn processor(options: DeviceOptions) -> Option<Device> {
        let info = Device::list().into_iter().find(|info| info.backend == BackendKind::CPU)?;
        Some(Device::open(&info, options).unwrap())
    }

    /// As if the program had kernels for this processor, but none that anybody asks for.
    pub fn no_kernels() -> &'static Precompiled {
        let processors = vec![(Processor::of_host().instructions, Processor::LANES)].leak();
        // SAFETY: there is no code in it.
        Box::leak(Box::new(unsafe { Precompiled::new(processors, &[]) }))
    }

    /// Whether results have to be exact. Some drivers of Vulkan have no product
    /// and sum that rounds once; Mesa's software rasterizer also rounds halves
    /// of `f64` in the wrong direction and takes small numbers for zero.
    pub fn is_exact(device: &Device) -> bool {
        device.info().kind != DeviceKind::Software && device.backend().target().exact_fma
    }

    /// Runs a test on every device and says which one failed.
    #[track_caller]
    pub fn each(test: impl Fn(&Device)) {
        for device in Self::all() {
            let (info, lanes) = (device.info(), device.info().subgroup_size);
            let name = format!("{} on {} with {lanes} lanes", info.backend, info.name);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                test(device);
                // Also so that no work is left when the process ends.
                device.wait().unwrap();
            }));
            Recording::compile();
            if let Err(panic) = result {
                eprintln!("failed: {name}");
                std::panic::resume_unwind(panic);
            }
        }
    }

    /// The same on processors only, once for each engine.
    #[track_caller]
    pub fn each_processor(test: impl Fn(&Device)) {
        Self::each(|device| {
            if device.info().backend == BackendKind::CPU {
                test(device);
            }
        });
    }
}
