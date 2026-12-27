//! What every test needs: all devices of this machine.

use mibri::backend::Backends;
use mibri::compile::processor::Processor;
use mibri::{
    BackendKind, Device, DeviceInfo, DeviceKind, DeviceOptions, Engine, Engines, FileCache, Precompiled, Precompiler,
};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// The kernels that an earlier run of these tests noted (`.docs/testing.md`).
#[cfg(mibri_precompiled)]
static KERNELS: Precompiled = include!(concat!(env!("MIBRI_TEST_KERNELS"), "/", env!("CARGO_CRATE_NAME"), "/mibri.rs"));

/// Notes the kernels of all tests, and compiles them after each.
struct Recording;

static RECORDED: Mutex<Option<Precompiler>> = Mutex::new(None);

impl Recording {
    /// The same device, whose kernels are built as if they were to be compiled.
    fn device(info: &DeviceInfo, options: DeviceOptions, directory: PathBuf) -> Device {
        let processors = vec![(Processor::of_host().instructions, Processor::LANES)].leak();
        // SAFETY: there is no code in it.
        let nothing = Box::leak(Box::new(unsafe { Precompiled::new(processors, &[]) }));
        let options = DeviceOptions { precompiled: vec![nothing], ..options };
        let mut recorded = RECORDED.lock().unwrap();
        if recorded.is_none() {
            let directory = directory.join(env!("CARGO_CRATE_NAME"));
            *recorded = Some(Precompiler::new(directory));
            // SAFETY: the function is a part of the C library.
            assert_eq!(unsafe { atexit(Self::finish) }, 0);
        }
        let backend = Backends::open(info, &options, true).unwrap();
        let backend = recorded.as_ref().unwrap().recorder(backend).unwrap();
        // SAFETY: it does what Mibri's own backend does.
        unsafe { Device::from_backend(backend, &options) }.unwrap()
    }

    /// Compiles what is new. (Not only when the process ends: by then HIP's
    /// compiler is gone.)
    extern "C" fn finish() {
        if let Ok(mut recorded) = RECORDED.lock()
            && let Some(precompiler) = &mut *recorded
            && let Err(error) = precompiler.finish()
        {
            eprintln!("the kernels were not compiled: {error}");
        }
    }
}

unsafe extern "C" {
    fn atexit(function: extern "C" fn()) -> std::ffi::c_int;
}

pub struct Devices;

impl Devices {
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
            // The processor has several engines, and each of them runs every test. The
            // interpreter has rows that not every subgroup fills.
            let ways = |info: DeviceInfo| -> Vec<Device> {
                let open = |options: DeviceOptions| {
                    let device = Device::open(&info, options);
                    device.unwrap_or_else(|error| panic!("{} {}: {error}", info.backend, info.name))
                };
                if let Some(directory) = std::env::var_os("MIBRI_TEST_RECORD") {
                    return vec![Recording::device(&info, options.clone(), directory.into())];
                }
                #[cfg(mibri_precompiled)]
                let options = DeviceOptions {
                    precompiled: vec![&KERNELS],
                    engines: Engines::only(Engine::Precompiled),
                    ..options.clone()
                };
                if info.backend != BackendKind::CPU || cfg!(mibri_precompiled) {
                    return vec![open(options.clone())];
                }
                let interpreter = Engines::only(Engine::Interpreter);
                let mut devices = vec![
                    open(DeviceOptions { engines: interpreter, ..options.clone() }),
                    open(DeviceOptions { engines: interpreter, cpu_subgroup_size: Some(8), ..options.clone() }),
                ];
                if Processor::has_jit() {
                    devices.push(open(DeviceOptions { engines: Engines::only(Engine::JIT), ..options.clone() }));
                }
                devices
            };
            let devices: Vec<_> = list.flat_map(ways).collect();
            assert!(!devices.is_empty(), "no device to test");
            devices
        })
    }

    /// Whether results have to be exact. Some drivers of Vulkan have no product
    /// and sum that rounds once; Mesa's software rasterizer also rounds halves
    /// of `f64` in the wrong direction and takes small numbers for zero.
    #[allow(dead_code)]
    pub fn is_exact(device: &Device) -> bool {
        device.info().kind != DeviceKind::Software && device.backend().target().exact_fma
    }

    /// Runs a test on every device and says which one failed.
    #[allow(dead_code)]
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
            Recording::finish();
            if let Err(panic) = result {
                eprintln!("failed: {name}");
                std::panic::resume_unwind(panic);
            }
        }
    }
}
