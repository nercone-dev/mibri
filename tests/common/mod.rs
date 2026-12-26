//! What every test needs: all devices of this machine.

use mibri::{BackendKind, Device, DeviceKind, DeviceOptions, FileCache};
use std::sync::OnceLock;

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
            let devices: Vec<_> = list
                .map(|info| {
                    Device::open(&info, options.clone())
                        .unwrap_or_else(|error| panic!("{} {}: {error}", info.backend, info.name))
                })
                .collect();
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
            let name = format!("{} on {}", device.info().backend, device.info().name);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                test(device);
                // Also so that no work is left when the process ends.
                device.wait().unwrap();
            }));
            if let Err(panic) = result {
                eprintln!("failed: {name}");
                std::panic::resume_unwind(panic);
            }
        }
    }
}
