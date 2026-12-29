//! The backends of this build.

use super::Backend;
use crate::device::{BackendKind, DeviceInfo, DeviceOptions};
use crate::error::{Error, Result};
use std::sync::Arc;

/// The backends of this build.
pub struct Backends;

impl Backends {
    const ALL: &[Entry] = &[
        #[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
        Entry {
            kind: BackendKind::Metal,
            list: super::metal::MetalBackend::list,
            open: super::metal::MetalBackend::open,
        },
        #[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
        Entry {
            kind: BackendKind::Vulkan,
            list: super::vulkan::VulkanBackend::list,
            open: super::vulkan::VulkanBackend::open,
        },
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
        Entry { kind: BackendKind::CUDA, list: super::cuda::CUDABackend::list, open: super::cuda::CUDABackend::open },
        #[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
        Entry { kind: BackendKind::HIP, list: super::hip::HIPBackend::list, open: super::hip::HIPBackend::open },
        #[cfg(feature = "cpu")]
        Entry { kind: BackendKind::CPU, list: super::cpu::CPUBackend::list, open: super::cpu::CPUBackend::open },
    ];

    /// Every device of a backend that can be opened now. Loads the driver of this
    /// backend only.
    pub fn list(kind: BackendKind) -> Vec<DeviceInfo> {
        Self::ALL.iter().filter(|entry| entry.kind == kind).flat_map(|entry| (entry.list)()).collect()
    }

    /// `checked` says whether kernels keep indices inside of buffers.
    pub fn open(info: &DeviceInfo, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let entry = Self::ALL.iter().find(|entry| entry.kind == info.backend);
        let entry = entry.ok_or_else(|| Error::Unavailable(format!("this build has no {} backend", info.backend)))?;
        let backend = (entry.open)(info.index, options, checked)?;
        // Devices come and go, and with them their numbers.
        let opened = backend.info();
        if (&opened.name, opened.kind) != (&info.name, info.kind) {
            let message = format!("{} is not where it was: `Device::list` gives the devices there are now", info.name);
            return Err(Error::Unavailable(message));
        }
        Ok(backend)
    }
}

/// How to find and open the devices of a backend.
struct Entry {
    kind: BackendKind,
    list: fn() -> Vec<DeviceInfo>,
    open: fn(usize, &DeviceOptions, bool) -> Result<Arc<dyn Backend>>,
}
