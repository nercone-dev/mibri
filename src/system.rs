//! What the systems and processors that Mibri runs on do in different ways.

mod atomic;
mod float;
#[cfg(any(
    all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"),
    all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
))]
mod library;
mod memory;

pub(crate) use atomic::AtomicU64;
pub(crate) use float::FloatMode;
#[cfg(any(
    all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"),
    all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
))]
pub(crate) use library::Library;
pub use memory::MemoryStatus;
#[cfg(target_vendor = "apple")]
pub(crate) use memory::System;
