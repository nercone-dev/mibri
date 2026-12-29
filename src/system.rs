//! What systems and processors do in different ways, and the memory and locks of the host.

mod atomic;
mod float;
#[allow(dead_code)] // (Some helpers are only for some backends, and not every build has those.)
mod host;
#[allow(dead_code)]
#[cfg(any(unix, windows))]
mod library;
mod lock;
mod memory;

pub(crate) use atomic::AtomicU64;
pub(crate) use float::FloatMode;
pub(crate) use host::{AlignedMemory, HostMemory};
#[allow(unused_imports)]
#[cfg(any(unix, windows))]
pub(crate) use library::Library;
pub(crate) use lock::Lock;
pub use memory::MemoryStatus;
#[cfg(target_vendor = "apple")]
pub(crate) use memory::System;
