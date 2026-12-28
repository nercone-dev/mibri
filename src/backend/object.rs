//! What a backend has of the things that programs hold.

use super::Command;
use crate::buffer::MemoryLocation;
use crate::error::Result;
use std::any::Any;
use std::fmt;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

/// Memory of a device. Dropping it frees it.
pub trait Allocation: Send + Sync {
    /// Where kernels find it.
    fn address(&self) -> u64;
    fn size(&self) -> u64;
    /// Where the host finds it, if it does.
    fn mapped(&self) -> Option<NonNull<u8>>;
    fn location(&self) -> MemoryLocation;
    /// Whether the host reads it many times slower than its own memory, as it does
    /// where writes are only collected and nothing is kept in a cache. Then the
    /// device copies it before the host reads.
    fn is_slow_to_read(&self) -> bool {
        matches!(self.location(), MemoryLocation::HostWrite | MemoryLocation::DeviceWrite)
    }
    fn as_any(&self) -> &dyn Any;
}

/// A texture made by the backend.
pub trait TextureObject: Send + Sync {
    /// The handle kernels sample it by, or write it by. `None` if they cannot.
    fn handle(&self, storage: bool) -> Option<u64>;
    fn as_any(&self) -> &dyn Any;
}

pub trait SamplerObject: Send + Sync {
    fn handle(&self) -> u64;
    fn as_any(&self) -> &dyn Any;
}

/// A compiled kernel, or a pair of compiled shaders with their state.
pub trait Program: Send + Sync {
    fn as_any(&self) -> &dyn Any;
}

impl fmt::Debug for dyn Allocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Allocation({} bytes at {:#x})", self.size(), self.address())
    }
}

impl fmt::Debug for dyn TextureObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TextureObject")
    }
}

impl fmt::Debug for dyn SamplerObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SamplerObject")
    }
}

impl fmt::Debug for dyn Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Program")
    }
}

/// Work goes in at one end and is done in order.
pub trait QueueObject: Send + Sync {
    /// Starts the commands once `waits` are done, and gives a number that
    /// grows with each submission.
    ///
    /// # Safety
    ///
    /// Commands do not check anything: their ranges must lie in their memory,
    /// their arguments must be made for their programs, and what kernels reach
    /// must be among the resources. Between barriers, independent commands
    /// may run concurrently. The caller keeps `commands`, and with them
    /// their resources, until the submission is over.
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[crate::commands::Fence]) -> Result<u64>;
    /// Whether a submission is done. An error says that it is over and failed:
    /// its resources are freed then. A backend that cannot tell whether the
    /// work still runs gives `false`.
    fn is_done(&self, submission: u64) -> Result<bool>;
    /// Waits for a submission. Every error but [`Error::Timeout`](crate::Error::Timeout) says that it
    /// is over and failed.
    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()>;
    /// Whether [`submit`](Self::submit) can take a fence of this other queue without
    /// waiting for it. Otherwise the fence is waited for before, while others can still
    /// submit.
    fn can_follow(&self, _other: &dyn QueueObject) -> bool {
        false
    }
    fn as_any(&self) -> &dyn Any;
}

/// A window's contents.
#[cfg(feature = "surface")]
pub trait SurfaceObject: Send {
    fn format(&self) -> crate::TextureFormat;
    /// Makes the images this large, once work on the present ones is done.
    /// Asked for what they are already, it does nothing.
    fn configure(&mut self, width: u32, height: u32, vsync: bool) -> Result<()>;
    /// The next image to draw to. `None` if the surface has to be configured
    /// again first, and [`Error::Timeout`](crate::Error::Timeout) if the window has no image to give
    /// for a while.
    fn acquire(&mut self) -> Result<Option<Arc<dyn TextureObject>>>;
    /// Shows the image from `acquire`, after the work of `queue`.
    fn present(&mut self, queue: &dyn QueueObject) -> Result<()>;
}
