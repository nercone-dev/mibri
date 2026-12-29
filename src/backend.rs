//! What a backend implements, and the backends there are.
//!
//! [`Backend`] is a device. It makes the objects that programs hold: memory ([`Allocation`]),
//! compiled kernels ([`Program`]), textures, samplers, surfaces, and queues ([`QueueObject`]).
//! A queue gets its work as a list of [`Command`]s. All that is above, from the kernel language to
//! the order in which commands may run, is the same for every backend, and has checked what it
//! passes on: sizes and ranges, limits of the device, and that what is dropped is not in use.
//!
//! | Module | |
//! |---|---|
//! | `cpu`, `cuda`, `hip`, `metal`, `vulkan` | The backends. A build has those that its features and its system allow ([`Backends`]) |
//! | `stream` | What CUDA and HIP have in common |
//! | `rehearsal` | Devices that compute nothing, or pass everything on |
//! | `command`, `render` | What a queue is told to do |
//! | `shared` | Helpers of the backends |

mod command;
mod list;
pub mod rehearsal;
mod render;
#[allow(dead_code, unused_imports)] // (Some helpers are only for some backends, and not every build has those.)
mod shared;

#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod cuda;
#[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod hip;
#[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
pub mod metal;
#[cfg(all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"))]
mod stream;
#[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
pub mod vulkan;

pub use command::{Command, GroupCount, Resource, Writes};
pub use list::Backends;
pub use render::{ColorAttachment, Draw, PipelineState, RenderPass, Vertices};
pub use shared::{DriverCode, HostAllocation, Supply};
#[allow(unused_imports)]
pub(crate) use shared::{Failures, Slots};

pub use crate::invocation::Arguments;
pub use crate::texture::{SamplerStorage, TextureMemory, TextureStorage};

use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::device::{DeviceInfo, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
use crate::system::MemoryStatus;
use crate::texture::{SamplerDescriptor, TextureDescriptor};
use std::any::Any;
use std::fmt;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

/// A device that was opened.
///
/// What has a default is optional: a backend that leaves it out refuses with an error. Textures
/// and render passes are then made of memory and kernels instead.
pub trait Backend: Send + Sync {
    /// What programs get to know of the device.
    fn info(&self) -> &DeviceInfo;

    /// What kernels are built for: types, lanes, limits, and which operations there are.
    fn target(&self) -> &Target;

    /// What kernels have to be built for to be compiled with the program. `None` if
    /// none can be.
    fn profile(&self) -> Option<Profile> {
        None
    }

    /// New memory, which may hold anything.
    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>>;

    /// Lets the device use memory of the host.
    ///
    /// # Safety
    ///
    /// The memory must stay valid until the allocation is dropped.
    unsafe fn import(&self, _pointer: NonNull<u8>, _size: u64) -> Result<Arc<dyn Allocation>> {
        Err(self.unsupported("memory of the host"))
    }

    /// The memory of the device, and what is left of it now.
    fn memory(&self) -> Result<MemoryStatus> {
        Err(self.unsupported("way to tell how much memory is left"))
    }

    /// Frees what waits to be freed, if nothing uses it. This is called after the program
    /// waited for the device, perhaps because it is about to end. If no work is left, nothing
    /// may go on by itself afterwards.
    fn settle(&self) {}

    /// The same when memory ran out, before what failed is tried once more: also gives back
    /// what is only kept to be faster later.
    fn make_room(&self) {
        self.settle();
    }

    /// Compiles a compute kernel, which was built for [`target`](Self::target).
    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>>;

    /// Whether kernels are noted for a later run, which may start them in other ways. Then
    /// every form of a kernel is compiled at once, and not only the one that is needed now.
    fn is_recorded(&self) -> bool {
        false
    }

    /// A new queue. Work on different queues has no order, unless one waits for a [`Fence`].
    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>>;

    /// A new texture, all zeros.
    fn texture(&self, _descriptor: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        Err(self.unsupported("texture objects"))
    }

    fn sampler(&self, _descriptor: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
        Err(self.unsupported("sampler objects"))
    }

    /// Compiles a pair of shaders for the draws of a render pass.
    fn pipeline(&self, _vertex: &Kernel, _fragment: &Kernel, _state: &PipelineState) -> Result<Arc<dyn Program>> {
        Err(self.unsupported("render pipelines"))
    }

    /// The contents of a window.
    ///
    /// # Safety
    ///
    /// The window must outlive the surface.
    #[cfg(feature = "surface")]
    unsafe fn surface(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        _window: raw_window_handle::RawWindowHandle,
    ) -> Result<Box<dyn SurfaceObject>> {
        Err(self.unsupported("surfaces"))
    }

    /// The error for what this backend does not have. Not to be implemented.
    fn unsupported(&self, what: &str) -> Error {
        Error::Unavailable(format!("{} has no {what}", self.info().backend))
    }

    fn as_any(&self) -> &dyn Any;
}

/// Memory of a device. Dropping it frees it.
pub trait Allocation: Send + Sync {
    /// Where kernels find it.
    fn address(&self) -> u64;

    /// In bytes, as it was asked for.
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

/// A compiled kernel, or a pair of compiled shaders with their state.
pub trait Program: Send + Sync {
    fn as_any(&self) -> &dyn Any;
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
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64>;

    /// Whether a submission is done. An error says that it is over and failed:
    /// its resources are freed then. A backend that cannot tell whether the
    /// work still runs gives `false`.
    fn is_done(&self, submission: u64) -> Result<bool>;

    /// Waits for a submission. Every error but [`Error::Timeout`] says that it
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

/// A texture made by the backend.
pub trait TextureObject: Send + Sync {
    /// The number kernels sample it by, or write it by if it is a `storage` texture. `None` if
    /// they cannot.
    fn handle(&self, storage: bool) -> Option<u64>;

    fn as_any(&self) -> &dyn Any;
}

/// A sampler made by the backend.
pub trait SamplerObject: Send + Sync {
    /// The number kernels find it by.
    fn handle(&self) -> u64;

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
    /// again first, and [`Error::Timeout`] if the window has no image to give
    /// for a while.
    fn acquire(&mut self) -> Result<Option<Arc<dyn TextureObject>>>;

    /// Shows the image from `acquire`, after the work of `queue`.
    fn present(&mut self, queue: &dyn QueueObject) -> Result<()>;
}

impl fmt::Debug for dyn Allocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Allocation({} bytes at {:#x})", self.size(), self.address())
    }
}

impl fmt::Debug for dyn Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Program")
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
