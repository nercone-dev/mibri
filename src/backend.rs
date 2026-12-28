//! What a backend implements. Everything above it, from the kernel language to
//! hazard tracking, is shared.

mod command;
#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod cuda;
#[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple", not(target_os = "watchos"))))]
mod failures;
#[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod hip;
pub mod host;
pub mod idle;
mod list;
#[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
pub mod metal;
mod object;
pub mod recorder;
#[cfg(any(
    all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
    all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
))]
mod slots;
#[cfg(all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"))]
mod stream;
#[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
pub mod vulkan;

pub use command::{Command, GroupCount, Resource, Writes};
#[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple", not(target_os = "watchos"))))]
pub(crate) use failures::Failures;
pub use list::Backends;
#[cfg(feature = "surface")]
pub use object::SurfaceObject;
pub use object::{Allocation, Program, QueueObject, SamplerObject, TextureObject};
#[cfg(any(
    all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
    all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
))]
pub(crate) use slots::Slots;

use crate::buffer::MemoryLocation;
use crate::device::{DeviceInfo, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target};
use crate::precompile::Profile;
pub use crate::program::Arguments;
use crate::render::PipelineState;
use crate::system::MemoryStatus;
use crate::texture::{SamplerDescriptor, TextureDescriptor};
pub use crate::texture::{SamplerStorage, TextureMemory, TextureStorage};
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

pub trait Backend: Send + Sync {
    fn info(&self) -> &DeviceInfo;
    /// What kernels are built for.
    fn target(&self) -> &Target;
    /// What kernels have to be built for to be compiled with the program. `None` if
    /// none can be.
    fn profile(&self) -> Option<Profile> {
        None
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>>;

    /// The memory of the device, and what is left of it now.
    fn memory(&self) -> Result<MemoryStatus> {
        Err(self.unsupported("way to tell how much memory is left"))
    }

    /// Lets the device use memory of the host.
    ///
    /// # Safety
    ///
    /// The memory must stay valid until the allocation is dropped.
    unsafe fn import(&self, _pointer: NonNull<u8>, _size: u64) -> Result<Arc<dyn Allocation>> {
        Err(self.unsupported("memory of the host"))
    }

    /// The program waited for the device, perhaps because it is about to end, or
    /// memory ran out. What waits to be freed is freed if nothing uses it. If no
    /// work is left, nothing may go on by itself after this.
    fn settle(&self) {}

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>>;

    /// Whether kernels are noted for a later run, which may use them in other ways.
    fn is_recorded(&self) -> bool {
        false
    }

    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>>;

    fn texture(&self, _descriptor: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        Err(self.unsupported("texture objects"))
    }

    fn sampler(&self, _descriptor: &SamplerDescriptor) -> Result<Arc<dyn SamplerObject>> {
        Err(self.unsupported("sampler objects"))
    }

    fn pipeline(&self, _vertex: &Kernel, _fragment: &Kernel, _state: &PipelineState) -> Result<Arc<dyn Program>> {
        Err(self.unsupported("render pipelines"))
    }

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

    fn unsupported(&self, what: &str) -> Error {
        Error::Unavailable(format!("{} has no {what}", self.info().backend))
    }

    fn as_any(&self) -> &dyn Any;
}
