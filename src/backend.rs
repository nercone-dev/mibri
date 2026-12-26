//! What a backend implements. Everything above it, from the kernel language to
//! hazard tracking, is shared.

#[cfg(any(feature = "cuda", feature = "hip"))]
mod stream;

#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
#[cfg(all(feature = "vulkan", not(target_vendor = "apple")))]
pub mod vulkan;

use crate::buffer::MemoryLocation;
use crate::device::{BackendKind, DeviceInfo, DeviceOptions, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Access, Kernel, Target};
use crate::memory::MemoryStatus;
use crate::render::{PipelineState, RenderPass};
use crate::texture::{SamplerDescriptor, SamplerStorage, TextureDescriptor, TextureMemory, TextureRegion};
use std::any::Any;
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

/// Something a command works on.
#[derive(Clone)]
pub enum Resource {
    /// `range` in bytes; `None` for all of it.
    Memory {
        memory: Arc<dyn Allocation>,
        range: Option<(u64, u64)>,
    },
    Texture(TextureMemory),
    Sampler(SamplerStorage),
}

impl Resource {
    /// Whether both are the same part of the same thing.
    pub fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Memory { memory, range }, Self::Memory { memory: other, range: others }) => {
                Arc::ptr_eq(memory, other) && range == others
            }
            (Self::Texture(texture), Self::Texture(other)) => texture.is(other),
            (Self::Sampler(SamplerStorage::Object(own)), Self::Sampler(SamplerStorage::Object(other))) => {
                Arc::ptr_eq(own, other)
            }
            (Self::Sampler(SamplerStorage::Memory(own)), Self::Sampler(SamplerStorage::Memory(other))) => {
                Arc::ptr_eq(own, other)
            }
            _ => false,
        }
    }
}

/// How many workgroups run.
#[derive(Clone)]
pub enum GroupCount {
    Direct([u32; 3]),
    /// Three `u32` in memory, at this byte offset.
    Indirect(Arc<dyn Allocation>, u64),
}

/// One step of the work submitted to a queue.
#[derive(Clone)]
pub enum Command {
    Dispatch {
        program: Arc<dyn Program>,
        arguments: Vec<u8>,
        workgroup: [u32; 3],
        groups: GroupCount,
        resources: Vec<(Resource, Access)>,
        /// Whether what it writes is just what it reads. Of no use to a backend.
        copies: bool,
    },
    /// Offsets and size in bytes.
    Copy {
        from: (Arc<dyn Allocation>, u64),
        to: (Arc<dyn Allocation>, u64),
        size: u64,
    },
    /// Offset and size are multiples of four.
    Fill {
        memory: Arc<dyn Allocation>,
        offset: u64,
        size: u64,
        value: u32,
    },
    /// The texels in memory are packed.
    CopyToTexture {
        from: (Arc<dyn Allocation>, u64),
        texture: TextureMemory,
        region: TextureRegion,
    },
    CopyFromTexture {
        texture: TextureMemory,
        region: TextureRegion,
        to: (Arc<dyn Allocation>, u64),
    },
    Render(RenderPass),
    /// What comes after sees the effects of what came before.
    Barrier,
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
    /// must be among the resources. The caller keeps `commands`, and with them
    /// their resources, until the submission is over.
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[crate::commands::Fence]) -> Result<u64>;
    /// Whether a submission is done. An error says that it is over and failed:
    /// its resources are freed then. A backend that cannot tell whether the
    /// work still runs gives `false`.
    fn is_done(&self, submission: u64) -> Result<bool>;
    /// Waits for a submission. Every error but [`Error::Timeout`] says that it
    /// is over and failed.
    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()>;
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

pub trait Backend: Send + Sync {
    fn info(&self) -> &DeviceInfo;
    /// What kernels are built for.
    fn target(&self) -> &Target;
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

/// The free places of a table that kernels find textures in.
#[cfg(any(all(feature = "vulkan", not(target_vendor = "apple")), all(feature = "metal", target_vendor = "apple")))]
pub(crate) struct Slots {
    free: Vec<u32>,
    next: u32,
    limit: u32,
}

#[cfg(any(all(feature = "vulkan", not(target_vendor = "apple")), all(feature = "metal", target_vendor = "apple")))]
impl Slots {
    pub fn new(limit: u32) -> Self {
        Self { free: Vec::new(), next: 0, limit }
    }

    pub fn take(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            let slot = (self.next < self.limit).then_some(self.next)?;
            self.next += 1;
            Some(slot)
        })
    }

    pub fn give(&mut self, slot: u32) {
        self.free.push(slot);
    }
}

/// The backends of this build.
pub struct Backends;

impl Backends {
    /// Every device that can be opened now.
    pub fn list() -> Vec<DeviceInfo> {
        let devices: Vec<Vec<DeviceInfo>> = Vec::from([
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            metal::MetalBackend::list(),
            #[cfg(all(feature = "vulkan", not(target_vendor = "apple")))]
            vulkan::VulkanBackend::list(),
            #[cfg(feature = "cuda")]
            cuda::CUDABackend::list(),
            #[cfg(feature = "hip")]
            hip::HIPBackend::list(),
            #[cfg(feature = "cpu")]
            cpu::CPUBackend::list(),
        ]);
        devices.concat()
    }

    /// `checked` says whether kernels keep indices inside of buffers.
    pub fn open(info: &DeviceInfo, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let backend: BackendKind = info.backend;
        match backend {
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            BackendKind::Metal => Ok(Arc::new(metal::MetalBackend::open(info.index, options, checked)?)),
            #[cfg(all(feature = "vulkan", not(target_vendor = "apple")))]
            BackendKind::Vulkan => Ok(Arc::new(vulkan::VulkanBackend::open(info.index, options, checked)?)),
            #[cfg(feature = "cuda")]
            BackendKind::CUDA => cuda::CUDABackend::open(info.index, options, checked),
            #[cfg(feature = "hip")]
            BackendKind::HIP => hip::HIPBackend::open(info.index, options, checked),
            #[cfg(feature = "cpu")]
            BackendKind::CPU => Ok(Arc::new(cpu::CPUBackend::open(options, checked)?)),
            #[allow(unreachable_patterns)]
            backend => {
                let _ = (options, checked);
                Err(Error::Unavailable(format!("this build has no {backend} backend")))
            }
        }
    }
}
