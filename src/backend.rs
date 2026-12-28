//! What a backend implements. Everything above it, from the kernel language to
//! hazard tracking, is shared.

#[cfg(all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"))]
mod stream;

#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod cuda;
#[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
pub mod hip;
pub mod host;
pub mod idle;
#[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
pub mod metal;
pub mod recorder;
#[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
pub mod vulkan;

use crate::buffer::MemoryLocation;
use crate::device::{BackendKind, DeviceInfo, DeviceOptions, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Access, Kernel, Target};
use crate::memory::MemoryStatus;
use crate::precompile::Profile;
pub use crate::program::Arguments;
use crate::render::{PipelineState, RenderPass};
use crate::texture::{SamplerDescriptor, TextureDescriptor, TextureRegion};
pub use crate::texture::{SamplerStorage, TextureMemory, TextureStorage};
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

/// Something a command works on.
#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
pub enum GroupCount {
    Direct([u32; 3]),
    /// Three `u32` in memory, at this byte offset.
    Indirect(Arc<dyn Allocation>, u64),
}

/// What is known about the memory that a dispatch may write to. It says who learns of work
/// that failed; a backend has no use for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writes {
    /// What the kernel computes. It counts as all of the memory, as nobody can tell.
    Results,
    /// Just what it reads, to all of the memory.
    Copy,
    /// The same, but it leaves out some of the memory.
    CopyWithGaps,
}

/// One step of the work submitted to a queue.
#[derive(Clone, Debug)]
pub enum Command {
    Dispatch {
        program: Arc<dyn Program>,
        arguments: Arguments,
        workgroup: [u32; 3],
        groups: GroupCount,
        resources: Arc<[(Resource, Access)]>,
        writes: Writes,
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

impl Command {
    /// A run of adjoining copies or fills may go to the driver together.
    /// Keep the original ranges in the schedule, including for reporting a
    /// failed write to just one of them. Never look past a barrier.
    #[cfg(any(
        test,
        feature = "cpu",
        all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"),
        all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
        all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
    ))]
    pub(crate) fn merged(&self, rest: &[Self]) -> Option<(Self, usize)> {
        match self {
            Self::Copy { from, to, size } => {
                let mut total = *size;
                let mut count = 0;
                for command in rest {
                    let Self::Copy { from: next, to: dest, size } = command else { break };
                    if !Arc::ptr_eq(&from.0, &next.0)
                        || !Arc::ptr_eq(&to.0, &dest.0)
                        || from.1 + total != next.1
                        || to.1 + total != dest.1
                    {
                        break;
                    }
                    // Two legal copies within a buffer may overlap when joined.
                    if Arc::ptr_eq(&from.0, &to.0) && from.1.abs_diff(to.1) < total + size {
                        break;
                    }
                    total += size;
                    count += 1;
                }
                (count > 0).then(|| (Self::Copy { from: from.clone(), to: to.clone(), size: total }, count))
            }
            Self::Fill { memory, offset, size, value } => {
                let mut total = *size;
                let mut count = 0;
                for command in rest {
                    let Self::Fill { memory: next, offset: at, size, value: word } = command else { break };
                    if !Arc::ptr_eq(memory, next) || *offset + total != *at || value != word {
                        break;
                    }
                    total += size;
                    count += 1;
                }
                (count > 0).then(|| {
                    (Self::Fill { memory: memory.clone(), offset: *offset, size: total, value: *value }, count)
                })
            }
            _ => None,
        }
    }

    /// What the GPU encoders have to visit, without allocating a second list.
    #[cfg(any(
        all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"),
        all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
        all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
    ))]
    pub(crate) fn encode(mut commands: &[Self], mut visit: impl FnMut(&Self) -> Result<()>) -> Result<()> {
        while let Some((first, rest)) = commands.split_first() {
            if matches!(first, Self::Copy { .. } | Self::Fill { .. })
                && let Some((merged, extra)) = first.merged(rest)
            {
                visit(&merged)?;
                commands = &rest[extra..];
            } else {
                visit(first)?;
                commands = rest;
            }
        }
        Ok(())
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

/// The free places of a table that kernels find textures in.
#[cfg(any(
    all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
    all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
))]
pub(crate) struct Slots {
    free: Vec<u32>,
    next: u32,
    limit: u32,
}

#[cfg(any(
    all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")),
    all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple"))))
))]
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

/// Which submissions of a queue failed, and why. They are never forgotten, as
/// somebody may still have the fence. Those that follow each other with the same
/// error, as after a device is lost, take the room of one.
#[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple", not(target_os = "watchos"))))]
#[derive(Default)]
pub(crate) struct Failures(Vec<(std::ops::RangeInclusive<u64>, Error)>);

#[cfg(any(feature = "cpu", all(feature = "metal", target_vendor = "apple", not(target_os = "watchos"))))]
impl Failures {
    /// Notes a failure, after those of earlier submissions.
    pub fn add(&mut self, submission: u64, error: Error) {
        match self.0.last_mut() {
            Some((range, known)) if range.end() + 1 == submission && *known == error => {
                *range = *range.start()..=submission;
            }
            _ => self.0.push((submission..=submission, error)),
        }
    }

    /// The error of a submission, if it failed.
    pub fn check(&self, submission: u64) -> Result<()> {
        let index = self.0.partition_point(|(range, _)| *range.end() < submission);
        match self.0.get(index) {
            Some((range, error)) if range.contains(&submission) => Err(error.clone()),
            _ => Ok(()),
        }
    }
}

/// A backend of this build.
struct Entry {
    kind: BackendKind,
    list: fn() -> Vec<DeviceInfo>,
    open: fn(usize, &DeviceOptions, bool) -> Result<Arc<dyn Backend>>,
}

/// The backends of this build.
pub struct Backends;

impl Backends {
    const ALL: &[Entry] = &[
        #[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
        Entry { kind: BackendKind::Metal, list: metal::MetalBackend::list, open: metal::MetalBackend::open },
        #[cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]
        Entry { kind: BackendKind::Vulkan, list: vulkan::VulkanBackend::list, open: vulkan::VulkanBackend::open },
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows), target_pointer_width = "64"))]
        Entry { kind: BackendKind::CUDA, list: cuda::CUDABackend::list, open: cuda::CUDABackend::open },
        #[cfg(all(feature = "hip", any(target_os = "linux", windows), target_pointer_width = "64"))]
        Entry { kind: BackendKind::HIP, list: hip::HIPBackend::list, open: hip::HIPBackend::open },
        #[cfg(feature = "cpu")]
        Entry { kind: BackendKind::CPU, list: cpu::CPUBackend::list, open: cpu::CPUBackend::open },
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

#[cfg(test)]
mod tests {
    use super::*;
    use host::HostAllocation;

    #[test]
    fn joining_transfers_preserves_order_and_extent() {
        let memory: Arc<dyn Allocation> = Arc::new(HostAllocation::new(128, MemoryLocation::HostWrite).unwrap());
        let copy = |a, b| Command::Copy { from: (memory.clone(), a), to: (memory.clone(), b), size: 4 };
        let fill = |offset, value| Command::Fill { memory: memory.clone(), offset, size: 4, value };
        let first = copy(0, 8);
        let joined = first.merged(&[copy(4, 12), copy(8, 16)]);
        assert!(matches!(joined, Some((Command::Copy { size: 8, .. }, 1))));
        assert!(first.merged(&[Command::Barrier, copy(4, 12)]).is_none());
        assert!(first.merged(&[copy(4, 16)]).is_none());
        assert!(first.merged(&[copy(16, 12)]).is_none());
        assert!(copy(8, 4).merged(&[copy(12, 8)]).is_none());
        let joined = fill(8, 1).merged(&[fill(12, 1), fill(16, 1), fill(20, 2)]);
        assert!(matches!(joined, Some((Command::Fill { offset: 8, size: 12, value: 1, .. }, 2))));
        assert!(fill(8, 1).merged(&[fill(16, 1)]).is_none());
    }
}
