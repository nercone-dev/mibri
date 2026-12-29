//! Devices, and what they give.

mod cache;
mod engine;
mod file_cache;
mod info;
mod open;
mod options;
mod pool;
mod programs;
mod queue;

pub use engine::{Engine, Engines};
pub use file_cache::FileCache;
pub use info::{BackendKind, DeviceInfo, DeviceKind, QueueKind};
pub use options::DeviceOptions;
pub(crate) use programs::Compiled;
pub use queue::DeviceQueue;

use crate::backend::{Allocation, Backend};
use crate::buffer::{Buffer, MemoryLocation};
use crate::commands::{Activity, Commands, Fence, Queue};
use crate::error::{Error, Result};
use crate::invocation::Invocation;
use crate::kernel::Element;
use crate::precompile::Profile;
use crate::system::{HostMemory, MemoryStatus};
use crate::texture::{Sampler, SamplerDescriptor, Texture, TextureDescriptor};
use pool::Pool;
use programs::Programs;
use std::fmt;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, Weak};

struct Inner {
    backend: Arc<dyn Backend>,
    activity: Arc<Activity>,
    queue: Arc<Queue>,
    programs: Programs,
    /// Memory of the host that uploads go through.
    staging: Pool,
    /// Memory of the host that results go through.
    results: Pool,
    /// Memory of the device between the kernels of an algorithm or a draw.
    scratch: Pool,
    raster_memory: u64,
    last_upload: Mutex<Option<Fence>>,
}

/// A processor or GPU that runs kernels. Clones are the same device; it can be
/// used from any thread.
#[derive(Clone)]
pub struct Device(Arc<Inner>);

/// A device without the hold on it.
#[derive(Clone)]
pub(crate) struct WeakDevice(Weak<Inner>);

impl WeakDevice {
    pub fn is(&self, device: &Device) -> bool {
        std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(&device.0))
    }

    pub fn is_same(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Device").field(self.info()).finish()
    }
}

impl Device {
    /// Makes a device of a backend, which can be one of your own.
    ///
    /// # Safety
    ///
    /// The backend must do what its traits say. Among others, allocations have
    /// the size and addresses they tell, and work that is done no longer
    /// touches its resources.
    pub unsafe fn from_backend(backend: Arc<dyn Backend>, options: &DeviceOptions) -> Result<Self> {
        let activity = Arc::new(Activity::default());
        let queue = Queue::new(backend.queue(QueueKind::General)?, QueueKind::General, &activity);
        Ok(Self(Arc::new(Inner {
            backend,
            activity,
            queue,
            programs: Programs::new(options.kept_programs),
            staging: Pool::new(MemoryLocation::DeviceWrite, 1 << 14, Buffer::<u8>::PIECE * 4),
            results: Pool::new(MemoryLocation::HostRead, 1 << 16, Buffer::<u8>::PIECE * 2),
            scratch: Pool::new(MemoryLocation::Device, 1 << 12, options.kept_memory),
            raster_memory: options.raster_memory,
            last_upload: Mutex::default(),
        })))
    }

    /// What the device is and can do.
    pub fn info(&self) -> &DeviceInfo {
        self.0.backend.info()
    }

    /// The memory of the device, and how much of it is left now, also by other
    /// programs. Memory that dropped buffers held is back once the work that
    /// used them was waited for. (See [`DeviceOptions::memory_block`] about small
    /// buffers with Vulkan.)
    ///
    /// Many drivers do not refuse to allocate more than there is, but move some
    /// of it to the host, where the device reads it many times slower.
    pub fn memory(&self) -> Result<MemoryStatus> {
        self.0.backend.memory()
    }

    /// What kernels have to be built for to be compiled ahead for this device
    /// ([`Precompiler::record`](crate::Precompiler::record)). `None` for a backend
    /// that knows no such thing.
    pub fn profile(&self) -> Option<Profile> {
        self.0.backend.profile()
    }

    /// What runs the device below everything that backends share.
    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.0.backend
    }

    pub(crate) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn downgrade(&self) -> WeakDevice {
        WeakDevice(Arc::downgrade(&self.0))
    }

    /// Memory for `length` elements, with undefined contents.
    pub fn buffer<T: Element>(&self, length: usize) -> Result<Buffer<T>> {
        Buffer::new(self, length, MemoryLocation::Device)
    }

    /// The same in a chosen place.
    pub fn buffer_in<T: Element>(&self, length: usize, location: MemoryLocation) -> Result<Buffer<T>> {
        Buffer::new(self, length, location)
    }

    /// Memory holding a copy of `data`.
    pub fn buffer_from<T: Element>(&self, data: &[T]) -> Result<Buffer<T>> {
        let buffer: Buffer<T> = self.buffer(data.len())?;
        match buffer.mapped() {
            // SAFETY: the memory is new, so nothing else uses it, and it has
            // room for all of `data`.
            Some(mapped) => unsafe {
                HostMemory::copy(data.as_ptr().cast(), mapped.as_ptr().cast(), size_of_val(data));
            },
            None => buffer.write(data)?,
        }
        Ok(buffer)
    }

    /// Lets the device read and write memory of the host in place, such as a
    /// mapped file. The start and size must be multiples of the page size.
    ///
    /// # Safety
    ///
    /// The memory must stay valid until all buffers, invocations, recorded commands
    /// and [`plans`](crate::Plan) that refer to it are gone and all submitted work
    /// using it was waited for ([`Fence::wait`], [`wait`](Self::wait)). The host must not touch what the device
    /// writes, or write what it reads, while such work runs. A kernel must not
    /// write to memory that is read-only for the host. Memory that is imported
    /// twice is two buffers to Mibri: work on one does not wait for work on the
    /// other. (With CUDA and HIP that is an error, as their drivers take the same
    /// memory only once at a time.)
    pub unsafe fn import<T: Element>(&self, data: NonNull<[T]>) -> Result<Buffer<T>> {
        let bytes = (data.len() * size_of::<T>()) as u64;
        if bytes == 0 {
            return Err(Error::Invalid("a buffer has at least one element, which takes memory".to_owned()));
        }
        // SAFETY: passed on to the caller.
        let memory = unsafe { self.0.backend.import(data.cast(), bytes) }?;
        Ok(Buffer::from_memory(self, memory, data.len()))
    }

    /// A new texture, whose texels are zero.
    pub fn texture(&self, descriptor: TextureDescriptor) -> Result<Texture> {
        Texture::new(self, descriptor)
    }

    /// A new sampler, which says how textures are filtered.
    pub fn sampler(&self, descriptor: SamplerDescriptor) -> Result<Sampler> {
        Sampler::new(self, descriptor)
    }

    /// The device's own queue, which everything uses that names no other.
    pub(crate) fn own_queue(&self) -> &Arc<Queue> {
        &self.0.queue
    }

    pub(crate) fn activity(&self) -> &Activity {
        &self.0.activity
    }

    /// The last write by the host that went through the device's own queue.
    pub(crate) fn last_upload(&self) -> &Mutex<Option<Fence>> {
        &self.0.last_upload
    }

    /// Opens another queue. Work on different queues runs in any order unless
    /// one waits for a fence of the other.
    pub fn queue(&self, kind: QueueKind) -> Result<DeviceQueue> {
        Ok(DeviceQueue {
            device: self.clone(),
            queue: Queue::new(self.with_room(|| self.0.backend.queue(kind))?, kind, &self.0.activity),
        })
    }

    /// Starts a list of commands for the device's own queue.
    pub fn commands(&self) -> Commands {
        Commands::new(self, self.0.queue.clone())
    }

    /// Runs a kernel once: [`Commands::dispatch`] and
    /// [`Commands::submit`] in one. Work given together in one list of
    /// commands starts faster.
    pub fn run(&self, invocation: Invocation, size: impl Into<crate::Dispatch>) -> Result<Fence> {
        let mut commands = self.commands();
        commands.dispatch(invocation, size)?;
        commands.submit()
    }

    /// Waits for everything submitted to the device's own queue.
    ///
    /// Gives the first failure of such work since the last call, also if a fence or a
    /// buffer has told it before.
    pub fn wait(&self) -> Result<()> {
        let result = self.0.queue.wait_all();
        self.0.backend.settle();
        result
    }

    /// Compiles the kernel of an invocation now instead of at its first use.
    pub fn prepare(&self, invocation: &Invocation) -> Result<()> {
        // It may be started in both ways later.
        if self.compiled(invocation, true)?.is_gathered {
            self.compiled(invocation, false)?;
        }
        Ok(())
    }

    pub(crate) fn raster_memory(&self) -> u64 {
        self.0.raster_memory
    }

    /// Memory of the backend, see [`with_room`](Self::with_room).
    pub(crate) fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        self.with_room(|| self.0.backend.allocate(size, location))
    }

    /// Makes something that takes memory. If there is no room, what finished
    /// work and the pools still hold is given back, and `make` tries again.
    pub(crate) fn with_room<T>(&self, make: impl Fn() -> Result<T>) -> Result<T> {
        match make() {
            Err(Error::OutOfMemory { .. }) => {
                self.0.activity.release_finished();
                self.0.staging.clear();
                self.0.results.clear();
                self.0.scratch.clear();
                self.0.backend.make_room();
                make()
            }
            result => result,
        }
    }

    /// Device memory of at least `size` bytes that no submitted work uses.
    pub(crate) fn scratch(&self, size: u64) -> Result<Arc<dyn Allocation>> {
        self.0.scratch.take(self, size)
    }

    /// Host memory of at least `size` bytes that no submitted work uses.
    pub(crate) fn staging(&self, size: u64) -> Result<Arc<dyn Allocation>> {
        self.0.staging.take(self, size)
    }

    /// The same, but fast for the host to read.
    pub(crate) fn results(&self, size: u64) -> Result<Arc<dyn Allocation>> {
        self.0.results.take(self, size)
    }
}
