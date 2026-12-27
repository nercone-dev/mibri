mod info;
mod known;
mod options;
mod pool;

pub use info::{BackendKind, DeviceInfo, DeviceKind, QueueKind};
pub use options::DeviceOptions;

use crate::backend::host::HostMemory;
use crate::backend::{Allocation, Backend, Backends, Program, QueueObject};
use crate::buffer::{Buffer, MemoryLocation};
use crate::commands::{Activity, Commands, Fence, Queue};
use crate::error::{Error, Result};
use crate::ir::{AtomicOp, Kernel, Op, Parameter, Scalar, Stage, Statement, TextureModel};
use crate::kernel::Element;
use crate::memory::MemoryStatus;
use crate::precompile::Profile;
use crate::program::{Invocation, ProgramKey};
use crate::render::PipelineState;
use crate::texture::{Sampler, SamplerDescriptor, Texture, TextureDescriptor};
use known::Known;
use pool::Pool;
use std::fmt;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

struct Inner {
    backend: Arc<dyn Backend>,
    activity: Arc<Activity>,
    queue: Arc<Queue>,
    programs: Known<ProgramKey, Compiled>,
    pairs: Known<PipelineKey, Pair>,
    /// Memory of the host that uploads go through.
    staging: Pool,
    /// Memory of the host that results go through.
    results: Pool,
    /// Memory of the device between the kernels of an algorithm or a draw.
    scratch: Pool,
    raster_memory: u64,
    last_upload: Mutex<Option<Fence>>,
}

type PipelineKey = (ProgramKey, ProgramKey, PipelineState);

/// A compiled kernel and what the dispatch has to know about it.
#[derive(Clone)]
pub(crate) struct Compiled {
    pub program: Arc<dyn Program>,
    /// Whether it only runs in whole workgroups.
    pub collective: bool,
    pub parameters: Arc<[Parameter]>,
}

/// A pair of shaders that suit each other.
#[derive(Clone)]
pub(crate) struct Pair {
    /// Compiled together, if the device has hardware that draws.
    pub pipeline: Option<Arc<dyn Program>>,
    /// How many numbers the vertex shader passes on.
    pub varyings: u32,
    vertex: Arc<[Parameter]>,
    fragment: Arc<[Parameter]>,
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

pub(crate) struct Lock;

impl Lock {
    /// The data of a mutex, also after a panic of another thread: everything
    /// Mibri locks is consistent between statements.
    pub fn get<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Device {
    /// Bytes of private arrays an invocation can have. Many run at a time, so
    /// that more would not fit on any device.
    const PRIVATE_MEMORY: u64 = 64 << 10;

    /// Every device of this machine, the best ones for general use first.
    ///
    /// This loads the drivers of all backends, which takes time and memory that stay
    /// with the program. [`list_of`](Self::list_of) and the functions that open a device
    /// only load those they need.
    pub fn list() -> Vec<DeviceInfo> {
        Self::ranked(&BackendKind::ALL).collect()
    }

    /// Every device of one backend, the best ones first.
    pub fn list_of(backend: BackendKind) -> Vec<DeviceInfo> {
        Self::ranked(&[backend]).collect()
    }

    /// The devices of these backends, the best ones first: graphics cards in the order of
    /// the backends, then the processor, then drivers that draw on the processor. A backend is
    /// only asked when all better devices were taken.
    fn ranked(backends: &[BackendKind]) -> impl Iterator<Item = DeviceInfo> {
        let mut software = Vec::new();
        let mut backends = backends.iter();
        let mut known = Vec::new().into_iter();
        std::iter::from_fn(move || {
            loop {
                if let Some(info) = known.next() {
                    return Some(info);
                }
                let Some(backend) = backends.next() else {
                    known = std::mem::take(&mut software).into_iter();
                    return known.next();
                };
                let (slow, mut fast): (Vec<_>, Vec<_>) =
                    Backends::list(*backend).into_iter().partition(|info| info.kind == DeviceKind::Software);
                fast.sort_by_key(|info| (info.kind, info.index));
                software.extend(slow);
                known = fast.into_iter();
            }
        })
    }

    /// Opens the best device, or the best one of the backend named by the
    /// environment variable `MIBRI_BACKEND`, if that is not empty. One that does not open
    /// is passed over: [`info`](Self::info) tells which one it became.
    pub fn new() -> Result<Self> {
        Self::with_options(DeviceOptions::default())
    }

    /// The same with options. GPUs that could run no kernel with these
    /// [`engines`](DeviceOptions::engines) are passed over, too. If no device opens, the
    /// error is that of the best one.
    pub fn with_options(options: DeviceOptions) -> Result<Self> {
        let Some(name) = std::env::var_os("MIBRI_BACKEND").filter(|name| !name.is_empty()) else {
            let missing = Error::Unavailable("no device was found".to_owned());
            return Self::open_best(&BackendKind::ALL, &options, missing);
        };
        let backend = name.to_str().and_then(BackendKind::from_name);
        let backend = backend.ok_or_else(|| Error::Invalid(format!("MIBRI_BACKEND names no backend: {name:?}")))?;
        let missing = Error::Unavailable(format!("no {backend} device was found, which MIBRI_BACKEND asks for"));
        Self::open_best(&[backend], &options, missing)
    }

    /// Opens the first device of a backend.
    pub fn with_backend(backend: BackendKind) -> Result<Self> {
        let info = Self::ranked(&[backend]).next();
        let info = info.ok_or_else(|| Error::Unavailable(format!("no {backend} device was found")))?;
        Self::open(&info, DeviceOptions::default())
    }

    /// Opens the best device of these backends that can be opened. `missing` is the error
    /// if there is none at all.
    fn open_best(backends: &[BackendKind], options: &DeviceOptions, missing: Error) -> Result<Self> {
        // (Of processors, their backend knows more: it opens where it can run something.)
        let runs_something = |info: &DeviceInfo| info.backend == BackendKind::CPU || options.gives_code();
        let (mut refused, mut is_idle) = (None, false);
        for info in Self::ranked(backends) {
            if !runs_something(&info) {
                is_idle = true;
                continue;
            }
            match Self::open(&info, options.clone()) {
                Ok(device) => return Ok(device),
                Err(error) => _ = refused.get_or_insert(error),
            }
        }
        let engines = options.engines;
        Err(refused.unwrap_or_else(|| {
            if is_idle {
                Error::Unavailable(format!("no device that was found runs kernels with these engines: {engines}"))
            } else {
                missing
            }
        }))
    }

    /// Opens one of the devices [`Device::list`] gave.
    pub fn open(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        // SAFETY: Mibri's own backends do what they should.
        unsafe { Self::from_backend(Backends::open(info, &options, true)?, &options) }
    }

    /// Opens a device whose kernels do not check that indices are inside of
    /// buffers and arrays, which costs a comparison per access.
    ///
    /// # Safety
    ///
    /// Every kernel and shader run on the device must stay inside of the buffers and
    /// arrays it is given.
    pub unsafe fn open_unchecked(info: &DeviceInfo, options: DeviceOptions) -> Result<Self> {
        // SAFETY: Mibri's own backends do what they should.
        unsafe { Self::from_backend(Backends::open(info, &options, false)?, &options) }
    }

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
            programs: Known::new(options.kept_programs),
            pairs: Known::new(options.kept_programs),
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
    /// The memory must stay valid until the buffer and its clones are gone and the work
    /// using them was waited for ([`Fence::wait`], [`wait`](Self::wait)). The host must not touch what the device
    /// writes, or write what it reads, while such work runs. A kernel must not
    /// write to memory that is read-only for the host. Memory that is imported
    /// twice is two buffers to Mibri: work on one does not wait for work on the
    /// other.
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
        self.compiled(invocation).map(|_| ())
    }

    pub(crate) fn compiled(&self, invocation: &Invocation) -> Result<Compiled> {
        invocation.check(self, Stage::Compute)?;
        let compiled = self.0.programs.get_or_make(&invocation.key, || {
            self.check_workgroup(invocation.name(), invocation.key.workgroup)?;
            let kernel = invocation.build(self.0.backend.target())?;
            self.check_kernel(&kernel)?;
            Ok(Compiled {
                program: self.with_room(|| self.0.backend.compile(&kernel))?,
                collective: kernel.collective,
                parameters: kernel.parameters.into(),
            })
        })?;
        invocation.check_parameters(&compiled.parameters)?;
        Ok(compiled)
    }

    /// Kernels are built for sizes that make sense only.
    fn check_workgroup(&self, name: &str, size: [u32; 3]) -> Result<()> {
        let (info, most) = (self.info(), self.info().max_workgroup_invocations);
        let invocations = size.iter().fold(1u64, |product, n| product.saturating_mul(*n as u64));
        if invocations > most as u64 {
            return Err(Error::Kernel(format!("{name}: a workgroup of {size:?}; {} allows {most} in all", info.name)));
        }
        Ok(())
    }

    fn check_kernel(&self, kernel: &Kernel) -> Result<()> {
        let info = self.info();
        let fail = |message: String| Err(Error::Kernel(format!("{}: {message}", kernel.name)));
        let words = self.0.backend.target().shared_words;
        let size = kernel.shared_size_with(&|scalar| if words.contains(&scalar) { 4 } else { scalar.size() });
        if size > info.max_shared_memory as u64 {
            let most = info.max_shared_memory;
            return fail(format!("{size} bytes of shared memory; {} allows {most}", info.name));
        }
        if !kernel.tiles.is_empty() && !kernel.workgroup[0].is_multiple_of(info.subgroup_size) {
            let lanes = info.subgroup_size;
            return fail(format!("with tiles a workgroup's first axis must be a multiple of {lanes}"));
        }
        if kernel.private_size() > Self::PRIVATE_MEMORY {
            let (size, most) = (kernel.private_size(), Self::PRIVATE_MEMORY);
            return fail(format!("{size} bytes of private arrays; an invocation has {most}"));
        }
        if !info.float64 && kernel.values.contains(&Scalar::F64) {
            return fail(format!("{} has no f64", info.name));
        }
        if !info.atomic64
            && kernel.contains(&|s| match s {
                Statement::Let(id, Op::Atomic { .. } | Op::CompareExchange { .. }) => kernel.scalar(*id).size() == 8,
                _ => false,
            })
        {
            return fail(format!("{} has no 64-bit atomic operations", info.name));
        }
        let adds_floats = |statement: &Statement| match statement {
            Statement::Let(id, Op::Atomic { op: AtomicOp::Add, .. }) => kernel.scalar(*id).is_float(),
            _ => false,
        };
        if !self.0.backend.target().float_atomics && kernel.contains(&adds_floats) {
            return fail(format!("{} has no atomic sums of floats", info.name));
        }
        Ok(())
    }

    /// Builds and checks two shaders, then compiles them, unless that is done
    /// already.
    pub(crate) fn pair(&self, vertex: &Invocation, fragment: &Invocation, state: &PipelineState) -> Result<Pair> {
        let key = (vertex.key.clone(), fragment.key.clone(), state.clone());
        let pair = self.0.pairs.get_or_make(&key, || {
            let target = self.0.backend.target();
            let (vertex, fragment) = (vertex.build(target)?, fragment.build(target)?);
            self.check_kernel(&vertex)?;
            self.check_kernel(&fragment)?;
            state.check(&vertex, &fragment)?;
            // (Without such hardware, `Rasterizer` makes the shaders a part of its kernels.)
            let pipeline = (target.textures == TextureModel::Hardware)
                .then(|| self.with_room(|| self.0.backend.pipeline(&vertex, &fragment, state)))
                .transpose()?;
            Ok(Pair {
                pipeline,
                varyings: vertex.interface.varyings.len() as u32,
                vertex: vertex.parameters.into(),
                fragment: fragment.parameters.into(),
            })
        })?;
        vertex.check_parameters(&pair.vertex)?;
        fragment.check_parameters(&pair.fragment)?;
        Ok(pair)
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
                self.0.backend.settle();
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

/// A queue beside the device's own.
#[derive(Clone)]
pub struct DeviceQueue {
    device: Device,
    queue: Arc<Queue>,
}

impl std::fmt::Debug for DeviceQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceQueue").field("device", &self.device).field("kind", &self.queue.kind).finish()
    }
}

impl DeviceQueue {
    /// Starts a list of commands for this queue.
    pub fn commands(&self) -> Commands {
        Commands::new(&self.device, self.queue.clone())
    }

    /// Waits for everything submitted to this queue, and reports its failures as
    /// [`Device::wait`] does those of the device's own queue.
    pub fn wait(&self) -> Result<()> {
        let result = self.queue.wait_all();
        self.device.0.backend.settle();
        result
    }

    /// The queue of the backend.
    pub fn object(&self) -> &Arc<dyn QueueObject> {
        self.queue.object()
    }
}
