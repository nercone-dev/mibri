use crate::backend::{Allocation, Backend, Backends, Program, QueueObject};
use crate::buffer::{Buffer, MemoryLocation};
use crate::cache::FileCache;
use crate::commands::{Activity, Commands, Fence, Queue};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Parameter, Stage};
use crate::kernel::Element;
use crate::memory::MemoryStatus;
use crate::precompile::{Precompiled, Profile};
use crate::program::{Invocation, ProgramKey};
use crate::render::PipelineState;
use crate::texture::{Sampler, SamplerDescriptor, Texture, TextureDescriptor};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::ptr::NonNull;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

/// What runs the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// The processor, through code generated for it.
    CPU,
    Vulkan,
    CUDA,
    HIP,
    Metal,
}

impl BackendKind {
    pub const ALL: [Self; 5] = [Self::Metal, Self::Vulkan, Self::CUDA, Self::HIP, Self::CPU];

    /// The backend with this name, in any case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.to_string().eq_ignore_ascii_case(name))
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CPU => "CPU",
            Self::Vulkan => "Vulkan",
            Self::CUDA => "CUDA",
            Self::HIP => "HIP",
            Self::Metal => "Metal",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DeviceKind {
    /// A graphics card with its own memory.
    Discrete,
    /// A GPU that shares the memory of the processor.
    Integrated,
    /// The processor itself.
    CPU,
    /// A graphics driver that runs on the processor.
    Software,
}

/// What a device is and can do.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    pub backend: BackendKind,
    /// The position among the devices of the backend.
    pub index: usize,
    pub name: String,
    pub kind: DeviceKind,
    /// Bytes of memory the device has.
    pub memory: u64,
    /// Whether the host and the device use the same memory, so that
    /// [`Buffer::mapped`] works everywhere and copies gain nothing.
    pub unified_memory: bool,
    /// Lanes of a subgroup. On the CPU backend [`DeviceOptions`] decide:
    /// [`Device::info`] says how many there are, and [`Device::list`] how many
    /// there would be without compiled kernels.
    pub subgroup_size: u32,
    /// Most invocations in a workgroup.
    pub max_workgroup_invocations: u32,
    /// Bytes a workgroup can share.
    pub max_shared_memory: u32,
    /// Largest allocation in bytes.
    pub max_allocation: u64,
    /// Whether kernels can compute with `f64`.
    pub float64: bool,
    /// Whether kernels can compute with `f16`. Every device can read and write
    /// it.
    pub float16: bool,
    /// Whether 64-bit atomic operations exist.
    pub atomic64: bool,
    /// Whether textures of 32-bit floats can be sampled with [`Filter::Linear`]
    /// and resolved. Where they cannot, such samples are undefined.
    ///
    /// [`Filter::Linear`]: crate::Filter::Linear
    pub float32_filter: bool,
    /// Whether a buffer can say what is drawn ([`Pass::draw_indirect`]), which
    /// takes rendering hardware.
    ///
    /// [`Pass::draw_indirect`]: crate::render::Pass::draw_indirect
    pub indirect_draws: bool,
}

/// How a device is opened.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceOptions {
    /// Threads the CPU backend uses; [`DeviceOptions::usual_threads`] if `None`.
    pub threads: Option<usize>,
    /// Lanes in a subgroup on the CPU backend, a power of two from 4 to 32. If
    /// `None`, as many as are fastest: 8 if kernels were compiled with the
    /// program, 32 if not.
    pub cpu_subgroup_size: Option<u32>,
    /// Kernels that were compiled with the program ([`precompiled!`]). The device
    /// uses those it finds here. On the CPU backend all others are interpreted
    /// step by step, which takes many times as long, and the drivers of GPUs
    /// compile them when they are first used.
    ///
    /// [`precompiled!`]: crate::precompiled
    pub precompiled: Vec<&'static Precompiled>,
    /// Refuses kernels that are not among [`precompiled`](Self::precompiled), to
    /// find out about those that the build script does not know.
    pub require_precompiled: bool,
    /// Turns on the validation layer of Vulkan, where it is installed; other
    /// backends have none. Slow; for finding mistakes in Mibri itself.
    pub validation: bool,
    /// Bytes of memory for the triangles of a draw on devices without
    /// rendering hardware. A draw with more of them takes several steps.
    pub raster_memory: u64,
    /// Bytes of device memory that algorithms and draws without rendering
    /// hardware leave for the next ones, at most. What one needs beyond that is
    /// allocated each time.
    pub kept_memory: u64,
    /// Compiled kernels, and pairs of shaders, that are kept, at most. Beyond
    /// that the one that was not used the longest is let go, and compiled again
    /// when it is needed: so a program that makes ever new ones, as with a
    /// `#[constant]` of many values, does not take ever more memory.
    pub kept_programs: usize,
    /// Bytes that are taken from the driver at once, at most, where Mibri
    /// divides memory itself: with Vulkan, whose drivers allow only some
    /// thousands of allocations. The first blocks are smaller, so that little
    /// use takes little memory. Buffers larger than the next block, or than
    /// half of this size, get memory of their own.
    ///
    /// A block goes back to the driver when nothing in it is used any more,
    /// except for the last one of each kind of memory, which is kept for what
    /// comes. Small blocks go back sooner, large ones cost fewer allocations.
    /// The size is held to 4 to 256 MiB.
    pub memory_block: u64,
    /// Where compiled kernels are kept, so that they need not be compiled
    /// again when the program runs the next time. `None` writes nothing.
    ///
    /// Only HIP makes use of it: the drivers of the other backends compile
    /// fast, or keep what they compile by themselves. The device runs what is
    /// in the directory, so only people you trust should be able to write to
    /// it.
    pub program_cache: Option<FileCache>,
}

impl DeviceOptions {
    /// The threads that the CPU backend uses if nobody says: one for each core,
    /// or, where Mibri cannot tell what a core is (Windows, FreeBSD), as many as
    /// the machine runs at once. The two threads of a core share its vector units,
    /// so that a second one mostly takes from the first.
    pub fn usual_threads() -> usize {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        threads.min(Self::cores().unwrap_or(usize::MAX)).max(1)
    }

    /// The cores that the program may run on.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn cores() -> Option<usize> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let allowed = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
        let mut cores = std::collections::HashSet::new();
        for range in allowed.trim().split(',') {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            for cpu in first.parse::<u32>().ok()?..=last.parse::<u32>().ok()? {
                // (Those that are not in use have no such file.)
                let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
                cores.extend(std::fs::read_to_string(path));
            }
        }
        (!cores.is_empty()).then_some(cores.len())
    }

    #[cfg(target_vendor = "apple")]
    fn cores() -> Option<usize> {
        crate::memory::System::number(c"hw.physicalcpu").map(|cores| cores as usize)
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    fn cores() -> Option<usize> {
        None
    }
}

impl Default for DeviceOptions {
    fn default() -> Self {
        Self {
            threads: None,
            cpu_subgroup_size: None,
            precompiled: Vec::new(),
            require_precompiled: false,
            validation: false,
            raster_memory: 32 << 20,
            kept_memory: 64 << 20,
            kept_programs: 4096,
            memory_block: 256 << 20,
            program_cache: None,
        }
    }
}

/// A line of work of a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueKind {
    /// Everything: compute, rendering and copies.
    General,
    /// Compute and copies, beside the general queue where the hardware can.
    Compute,
    /// Copies, beside the others where the hardware can.
    Copy,
}

/// Hashes the keys of programs, which every dispatch and draw looks up. They
/// come from the program itself, so nobody makes them collide on purpose.
#[derive(Default)]
struct KeyHasher(u64);

impl KeyHasher {
    fn add(&mut self, word: u64) {
        // An odd number whose bits have no pattern: the golden ratio.
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u32(&mut self, number: u32) {
        self.add(number as u64);
    }

    fn write_u64(&mut self, number: u64) {
        self.add(number);
    }

    fn write_usize(&mut self, number: usize) {
        self.add(number as u64);
    }

    fn finish(&self) -> u64 {
        // The table looks at the highest and at the lowest bits.
        self.0 ^ (self.0 >> 32)
    }
}

/// Values that are made once for each key and kept, up to a number of them.
struct Known<K, V> {
    /// With the time each was last asked for.
    values: Mutex<(u64, HashMap<K, (u64, V), BuildHasherDefault<KeyHasher>>)>,
    most: usize,
}

impl<K: Clone + Eq + Hash, V: Clone> Known<K, V> {
    fn new(most: usize) -> Self {
        Self { values: Mutex::new((0, HashMap::default())), most: most.max(1) }
    }

    fn find(&self, key: &K) -> Option<V> {
        let (now, values) = &mut *Lock::get(&self.values);
        *now += 1;
        let (used, value) = values.get_mut(key)?;
        *used = *now;
        Some(value.clone())
    }

    /// Keeps a value, in place of the one that nobody asked for the longest if
    /// there are too many. Work that uses that one still has it.
    fn keep(&self, key: K, value: V) {
        let mut values = Lock::get(&self.values);
        let (now, known) = &mut *values;
        let oldest = || known.iter().min_by_key(|(_, (used, _))| *used).map(|(key, _)| key.clone());
        let gone = if known.len() >= self.most && !known.contains_key(&key) { oldest() } else { None };
        let gone = gone.and_then(|key| known.remove(&key));
        known.insert(key, (*now, value));
        drop(values);
        // Drivers may take a while to free it.
        drop(gone);
    }

    /// Made without the lock: two threads may do the same work once, but none
    /// waits for the work of another key.
    fn get_or_make(&self, key: &K, make: impl FnOnce() -> Result<V>) -> Result<V> {
        if let Some(value) = self.find(key) {
            return Ok(value);
        }
        let value = make()?;
        self.keep(key.clone(), value.clone());
        Ok(value)
    }
}

/// Memory that is used again once no work uses it any more.
struct Pool {
    location: MemoryLocation,
    /// The smallest size, a power of two.
    least: u64,
    /// Bytes that are kept in all. Larger memory is made for one use.
    most: u64,
    memory: Mutex<VecDeque<Arc<dyn Allocation>>>,
}

impl Pool {
    /// Most allocations that are kept.
    const COUNT: usize = 64;
    /// How many times as large as asked for free memory may be. Something small
    /// must not take what something large will need.
    const WASTE: u64 = 4;

    fn new(location: MemoryLocation, least: u64, most: u64) -> Self {
        Self { location, least, most, memory: Mutex::default() }
    }

    /// The next larger of a few sizes, so that memory fits more than one use:
    /// eight between a power of two and the next, which wastes a ninth at most.
    fn rounded(&self, size: u64) -> u64 {
        let size = size.max(self.least);
        size.next_multiple_of(((1 << size.ilog2()) / 8).max(1))
    }

    /// Whether only the pool has it. (Not `Arc::get_mut`: that a failure is
    /// remembered with it, by a `Weak` that nobody upgrades, is no use.)
    fn is_free(memory: &Arc<dyn Allocation>) -> bool {
        let is_free = Arc::strong_count(memory) == 1;
        // Together with the last user's letting go, so that what it did is seen.
        fence(Ordering::Acquire);
        is_free
    }

    /// The smallest free memory that is large enough.
    fn find(&self, size: u64) -> Option<Arc<dyn Allocation>> {
        let most = size.saturating_mul(Self::WASTE);
        let pool = Lock::get(&self.memory);
        let free = pool.iter().filter(|m| (size..=most).contains(&m.size()) && Self::is_free(m));
        free.min_by_key(|memory| memory.size()).cloned()
    }

    /// Keeps memory for later, in place of the oldest if there is too much.
    fn keep(&self, memory: Arc<dyn Allocation>) {
        let mut pool = Lock::get(&self.memory);
        pool.push_back(memory);
        while pool.len() > Self::COUNT || pool.iter().map(|m| m.size()).sum::<u64>() > self.most {
            pool.pop_front();
        }
    }

    fn take(&self, device: &Device, size: u64) -> Result<Arc<dyn Allocation>> {
        let rounded = self.rounded(size);
        if rounded > self.most {
            return device.allocate(size, self.location);
        }
        if let Some(memory) = self.find(rounded) {
            return Ok(memory);
        }
        match device.allocate(rounded, self.location) {
            Ok(memory) => {
                self.keep(memory.clone());
                Ok(memory)
            }
            // There may still be room for what is needed.
            Err(Error::OutOfMemory { .. }) if size < rounded => device.allocate(size, self.location),
            Err(error) => Err(error),
        }
    }

    fn clear(&self) {
        Lock::get(&self.memory).clear();
    }
}

struct Inner {
    backend: Arc<dyn Backend>,
    activity: Arc<Activity>,
    queue: Arc<Queue>,
    programs: Known<ProgramKey, Compiled>,
    pipelines: Known<PipelineKey, Pair<Arc<dyn Program>>>,
    /// Memory of the host that uploads go through.
    staging: Pool,
    /// Memory of the host that results go through.
    results: Pool,
    /// Memory of the device between the kernels of an algorithm or a draw.
    scratch: Pool,
    /// How many numbers the vertex shader of a pair passes on; only for
    /// devices without rendering hardware.
    varyings: Known<PipelineKey, Pair<u32>>,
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

/// A compiled pair of shaders.
#[derive(Clone)]
struct Pair<T> {
    compiled: T,
    vertex: Arc<[Parameter]>,
    fragment: Arc<[Parameter]>,
}

impl<T> Pair<T> {
    fn check(&self, vertex: &Invocation, fragment: &Invocation) -> Result<()> {
        vertex.check_parameters(&self.vertex)?;
        fragment.check_parameters(&self.fragment)
    }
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
    pub fn list() -> Vec<DeviceInfo> {
        let mut devices = Backends::list();
        let rank = |info: &DeviceInfo| {
            let backend = BackendKind::ALL.iter().position(|b| *b == info.backend);
            (info.kind == DeviceKind::Software, info.kind == DeviceKind::CPU, backend, info.kind, info.index)
        };
        devices.sort_by_key(rank);
        devices
    }

    /// Opens the best device, or the best one of the backend named by the
    /// environment variable `MIBRI_BACKEND`.
    pub fn new() -> Result<Self> {
        Self::with_options(DeviceOptions::default())
    }

    /// The same with options.
    pub fn with_options(options: DeviceOptions) -> Result<Self> {
        let mut devices = Self::list();
        if let Ok(name) = std::env::var("MIBRI_BACKEND") {
            let backend = BackendKind::from_name(&name)
                .ok_or_else(|| Error::Invalid(format!("MIBRI_BACKEND names no backend: {name}")))?;
            devices.retain(|info| info.backend == backend);
        }
        let mut result = Err(Error::Unavailable("no device was found".to_owned()));
        for info in devices {
            result = Self::open(&info, options.clone());
            if result.is_ok() {
                break;
            }
        }
        result
    }

    /// Opens the first device of a backend.
    pub fn with_backend(backend: BackendKind) -> Result<Self> {
        let info = Self::list().into_iter().find(|info| info.backend == backend);
        let info = info.ok_or_else(|| Error::Unavailable(format!("no {backend} device was found")))?;
        Self::open(&info, DeviceOptions::default())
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
    /// Every kernel run on the device must stay inside of the buffers and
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
            pipelines: Known::new(options.kept_programs),
            staging: Pool::new(MemoryLocation::DeviceWrite, 1 << 14, Buffer::<u8>::PIECE * 4),
            results: Pool::new(MemoryLocation::HostRead, 1 << 16, Buffer::<u8>::PIECE * 2),
            scratch: Pool::new(MemoryLocation::Device, 1 << 12, options.kept_memory),
            varyings: Known::new(options.kept_programs),
            raster_memory: options.raster_memory,
            last_upload: Mutex::default(),
        })))
    }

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

    pub fn buffer_in<T: Element>(&self, length: usize, location: MemoryLocation) -> Result<Buffer<T>> {
        Buffer::new(self, length, location)
    }

    /// Memory holding a copy of `data`.
    pub fn buffer_from<T: Element>(&self, data: &[T]) -> Result<Buffer<T>> {
        let buffer = self.buffer(data.len())?;
        match buffer.mapped() {
            // SAFETY: the memory is new, so nothing else uses it, and it has
            // room for all of `data`.
            Some(mapped) => unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.as_ptr(), data.len());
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
    /// The memory must stay valid until the buffer, its clones and the work
    /// using them are gone, and the host must not touch what the device
    /// writes, or write what it reads, while such work runs. A kernel must not
    /// write to memory that is read-only for the host.
    pub unsafe fn import<T: Element>(&self, data: NonNull<[T]>) -> Result<Buffer<T>> {
        let bytes = (data.len() * size_of::<T>()) as u64;
        if bytes == 0 {
            return Err(Error::Invalid("a buffer has at least one element, which takes memory".to_owned()));
        }
        // SAFETY: passed on to the caller.
        let memory = unsafe { self.0.backend.import(data.cast(), bytes) }?;
        Ok(Buffer::from_memory(self, memory, data.len()))
    }

    pub fn texture(&self, descriptor: TextureDescriptor) -> Result<Texture> {
        Texture::new(self, descriptor)
    }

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
        if kernel.shared_size() > info.max_shared_memory as u64 {
            let (size, most) = (kernel.shared_size(), info.max_shared_memory);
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
        if !info.float64 && kernel.values.contains(&crate::ir::Scalar::F64) {
            return fail(format!("{} has no f64", info.name));
        }
        if !info.atomic64
            && kernel.contains(&|s| match s {
                crate::ir::Statement::Let(id, crate::ir::Op::Atomic { .. } | crate::ir::Op::CompareExchange { .. }) => {
                    kernel.scalar(*id).size() == 8
                }
                _ => false,
            })
        {
            return fail(format!("{} has no 64-bit atomic operations", info.name));
        }
        Ok(())
    }

    pub(crate) fn pipeline(
        &self,
        vertex: &Invocation,
        fragment: &Invocation,
        state: &PipelineState,
    ) -> Result<Arc<dyn Program>> {
        self.pair(&self.0.pipelines, vertex, fragment, state, |vertex, fragment| {
            self.with_room(|| self.0.backend.pipeline(vertex, fragment, state))
        })
    }

    /// Builds and checks two shaders, then compiles them, unless that is done
    /// already.
    fn pair<T: Clone>(
        &self,
        known: &Known<PipelineKey, Pair<T>>,
        vertex: &Invocation,
        fragment: &Invocation,
        state: &PipelineState,
        compile: impl FnOnce(&Kernel, &Kernel) -> Result<T>,
    ) -> Result<T> {
        let key = (vertex.key.clone(), fragment.key.clone(), state.clone());
        let pair = known.get_or_make(&key, || {
            let target = self.0.backend.target();
            let (vertex, fragment) = (vertex.build(target)?, fragment.build(target)?);
            self.check_kernel(&vertex)?;
            self.check_kernel(&fragment)?;
            state.check(&vertex, &fragment)?;
            let compiled = compile(&vertex, &fragment)?;
            Ok(Pair { compiled, vertex: vertex.parameters.into(), fragment: fragment.parameters.into() })
        })?;
        pair.check(vertex, fragment)?;
        Ok(pair.compiled)
    }

    /// Checks a pair of shaders that is drawn with by [`Rasterizer`], and
    /// gives how many numbers the vertex shader passes on.
    ///
    /// [`Rasterizer`]: crate::raster::Rasterizer
    pub(crate) fn varyings(&self, vertex: &Invocation, fragment: &Invocation, state: &PipelineState) -> Result<u32> {
        let count = |vertex: &Kernel, _: &Kernel| Ok(vertex.interface.varyings.len() as u32);
        self.pair(&self.0.varyings, vertex, fragment, state, count)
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

impl DeviceQueue {
    pub fn commands(&self) -> Commands {
        Commands::new(&self.device, self.queue.clone())
    }

    /// Waits for everything submitted to this queue.
    pub fn wait(&self) -> Result<()> {
        let result = self.queue.wait_all();
        self.device.0.backend.settle();
        result
    }

    pub fn object(&self) -> &Arc<dyn QueueObject> {
        self.queue.object()
    }
}
