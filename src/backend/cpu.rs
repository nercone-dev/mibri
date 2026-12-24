//! The processor.

use super::{Allocation, Backend, Command, GroupCount, Program, QueueObject};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::compile::native::{Frame, NativeProgram};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target, TextureModel};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::alloc::Layout;
use std::any::Any;
use std::cell::RefCell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Zeroed memory of the host, aligned for vectors and caches.
struct AlignedMemory {
    pointer: NonNull<u8>,
    layout: Layout,
}

impl AlignedMemory {
    const ALIGN: usize = 128;

    fn new(size: usize) -> Result<Self> {
        let failed = Error::OutOfMemory { bytes: size as u64 };
        let Ok(layout) = Layout::from_size_align(size.max(1), Self::ALIGN) else { return Err(failed) };
        // SAFETY: the layout has a size.
        let pointer = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).ok_or(failed)?;
        Ok(Self { pointer, layout })
    }
}

impl Drop for AlignedMemory {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout, and nothing else frees it.
        unsafe { std::alloc::dealloc(self.pointer.as_ptr(), self.layout) };
    }
}

struct CPUAllocation {
    pointer: NonNull<u8>,
    size: u64,
    location: MemoryLocation,
    /// `None` for memory that belongs to someone else.
    _memory: Option<AlignedMemory>,
}

// SAFETY: plain memory; who may touch it when is up to the frontend.
unsafe impl Send for CPUAllocation {}
// SAFETY: as above.
unsafe impl Sync for CPUAllocation {}

impl Allocation for CPUAllocation {
    fn address(&self) -> u64 {
        self.pointer.as_ptr() as u64
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        Some(self.pointer)
    }

    fn location(&self) -> MemoryLocation {
        self.location
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Program for NativeProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct CPUBackend {
    info: DeviceInfo,
    target: Target,
    pool: Arc<ThreadPool>,
}

impl CPUBackend {
    fn name() -> String {
        #[cfg(target_vendor = "apple")]
        let name = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|output| String::from_utf8(output.stdout).ok());
        #[cfg(target_os = "linux")]
        let name = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
            let line = text.lines().find(|line| line.starts_with("model name"))?;
            line.split_once(':').map(|(_, name)| name.to_owned())
        });
        #[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
        let name = std::env::var("PROCESSOR_IDENTIFIER").ok();
        name.map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.to_owned())
    }

    /// Bytes of memory of the machine, where it is known how to ask.
    fn memory() -> Option<u64> {
        #[cfg(target_vendor = "apple")]
        let memory = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|output| String::from_utf8(output.stdout).ok()?.trim().parse().ok());
        #[cfg(target_os = "linux")]
        let memory = std::fs::read_to_string("/proc/meminfo").ok().and_then(|text| {
            let line = text.lines().find(|line| line.starts_with("MemTotal"))?;
            line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kib| kib * 1024)
        });
        #[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
        let memory = None;
        memory
    }

    fn describe(lanes: u32) -> DeviceInfo {
        DeviceInfo {
            backend: BackendKind::CPU,
            index: 0,
            name: Self::name(),
            kind: DeviceKind::CPU,
            // A careful guess where it is not known.
            memory: Self::memory().unwrap_or(4 << 30),
            unified_memory: true,
            subgroup_size: lanes,
            max_workgroup_invocations: 1024,
            max_shared_memory: 1 << 20,
            max_allocation: isize::MAX as u64,
            float64: true,
            float16: true,
            atomic64: true,
            float32_filter: true,
        }
    }

    pub fn list() -> Vec<DeviceInfo> {
        if !NativeProgram::is_supported() {
            return Vec::new();
        }
        vec![Self::describe(DeviceOptions::default().cpu_subgroup_size)]
    }

    pub fn open(options: &DeviceOptions, checked: bool) -> Result<Self> {
        let lanes = options.cpu_subgroup_size;
        if ![4, 8, 16].contains(&lanes) {
            return Err(Error::Invalid(format!("subgroups on the CPU have 4, 8 or 16 lanes, not {lanes}")));
        }
        if !NativeProgram::is_supported() {
            return Err(Error::Unavailable("the processor lacks vector instructions".to_owned()));
        }
        let mut pool = ThreadPoolBuilder::new().thread_name(|index| format!("mibri-{index}"));
        if let Some(threads) = options.threads {
            pool = pool.num_threads(threads.max(1));
        }
        let pool = pool.build().map_err(|e| Error::Unavailable(format!("no threads could be started: {e}")))?;
        let target = Target {
            backend: BackendKind::CPU,
            checked,
            subgroup_size: lanes,
            textures: TextureModel::Memory,
            own_math: true,
            fma: NativeProgram::has_fma(),
            exact_fma: NativeProgram::has_fma(),
            own_reductions: false,
            float_atomics: false,
            tiles: Vec::new(),
            tile_alignment: 1,
            max_groups: [u32::MAX; 3],
        };
        Ok(Self { info: Self::describe(lanes), target, pool: Arc::new(pool) })
    }
}

impl Backend for CPUBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        let bytes = usize::try_from(size).ok().and_then(|size| size.checked_next_multiple_of(16));
        let memory = AlignedMemory::new(bytes.ok_or(Error::OutOfMemory { bytes: size })?)?;
        Ok(Arc::new(CPUAllocation { pointer: memory.pointer, size, location, _memory: Some(memory) }))
    }

    unsafe fn import(&self, pointer: NonNull<u8>, size: u64) -> Result<Arc<dyn Allocation>> {
        Ok(Arc::new(CPUAllocation { pointer, size, location: MemoryLocation::HostRead, _memory: None }))
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        Ok(Arc::new(NativeProgram::compile(kernel, self.info.subgroup_size)?))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(CPUQueue::new(self.pool.clone())?))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Default)]
struct Progress {
    done: Mutex<(u64, Vec<(u64, Error)>)>,
    changed: Condvar,
}

struct Job {
    submission: u64,
    commands: Arc<Vec<Command>>,
    waits: Vec<Fence>,
}

struct CPUQueue {
    sender: Mutex<(u64, Option<mpsc::Sender<Job>>)>,
    progress: Arc<Progress>,
    worker: Option<JoinHandle<()>>,
}

impl CPUQueue {
    fn new(pool: Arc<ThreadPool>) -> Result<Self> {
        let (sender, receiver) = mpsc::channel::<Job>();
        let progress = Arc::new(Progress::default());
        let shared = progress.clone();
        let worker = std::thread::Builder::new()
            .name("mibri-queue".to_owned())
            .spawn(move || {
                for job in receiver {
                    let result = job
                        .waits
                        .iter()
                        .try_for_each(Fence::wait)
                        .and_then(|()| job.commands.iter().try_for_each(|command| Worker::run(&pool, command)));
                    drop(job.commands);
                    let mut done = Lock::get(&shared.done);
                    done.0 = job.submission;
                    if let Err(error) = result {
                        done.1.push((job.submission, error));
                    }
                    drop(done);
                    shared.changed.notify_all();
                }
            })
            .map_err(|e| Error::Unavailable(format!("no thread could be started: {e}")))?;
        Ok(Self { sender: Mutex::new((0, Some(sender))), progress, worker: Some(worker) })
    }

    fn outcome(errors: &[(u64, Error)], submission: u64) -> Result<()> {
        match errors.iter().find(|(number, _)| *number == submission) {
            Some((_, error)) => Err(error.clone()),
            None => Ok(()),
        }
    }
}

impl Drop for CPUQueue {
    fn drop(&mut self) {
        // The worker ends when nothing can be sent any more.
        Lock::get(&self.sender).1 = None;
        if let Some(worker) = self.worker.take() {
            // The last reference may go away on the worker itself.
            if worker.thread().id() != std::thread::current().id() {
                let _ = worker.join();
            }
        }
    }
}

impl QueueObject for CPUQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        let mut sender = Lock::get(&self.sender);
        sender.0 += 1;
        let submission = sender.0;
        let job = Job { submission, commands, waits: waits.to_vec() };
        let sent = sender.1.as_ref().is_some_and(|sender| sender.send(job).is_ok());
        if sent {
            Ok(submission)
        } else {
            Err(Error::Driver { backend: BackendKind::CPU, message: "the queue's thread is gone".to_owned() })
        }
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        let done = Lock::get(&self.progress.done);
        Self::outcome(&done.1, submission)?;
        Ok(done.0 >= submission)
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        let mut done = Lock::get(&self.progress.done);
        while done.0 < submission {
            done = match deadline {
                None => self.progress.changed.wait(done).unwrap_or_else(PoisonError::into_inner),
                Some(deadline) => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(Error::Timeout);
                    }
                    self.progress.changed.wait_timeout(done, left).unwrap_or_else(PoisonError::into_inner).0
                }
            };
        }
        Self::outcome(&done.1, submission)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

thread_local! {
    /// Shared memory and contexts for the workgroups this thread runs.
    static SCRATCH: RefCell<Option<AlignedMemory>> = const { RefCell::new(None) };
}

/// Pointers that go to other threads.
#[derive(Clone, Copy)]
struct Span {
    from: *const u8,
    to: *mut u8,
}

impl Span {
    fn from(&self, offset: usize) -> *const u8 {
        self.from.wrapping_add(offset)
    }

    fn to(&self, offset: usize) -> *mut u8 {
        self.to.wrapping_add(offset)
    }
}

// SAFETY: threads work on different parts of the memory.
unsafe impl Send for Span {}
// SAFETY: as above.
unsafe impl Sync for Span {}

/// Runs the commands of a queue on the threads of the device.
struct Worker;

impl Worker {
    /// Bytes from which on copies are shared between threads.
    const PARALLEL: usize = 4 << 20;

    fn run(pool: &ThreadPool, command: &Command) -> Result<()> {
        match command {
            Command::Barrier => Ok(()),
            Command::Dispatch { program, arguments, groups, .. } => {
                let Some(program) = program.as_any().downcast_ref::<NativeProgram>() else {
                    return Err(Self::failed("a program of another backend"));
                };
                let groups = match groups {
                    GroupCount::Direct(groups) => *groups,
                    GroupCount::Indirect(memory, offset) => {
                        // SAFETY: the frontend checked that three numbers lie
                        // there, and what writes them ran before.
                        unsafe { std::ptr::read_unaligned((memory.address() + offset) as *const [u32; 3]) }
                    }
                };
                Self::dispatch(pool, program, arguments, groups)
            }
            Command::Copy { from, to, size } => {
                let span =
                    Span { from: (from.0.address() + from.1) as *const u8, to: (to.0.address() + to.1) as *mut u8 };
                Self::split(pool, *size as usize, &|start, size| {
                    // SAFETY: the frontend checked that both ranges exist and
                    // do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(span.from(start), span.to(start), size) };
                });
                Ok(())
            }
            Command::Fill { memory, offset, size, value } => {
                let to = (memory.address() + offset) as *mut u8;
                let span = Span { from: to, to };
                Self::split(pool, *size as usize, &|start, size| {
                    // SAFETY: the frontend checked that the range exists and
                    // is made of whole aligned words.
                    let words = unsafe { std::slice::from_raw_parts_mut(span.to(start).cast::<u32>(), size / 4) };
                    words.fill(*value);
                });
                Ok(())
            }
            Command::CopyToTexture { .. } | Command::CopyFromTexture { .. } | Command::Render(_) => {
                Err(Self::failed("textures are plain memory here"))
            }
        }
    }

    fn failed(message: &str) -> Error {
        Error::Driver { backend: BackendKind::CPU, message: message.to_owned() }
    }

    /// Calls `f` with the start and size of parts of `size` bytes, on several
    /// threads if that is worth it.
    fn split(pool: &ThreadPool, size: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        if size < Self::PARALLEL {
            return f(0, size);
        }
        let part = size.div_ceil(pool.current_num_threads()).next_multiple_of(4096);
        pool.scope(|scope| {
            for start in (0..size).step_by(part) {
                scope.spawn(move |_| f(start, part.min(size - start)));
            }
        });
    }

    fn dispatch(pool: &ThreadPool, program: &NativeProgram, arguments: &[u8], count: [u32; 3]) -> Result<()> {
        let total = count.iter().try_fold(1u64, |product, n| product.checked_mul(*n as u64));
        let total = total.ok_or_else(|| Self::failed("more than 2^64 workgroups"))?;
        if total == 0 {
            return Ok(());
        }
        // The block has to be as aligned as the types in it.
        let block = AlignedMemory::new(arguments.len())?;
        // SAFETY: the block is new and as large.
        unsafe { std::ptr::copy_nonoverlapping(arguments.as_ptr(), block.pointer.as_ptr(), arguments.len()) };
        let block = Span { from: block.pointer.as_ptr(), to: block.pointer.as_ptr() };
        let threads = pool.current_num_threads() as u64;
        let next = AtomicU64::new(0);
        let failure = Mutex::new(None);
        let part = (total / (threads * 8)).max(1);
        let work = || {
            let result = Self::with_scratch(program, |shared, context| {
                loop {
                    let start = next.fetch_add(part, Ordering::Relaxed);
                    if start >= total {
                        break;
                    }
                    for index in start..(start + part).min(total) {
                        let (row, x) = (index / count[0] as u64, index % count[0] as u64);
                        let (z, y) = (row / count[1] as u64, row % count[1] as u64);
                        let group = [x as u32, y as u32, z as u32];
                        let frame = Frame { arguments: block.from(0), shared, context, group, count, subgroup: 0 };
                        // SAFETY: the frontend made the arguments for this
                        // kernel and keeps its buffers alive; the memory has
                        // the sizes the program asks for.
                        if !unsafe { program.run(frame) } {
                            next.store(total, Ordering::Relaxed);
                            let message = "not all invocations of a workgroup came to the same barrier";
                            Lock::get(&failure).get_or_insert(Self::failed(message));
                            return;
                        }
                    }
                }
            });
            if let Err(error) = result {
                *Lock::get(&failure) = Some(error);
            }
        };
        let threads = threads.min(total);
        if threads == 1 {
            work();
        } else {
            pool.scope(|scope| (0..threads).for_each(|_| scope.spawn(|_| work())));
        }
        match failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Calls `f` with shared memory and contexts for a workgroup.
    fn with_scratch(program: &NativeProgram, f: impl FnOnce(*mut u8, *mut u8)) -> Result<()> {
        let shared = program.shared_size();
        let size = shared + program.context_size() * program.subgroups() as usize;
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let memory = match scratch.take() {
                Some(memory) if memory.layout.size() >= size => memory,
                _ => AlignedMemory::new(size)?,
            };
            let start = memory.pointer.as_ptr();
            // SAFETY: the memory has room for both parts.
            f(start, unsafe { start.add(shared) });
            *scratch = Some(memory);
            Ok(())
        })
    }
}
