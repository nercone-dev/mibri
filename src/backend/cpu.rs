//! The processor.

use super::{Allocation, Backend, Command, GroupCount, Program, QueueObject};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::compile::native::{Frame, NativeProgram};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target, TextureModel};
use crate::memory::MemoryStatus;
#[cfg(target_vendor = "apple")]
use crate::memory::System;
use rayon::{Scope, ThreadPool, ThreadPoolBuilder};
use std::alloc::Layout;
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Zeroed memory of the host, aligned for vectors and caches.
struct AlignedMemory {
    pointer: NonNull<u8>,
    size: usize,
    /// What the allocator gave, which `pointer` is inside of.
    start: NonNull<u8>,
    layout: Layout,
}

impl AlignedMemory {
    const ALIGN: usize = 128;
    /// What every allocator aligns to by itself. Asked for more, Rust's writes
    /// the zeros itself, so that all of the memory is taken from the system at
    /// once; otherwise a page is taken when it is first used.
    const NATURAL: usize = 8;

    fn new(size: usize) -> Result<Self> {
        let failed = Error::OutOfMemory { bytes: size as u64 };
        let layout = size.checked_add(Self::ALIGN).map(|bytes| Layout::from_size_align(bytes, Self::NATURAL));
        let Some(Ok(layout)) = layout else { return Err(failed) };
        // SAFETY: the layout has a size.
        let start = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).ok_or(failed)?;
        let before = start.addr().get().next_multiple_of(Self::ALIGN) - start.addr().get();
        // SAFETY: less than `ALIGN` bytes on, `size` bytes are left.
        let pointer = unsafe { start.add(before) };
        Ok(Self { pointer, size, start, layout })
    }
}

impl Drop for AlignedMemory {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout, and nothing else frees it.
        unsafe { std::alloc::dealloc(self.start.as_ptr(), self.layout) };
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
        let name = System::text(c"machdep.cpu.brand_string");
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

    fn describe(lanes: u32) -> DeviceInfo {
        DeviceInfo {
            backend: BackendKind::CPU,
            index: 0,
            name: Self::name(),
            kind: DeviceKind::CPU,
            // A careful guess where it is not known.
            memory: MemoryStatus::of_host().map_or(4 << 30, |status| status.total),
            unified_memory: true,
            subgroup_size: lanes,
            max_workgroup_invocations: 1024,
            max_shared_memory: 1 << 20,
            max_allocation: isize::MAX as u64,
            float64: true,
            float16: true,
            atomic64: true,
            float32_filter: true,
            indirect_draws: false,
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
            tiles: NativeProgram::tiles(),
            tile_alignment: 1,
            max_groups: [u32::MAX; 3],
            max_invocations: None,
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

    fn memory(&self) -> Result<MemoryStatus> {
        MemoryStatus::of_host().ok_or_else(|| self.unsupported("way to tell how much memory is left"))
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
    /// The last submission that is done, and those that failed.
    done: Mutex<(u64, HashMap<u64, Error>)>,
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
                    let run = || {
                        job.waits.iter().try_for_each(Fence::wait)?;
                        job.commands.iter().try_for_each(|command| Worker::run(&pool, command))
                    };
                    // Who waits for the job would do so for ever if a panic
                    // ended this thread.
                    let result = std::panic::catch_unwind(AssertUnwindSafe(run))
                        .unwrap_or_else(|_| Err(Worker::failed("a panic ended the work")));
                    // Before anyone is told: their queues may only wait for this.
                    drop((job.commands, job.waits));
                    let mut done = Lock::get(&shared.done);
                    done.0 = job.submission;
                    if let Err(error) = result {
                        done.1.insert(job.submission, error);
                    }
                    drop(done);
                    shared.changed.notify_all();
                }
            })
            .map_err(|e| Error::Unavailable(format!("no thread could be started: {e}")))?;
        Ok(Self { sender: Mutex::new((0, Some(sender))), progress, worker: Some(worker) })
    }

    fn outcome(errors: &HashMap<u64, Error>, submission: u64) -> Result<()> {
        errors.get(&submission).map_or(Ok(()), |error| Err(error.clone()))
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
    /// Bytes for workgroups that a thread keeps for the next dispatch, at most.
    const KEPT: usize = 1 << 20;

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
        let work = Work { program, arguments: block, count, total, next: AtomicU64::new(0), failure: Mutex::new(None) };
        let helpers = (pool.current_num_threads() as u64).min(total) - 1;
        pool.in_place_scope(|scope| work.lead(scope, helpers));
        match work.failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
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
                Some(memory) if memory.size >= size => memory,
                _ => AlignedMemory::new(size)?,
            };
            let start = memory.pointer.as_ptr();
            // SAFETY: the memory has room for both parts.
            f(start, unsafe { start.add(shared) });
            // One kernel that needs much must not take it from all others.
            *scratch = (memory.size <= Self::KEPT).then_some(memory);
            Ok(())
        })
    }
}

/// The workgroups of a dispatch, which threads take in parts.
struct Work<'a> {
    program: &'a NativeProgram,
    arguments: Span,
    count: [u32; 3],
    total: u64,
    /// The first workgroup that nobody took.
    next: AtomicU64,
    failure: Mutex<Option<Error>>,
}

impl Work<'_> {
    /// What another thread has to save to be worth waking. That takes some
    /// microseconds by itself, and afterwards the thread looks for more work
    /// for a while before it sleeps again.
    const WORTH: Duration = Duration::from_micros(10);

    /// Some of the workgroups that are left; more in the beginning, so that
    /// all of `threads` are done at about the same time in the end.
    fn share(&self, threads: u64) -> u64 {
        let left = self.total.saturating_sub(self.next.load(Ordering::Relaxed));
        (left / (threads * 4)).max(1)
    }

    fn take(&self, part: u64) -> Option<Range<u64>> {
        let start = self.next.fetch_add(part, Ordering::Relaxed);
        (start < self.total).then(|| start..self.total.min(start.saturating_add(part)))
    }

    /// Runs some workgroups. `false` if one of them failed.
    fn run(&self, groups: Range<u64>, shared: *mut u8, context: *mut u8) -> bool {
        let [width, height, _] = self.count.map(u64::from);
        for index in groups {
            let (row, x) = (index / width, index % width);
            let group = [x as u32, (row % height) as u32, (row / height) as u32];
            let arguments = self.arguments.from(0);
            let frame = Frame { arguments, shared, context, group, count: self.count, subgroup: 0 };
            // SAFETY: the frontend made the arguments for this kernel and
            // keeps its buffers alive; the memory has the sizes the program
            // asks for.
            if !unsafe { self.program.run(frame) } {
                self.next.store(self.total, Ordering::Relaxed);
                let message = "not all invocations of a workgroup came to the same barrier";
                Lock::get(&self.failure).get_or_insert(Worker::failed(message));
                return false;
            }
        }
        true
    }

    /// Calls `f` with memory for a workgroup.
    fn with_scratch(&self, f: impl FnOnce(*mut u8, *mut u8)) {
        if let Err(error) = Worker::with_scratch(self.program, f) {
            *Lock::get(&self.failure) = Some(error);
        }
    }

    /// Does the work, and calls up to `most` other threads as soon as it turns
    /// out to be enough for them: how long a kernel takes shows only then.
    fn lead<'scope>(&'scope self, scope: &Scope<'scope>, most: u64) {
        self.with_scratch(|shared, context| {
            let (mut part, mut helpers) = (1, 0);
            let mut start = Instant::now();
            while let Some(groups) = self.take(part) {
                let size = groups.end - groups.start;
                if !self.run(groups, shared, context) {
                    return;
                }
                if helpers == most {
                    part = self.share(most + 1);
                    continue;
                }
                let now = Instant::now();
                let time = now - std::mem::replace(&mut start, now);
                let left = self.total.saturating_sub(self.next.load(Ordering::Relaxed));
                let alone = time.as_nanos() * left as u128 / size as u128;
                let wanted = u64::try_from(alone / Self::WORTH.as_nanos()).unwrap_or(u64::MAX).min(left).min(most);
                while helpers < wanted {
                    helpers += 1;
                    scope.spawn(move |_| self.help(most + 1));
                }
                // The clock takes time, too, so it is not asked too often. But the
                // next workgroups may take much longer than those so far, so a
                // part is never more than with all threads.
                part = if time * 4 < Self::WORTH { part * 2 } else { part }.min(self.share(most + 1));
            }
        });
    }

    /// Does a part of the work after the other until nothing is left.
    fn help(&self, threads: u64) {
        self.with_scratch(|shared, context| {
            while let Some(groups) = self.take(self.share(threads)) {
                if !self.run(groups, shared, context) {
                    return;
                }
            }
        });
    }
}
