//! The processor.

mod float;
mod team;

use super::{Allocation, Backend, Command, GroupCount, Program, QueueObject};
use crate::atomic::AtomicU64;
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::compile::processor::{Frame, ProcessorProgram, Way};
use crate::device::{BackendKind, DeviceInfo, DeviceKind, DeviceOptions, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::{Kernel, Target, TextureModel};
use crate::memory::MemoryStatus;
#[cfg(target_vendor = "apple")]
use crate::memory::System;
use float::FloatMode;
use std::alloc::Layout;
use std::any::Any;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use team::{Invitations, Team};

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

struct CPUProgram {
    code: ProcessorProgram,
    /// Nanoseconds that a workgroup took last, or 0.
    time: Mutex<f64>,
}

impl Program for CPUProgram {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct CPUBackend {
    info: DeviceInfo,
    target: Target,
    way: Way,
    team: Arc<Team>,
}

impl CPUBackend {
    fn name() -> String {
        let name = cfg_select! {
            target_vendor = "apple" => { System::text(c"machdep.cpu.brand_string") }
            any(target_os = "linux", target_os = "android") => {
                std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
                    // (What it is called depends on the architecture.)
                    let is_name = |key: &str| ["model name", "uarch", "Hardware", "cpu"].contains(&key.trim());
                    let (_, name) = text.lines().filter_map(|line| line.split_once(':')).find(|(key, _)| is_name(key))?;
                    Some(name.to_owned())
                })
            }
            _ => { std::env::var("PROCESSOR_IDENTIFIER").ok() }
        };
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
            atomic64: cfg!(target_has_atomic = "64"),
            float32_filter: true,
            indirect_draws: false,
        }
    }

    pub fn list() -> Vec<DeviceInfo> {
        vec![Self::describe(Way::best().usual_lanes())]
    }

    pub fn open(_index: usize, options: &DeviceOptions, checked: bool) -> Result<Arc<dyn Backend>> {
        let way = if options.interpret { Way::Interpreted } else { Way::best() };
        let lanes = options.cpu_subgroup_size.unwrap_or(way.usual_lanes());
        if !ProcessorProgram::LANES.contains(&lanes) {
            let known = ProcessorProgram::LANES;
            return Err(Error::Invalid(format!("subgroups on the CPU have one of {known:?} lanes, not {lanes}")));
        }
        let team = Team::new(options.threads.unwrap_or_else(DeviceOptions::usual_threads).max(1));
        let target = Target {
            backend: BackendKind::CPU,
            checked,
            subgroup_size: lanes,
            textures: TextureModel::Memory,
            // (A step of the interpreter is best spent on all of a function.)
            own_math: way == Way::Native,
            fma: way.has_fma(),
            exact_fma: way == Way::Interpreted || way.has_fma(),
            reductions: way.reductions(),
            float_atomics: false,
            long_loops: way == Way::Native,
            tiles: way.tiles(),
            tile_alignment: 1,
            max_groups: [u32::MAX; 3],
            max_invocations: None,
        };
        Ok(Arc::new(Self { info: Self::describe(lanes), target, way, team: Arc::new(team) }))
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
        let code = ProcessorProgram::compile(kernel, self.info.subgroup_size, self.way)?;
        Ok(Arc::new(CPUProgram { code, time: Mutex::default() }))
    }

    fn queue(&self, _kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(CPUQueue::new(self.team.clone())))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct Job {
    submission: u64,
    commands: Arc<Vec<Command>>,
    waits: Vec<Fence>,
}

/// What was submitted, and how far it got.
#[derive(Default)]
struct Progress {
    /// Submissions that nobody started, in their order.
    pending: VecDeque<Job>,
    /// The last submission.
    last: u64,
    is_running: bool,
    /// The last submission that is done, and those that failed.
    done: u64,
    errors: HashMap<u64, Error>,
    is_closed: bool,
}

impl Progress {
    fn outcome(&self, submission: u64) -> Result<()> {
        self.errors.get(&submission).map_or(Ok(()), |error| Err(error.clone()))
    }
}

/// Runs submissions one after the other, on a thread of its own or on one that
/// waits for them: who asks for a result often does so right after the
/// submission, and to wake two threads would take longer than many a kernel.
struct Jobs {
    team: Arc<Team>,
    progress: Mutex<Progress>,
    /// For the queue's thread: there is something to run, or the queue is closed.
    arrived: Condvar,
    /// For those who wait: a submission is done.
    changed: Condvar,
}

impl Jobs {
    /// Runs the first submission that is pending, unless there is none or
    /// another one is running: then the progress comes back at once.
    fn run_next<'a>(&'a self, mut progress: MutexGuard<'a, Progress>) -> (bool, MutexGuard<'a, Progress>) {
        if progress.is_running {
            return (false, progress);
        }
        let Some(job) = progress.pending.pop_front() else { return (false, progress) };
        progress.is_running = true;
        drop(progress);
        let run = || {
            // The thread may be one of the program's.
            let _mode = FloatMode::usual();
            job.waits.iter().try_for_each(Fence::wait)?;
            job.commands.iter().try_for_each(|command| Worker::run(&self.team, command))
        };
        // Who waits for the job would do so for ever if a panic ended this.
        let result = std::panic::catch_unwind(AssertUnwindSafe(run))
            .unwrap_or_else(|_| Err(Worker::failed("a panic ended the work")));
        // Before anyone is told: their queues may only wait for this.
        drop((job.commands, job.waits));
        let mut progress = Lock::get(&self.progress);
        progress.is_running = false;
        progress.done = job.submission;
        if let Err(error) = result {
            progress.errors.insert(job.submission, error);
        }
        self.changed.notify_all();
        if !progress.pending.is_empty() {
            self.arrived.notify_one();
        }
        (true, progress)
    }

    /// What the queue's thread does until the queue is closed and empty.
    fn work(&self) {
        let mut progress = Lock::get(&self.progress);
        loop {
            let has_run;
            (has_run, progress) = self.run_next(progress);
            if has_run {
                continue;
            }
            if progress.is_closed && progress.pending.is_empty() {
                return;
            }
            progress = self.arrived.wait(progress).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

struct CPUQueue {
    jobs: Arc<Jobs>,
    /// `None` where no thread could be started. Then whoever submits does the
    /// work.
    worker: Option<JoinHandle<()>>,
}

impl CPUQueue {
    fn new(team: Arc<Team>) -> Self {
        let jobs = Jobs { team, progress: Mutex::default(), arrived: Condvar::new(), changed: Condvar::new() };
        let jobs = Arc::new(jobs);
        let shared = jobs.clone();
        let worker = std::thread::Builder::new().name("mibri-queue".to_owned()).spawn(move || shared.work()).ok();
        Self { jobs, worker }
    }
}

impl Drop for CPUQueue {
    fn drop(&mut self) {
        Lock::get(&self.jobs.progress).is_closed = true;
        self.jobs.arrived.notify_one();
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
        let mut progress = Lock::get(&self.jobs.progress);
        progress.last += 1;
        let submission = progress.last;
        progress.pending.push_back(Job { submission, commands, waits: waits.to_vec() });
        if self.worker.is_some() {
            drop(progress);
            self.jobs.arrived.notify_one();
        } else {
            let mut has_run = true;
            while has_run {
                (has_run, progress) = self.jobs.run_next(progress);
            }
        }
        Ok(submission)
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        let progress = Lock::get(&self.jobs.progress);
        progress.outcome(submission)?;
        Ok(progress.done >= submission)
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let mut progress = Lock::get(&self.jobs.progress);
        if progress.done >= submission {
            // (Without asking for the time, which not every system knows.)
            return progress.outcome(submission);
        }
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        while progress.done < submission {
            let Some(deadline) = deadline else {
                let has_run;
                (has_run, progress) = self.jobs.run_next(progress);
                if !has_run {
                    progress = self.jobs.changed.wait(progress).unwrap_or_else(PoisonError::into_inner);
                }
                continue;
            };
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(Error::Timeout);
            }
            progress = self.jobs.changed.wait_timeout(progress, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        progress.outcome(submission)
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

    fn run(team: &Team, command: &Command) -> Result<()> {
        match command {
            Command::Barrier => Ok(()),
            Command::Dispatch { program, arguments, groups, .. } => {
                let Some(program) = program.as_any().downcast_ref::<CPUProgram>() else {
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
                Self::dispatch(team, program, arguments, groups)
            }
            Command::Copy { from, to, size } => {
                let span =
                    Span { from: (from.0.address() + from.1) as *const u8, to: (to.0.address() + to.1) as *mut u8 };
                Self::split(team, *size as usize, &|start, size| {
                    // SAFETY: the frontend checked that both ranges exist and
                    // do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(span.from(start), span.to(start), size) };
                });
                Ok(())
            }
            Command::Fill { memory, offset, size, value } => {
                let to = (memory.address() + offset) as *mut u8;
                let span = Span { from: to, to };
                Self::split(team, *size as usize, &|start, size| {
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
    fn split(team: &Team, size: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        if size < Self::PARALLEL {
            return f(0, size);
        }
        let part = size.div_ceil(team.size()).next_multiple_of(4096);
        let next = AtomicUsize::new(0);
        let work = || {
            loop {
                let start = next.fetch_add(part, Ordering::Relaxed);
                if start >= size {
                    return;
                }
                f(start, part.min(size - start));
            }
        };
        team.lead(&work, |others| {
            others.send(size.div_ceil(part) - 1);
            work();
        });
    }

    fn dispatch(team: &Team, program: &CPUProgram, arguments: &[u8], count: [u32; 3]) -> Result<()> {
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
        let threads = (team.size() as u64).min(total);
        let next = AtomicU64::new(0);
        let work = Work { program, arguments: block, count, total, threads, next, failure: Mutex::new(None) };
        if threads == 1 {
            work.help();
        } else {
            team.lead(&|| work.help(), |others| work.lead(others));
        }
        match work.failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Calls `f` with shared memory and contexts for a workgroup.
    fn with_scratch(program: &CPUProgram, f: impl FnOnce(*mut u8, *mut u8)) -> Result<()> {
        let shared = program.code.shared_size();
        let size = shared + program.code.context_size() * program.code.subgroups() as usize;
        // (A thread that ends may wait for work after it lost what it kept.)
        let kept = SCRATCH.try_with(RefCell::take).ok().flatten();
        let memory = match kept {
            Some(memory) if memory.size >= size => memory,
            _ => AlignedMemory::new(size)?,
        };
        let start = memory.pointer.as_ptr();
        // SAFETY: the memory has room for both parts.
        f(start, unsafe { start.add(shared) });
        // One kernel that needs much must not take it from all others.
        if memory.size <= Self::KEPT {
            let _ = SCRATCH.try_with(|scratch| scratch.replace(Some(memory)));
        }
        Ok(())
    }
}

/// The workgroups of a dispatch, which threads take in parts.
struct Work<'a> {
    program: &'a CPUProgram,
    arguments: Span,
    count: [u32; 3],
    total: u64,
    /// Threads that can have a part of it.
    threads: u64,
    /// The first workgroup that nobody took.
    next: AtomicU64,
    failure: Mutex<Option<Error>>,
}

impl Work<'_> {
    /// What another thread has to save to be worth calling. One that sleeps
    /// needs some microseconds to come, and afterwards looks for more work
    /// for a while before it sleeps again.
    const WORTH: Duration = Duration::from_micros(10);

    /// Some of the workgroups that are left; more in the beginning, so that
    /// all threads are done at about the same time in the end.
    fn share(&self) -> u64 {
        let left = self.total.saturating_sub(self.next.load(Ordering::Relaxed));
        (left / (self.threads * 4)).max(1)
    }

    /// How many threads would be worth calling for what is left, if a workgroup
    /// takes `time` nanoseconds.
    fn wanted(&self, time: f64) -> u64 {
        let left = self.total.saturating_sub(self.next.load(Ordering::Relaxed));
        // (Casts saturate.)
        let worth = (left as f64 * time / Self::WORTH.as_nanos() as f64) as u64;
        worth.min(left).min(self.threads - 1)
    }

    fn take(&self, part: u64) -> Option<Range<u64>> {
        let start = self.next.fetch_add(part, Ordering::Relaxed);
        (start < self.total).then(|| start..self.total.min(start.saturating_add(part)))
    }

    /// Runs some workgroups with memory from `with_scratch`. `false` if one of
    /// them failed.
    fn run(&self, groups: Range<u64>, frame: Frame) -> bool {
        let [width, height, _] = self.count.map(u64::from);
        for index in groups {
            let (row, x) = (index / width, index % width);
            let group = [x as u32, (row % height) as u32, (row / height) as u32];
            let frame = Frame { group, ..frame };
            // SAFETY: the frame was prepared, and the frontend keeps the
            // buffers alive.
            if !unsafe { self.program.code.run(frame) } {
                self.next.store(self.total, Ordering::Relaxed);
                let message = "not all invocations of a workgroup came to the same barrier";
                Lock::get(&self.failure).get_or_insert(Worker::failed(message));
                return false;
            }
        }
        true
    }

    /// Calls `f` with memory that is ready for workgroups.
    fn with_scratch(&self, f: impl FnOnce(Frame)) {
        let run = |shared, context| {
            let arguments = self.arguments.from(0);
            let frame = Frame { arguments, shared, context, group: [0; 3], count: self.count, subgroup: 0 };
            // SAFETY: the frontend made the arguments for this kernel and
            // keeps its buffers alive; the memory has the sizes the program
            // asks for, and was zero when it was new.
            unsafe { self.program.code.prepare(frame) };
            f(frame);
        };
        if let Err(error) = Worker::with_scratch(self.program, run) {
            *Lock::get(&self.failure) = Some(error);
        }
    }

    /// Does the work, and calls other threads for as much as it seems to be:
    /// at first by what the kernel took last time, and then by what it takes
    /// now, as that depends on loops and data.
    fn lead(&self, others: &Invitations<'_>) {
        self.with_scratch(|frame| {
            let mut helpers = 0;
            let mut call = |time: f64| {
                let wanted = self.wanted(time);
                if wanted > helpers {
                    others.send((wanted - helpers) as usize);
                    helpers = wanted;
                }
                helpers == self.threads - 1
            };
            let mut has_all = call(*Lock::get(&self.program.time));
            let (mut part, mut start) = (if has_all { self.share() } else { 1 }, Instant::now());
            let (mut groups, mut time) = (0, 0.0);
            while let Some(taken) = self.take(part) {
                let size = taken.end - taken.start;
                if !self.run(taken, frame) {
                    return;
                }
                if has_all && groups > 0 {
                    part = self.share();
                    continue;
                }
                let now = Instant::now();
                let last = now - std::mem::replace(&mut start, now);
                (groups, time) = (groups + size, time + last.as_nanos() as f64);
                has_all = call(last.as_nanos() as f64 / size as f64);
                // The clock takes time, too, so it is not asked too often. But the
                // next workgroups may take much longer than those so far, so a
                // part is never more than with all threads.
                part = if last * 4 < Self::WORTH { part * 2 } else { part }.min(self.share());
            }
            if groups > 0 {
                *Lock::get(&self.program.time) = time / groups as f64;
            }
        });
    }

    /// Does a part of the work after the other until nothing is left.
    fn help(&self) {
        self.with_scratch(|frame| {
            while let Some(groups) = self.take(self.share()) {
                if !self.run(groups, frame) {
                    return;
                }
            }
        });
    }
}
