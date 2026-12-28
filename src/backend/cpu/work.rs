//! What a command does, divided between the threads of the device.

use super::CPUProgram;
use super::team::{Invitations, Team};
use crate::atomic::AtomicU64;
use crate::backend::host::{AlignedMemory, HostMemory};
use crate::backend::{Arguments, Command, GroupCount};
use crate::compile::processor::Frame;
use crate::device::{BackendKind, Lock};
use crate::error::{Error, Result};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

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
pub(super) struct Worker;

impl Worker {
    /// Bytes from which on copies are shared between threads.
    const PARALLEL: usize = 4 << 20;
    /// Bytes for workgroups that a thread keeps for the next dispatch, at most.
    const KEPT: usize = 4 << 20;

    /// Large dispatches share their workgroups. Single-group dispatches
    /// have no work to share individually, but independent neighbors can
    /// use the team together. A barrier always ends the run.
    pub fn run(team: &Team, mut commands: &[Command]) -> Result<()> {
        let single =
            |command: &Command| matches!(command, Command::Dispatch { groups: GroupCount::Direct([1, 1, 1]), .. });
        while let Some((first, rest)) = commands.split_first() {
            if team.size() > 1 && single(first) && rest.first().is_some_and(single) {
                let count = 1 + rest.iter().take_while(|command| single(command)).count();
                Self::independent(team, &commands[..count])?;
                commands = &commands[count..];
            } else if matches!(first, Command::Copy { .. } | Command::Fill { .. })
                && let Some((merged, extra)) = first.merged(rest)
            {
                Self::one(team, &merged)?;
                commands = &rest[extra..];
            } else {
                Self::one(team, first)?;
                commands = rest;
            }
        }
        Ok(())
    }

    fn independent(team: &Team, commands: &[Command]) -> Result<()> {
        let run = |part: &[Command]| part.iter().try_for_each(|command| Self::one(team, command));
        // Measure a few before waking helpers. As with workgroups, the
        // leader can finish everything even if no helper arrives.
        const SAMPLE: usize = 4;
        if commands.len() <= SAMPLE {
            return run(commands);
        }
        let (sample, rest) = commands.split_at(SAMPLE);
        let start = Instant::now();
        run(sample)?;
        let estimate = start.elapsed().as_nanos() * rest.len() as u128 / SAMPLE as u128;
        let helpers = (estimate / Work::WORTH.as_nanos()).min((team.size() - 1).min(rest.len() - 1) as u128) as usize;
        if helpers == 0 {
            return run(rest);
        }
        let part = rest.len().div_ceil((helpers + 1) * 4);
        let next = AtomicUsize::new(0);
        let failure = Mutex::new(None);
        let work = || {
            loop {
                let start = next.fetch_add(part, Ordering::Relaxed);
                if start >= rest.len() {
                    break;
                }
                if let Err(error) = run(&rest[start..(start + part).min(rest.len())]) {
                    next.store(rest.len(), Ordering::Relaxed);
                    Lock::get(&failure).get_or_insert(error);
                    break;
                }
            }
        };
        team.lead(&work, |others| {
            others.send(helpers);
            work();
        });
        failure.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
    }

    fn one(team: &Team, command: &Command) -> Result<()> {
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
                    unsafe { HostMemory::copy(span.from(start), span.to(start), size) };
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

    pub fn failed(message: &str) -> Error {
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

    fn dispatch(team: &Team, program: &CPUProgram, arguments: &Arguments, count: [u32; 3]) -> Result<()> {
        let total = count.iter().try_fold(1u64, |product, n| product.checked_mul(*n as u64));
        let total = total.ok_or_else(|| Self::failed("more than 2^64 workgroups"))?;
        if total == 0 {
            return Ok(());
        }
        // Arguments are aligned for every scalar. All helpers finish before
        // this borrow ends, so even a replay needs no per-dispatch copy.
        let threads = (team.size() as u64).min(total);
        let next = AtomicU64::new(0);
        let work = Work { program, arguments, count, total, threads, next, failure: Mutex::new(None) };
        if threads == 1 {
            // No other thread can take a group. Skip the shared counter
            // and the progressively smaller chunks.
            work.with_scratch(|frame| {
                work.run(0..total, frame);
            })?;
        } else {
            // Without memory for one thread, the others do its part.
            team.lead(&|| drop(work.help()), |others| work.lead(others));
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
            Some(memory) if memory.size() >= size => memory,
            _ => AlignedMemory::new(size)?,
        };
        let start = memory.pointer().as_ptr();
        // SAFETY: the memory has room for both parts.
        f(start, unsafe { start.add(shared) });
        // One kernel that needs much must not take it from all others.
        if memory.size() <= Self::KEPT {
            let _ = SCRATCH.try_with(|scratch| scratch.replace(Some(memory)));
        }
        Ok(())
    }
}

/// The workgroups of a dispatch, which threads take in parts.
struct Work<'a> {
    program: &'a CPUProgram,
    arguments: &'a Arguments,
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

    /// Some of the workgroups that are left, if so many threads work; more in the
    /// beginning, so that all of them are done at about the same time in the end.
    fn share(&self, threads: u64) -> u64 {
        let left = self.total.saturating_sub(self.next.load(Ordering::Relaxed));
        (left / (threads * 4)).max(1)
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
        // Decode the first coordinate once per chunk. For a 1D grid
        // even that division is unnecessary.
        let [width, height, _] = self.count;
        let mut group = if groups.start < width as u64 {
            [groups.start as u32, 0, 0]
        } else {
            let row = groups.start / width as u64;
            [(groups.start % width as u64) as u32, (row % height as u64) as u32, (row / height as u64) as u32]
        };
        let at_once = self.program.code.groups_at_once();
        let mut left = groups.end - groups.start;
        while left > 0 {
            let in_row = left.min(at_once.min(width - group[0]) as u64) as u32;
            let frame = Frame { group, groups: in_row, ..frame };
            // SAFETY: the frame was prepared, and the frontend keeps the
            // buffers alive.
            if !unsafe { self.program.code.run(frame) } {
                self.next.store(self.total, Ordering::Relaxed);
                let message = "not all invocations of a workgroup came to the same barrier";
                Lock::get(&self.failure).get_or_insert(Worker::failed(message));
                return false;
            }
            left -= in_row as u64;
            group[0] += in_row;
            if group[0] == width {
                group[0] = 0;
                group[1] += 1;
                if group[1] == height {
                    group[1] = 0;
                    group[2] += 1;
                }
            }
        }
        true
    }

    /// Calls `f` with memory that is ready for workgroups, if there is any.
    fn with_scratch(&self, f: impl FnOnce(Frame)) -> Result<()> {
        let run = |shared, context| {
            let arguments = self.arguments.as_ptr();
            let frame = Frame { arguments, shared, context, group: [0; 3], count: self.count, subgroup: 0, groups: 1 };
            // SAFETY: the frontend made the arguments for this kernel and
            // keeps its buffers alive; the memory has the sizes the program
            // asks for, and was zero when it was new.
            unsafe { self.program.code.prepare(frame) };
            f(frame);
        };
        Worker::with_scratch(self.program, run)
    }

    /// Does the work, and calls other threads for as much as it seems to be:
    /// at first by what the kernel took last time, and then by what it takes
    /// now, as that depends on loops and data.
    fn lead(&self, others: &Invitations<'_>) {
        let done = self.with_scratch(|frame| {
            let mut helpers = 0;
            // Gives the number of all who work then.
            let mut call = |time: f64| {
                let wanted = self.wanted(time);
                if wanted > helpers {
                    others.send((wanted - helpers) as usize);
                    helpers = wanted;
                }
                helpers + 1
            };
            let mut threads = call(*Lock::get(&self.program.time));
            let mut part = if threads == self.threads { self.share(threads) } else { 1 };
            let mut start = Instant::now();
            let (mut groups, mut time) = (0, 0.0);
            while let Some(taken) = self.take(part) {
                let size = taken.end - taken.start;
                if !self.run(taken, frame) {
                    return;
                }
                if threads == self.threads && groups > 0 {
                    part = self.share(threads);
                    continue;
                }
                let now = Instant::now();
                let last = now - std::mem::replace(&mut start, now);
                (groups, time) = (groups + size, time + last.as_nanos() as f64);
                threads = call(last.as_nanos() as f64 / size as f64);
                // The clock takes time, too, so it is not asked too often. But the
                // next workgroups may take much longer than those so far, so a
                // part is hardly more than with all threads.
                let most = self.share(threads).min(self.share(self.threads) * 4);
                part = if last * 4 < Self::WORTH { part * 2 } else { part }.min(most);
            }
            if groups > 0 {
                *Lock::get(&self.program.time) = time / groups as f64;
            }
        });
        if let Err(error) = done {
            Lock::get(&self.failure).get_or_insert(error);
        }
    }

    /// Does a part of the work after the other until nothing is left.
    fn help(&self) -> Result<()> {
        self.with_scratch(|frame| {
            while let Some(groups) = self.take(self.share(self.threads)) {
                if !self.run(groups, frame) {
                    return;
                }
            }
        })
    }
}
