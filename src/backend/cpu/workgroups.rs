//! The workgroups of a dispatch, divided between threads.
//!
//! Threads take the next few workgroups until none are left ([`Workgroups::take`]): many at first
//! and fewer towards the end, so that all threads are done at about the same time. The leading
//! thread starts alone. It measures how long workgroups take, and asks for as much help as that
//! seems to be worth. What it measured is kept with the program, and is the first guess the next time.
//!
//! Where a kernel only adds to a small buffer, each thread does so in a table of its own ([`Tally`]).

use super::executor::Executor;
use super::program::CPUProgram;
use super::team::{Invitations, Team};
use crate::backend::Arguments;
use crate::compile::processor::{Frame, Tally};
use crate::error::{Error, Result};
use crate::system::{AlignedMemory, AtomicU64, Lock};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

pub(super) struct Workgroups<'a> {
    program: &'a CPUProgram,
    arguments: &'a Arguments,
    /// How many there are in each direction, and in all.
    count: [u32; 3],
    total: u64,
    /// Threads that can have a part of it.
    threads: u64,
    /// The first workgroup that nobody took.
    next: AtomicU64,
    failure: Mutex<Option<Error>>,
    /// What each thread counts for itself first, and where the buffers for it are.
    tallies: Vec<(Tally, Range<u64>)>,
    /// Whether that is all that is changed with atomic operations, so that none are needed.
    is_alone: bool,
}

impl Workgroups<'_> {
    /// What another thread has to save to be worth calling. One that sleeps
    /// needs some microseconds to come, and afterwards looks for more work
    /// for a while before it sleeps again.
    pub const WORTH: Duration = Duration::from_micros(10);

    /// Runs a dispatch of `count` workgroups.
    pub fn run_all(team: &Team, program: &CPUProgram, arguments: &Arguments, count: [u32; 3]) -> Result<()> {
        let total = count.iter().try_fold(1u64, |product, n| product.checked_mul(*n as u64));
        let total = total.ok_or_else(|| Executor::failed("more than 2^64 workgroups"))?;
        if total == 0 {
            return Ok(());
        }
        let threads = (team.size() as u64).min(total);
        let (next, failure) = (AtomicU64::new(0), Mutex::new(None));
        // (One thread alone gains from these only if it then needs no atomic operations.)
        let mut tallies = program.code.tallies(arguments, total);
        let is_alone = program.code.runs_alone() && program.code.has_all_tallies(&tallies);
        if threads == 1 && !is_alone {
            tallies.clear();
        }
        let work = Workgroups { program, arguments, count, total, threads, next, failure, tallies, is_alone };
        if threads == 1 {
            work.with_frame(|frame| {
                work.run(0..total, frame);
            })?;
        } else {
            // Without memory for one thread, the others do its part.
            team.lead(&|| drop(work.help()), |others| work.lead(others));
        }
        work.failure.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
    }

    /// What the thread of the dispatch does.
    fn lead(&self, others: &Invitations<'_>) {
        let done = self.with_frame(|frame| {
            let mut helpers = 0;
            // Asks for the help that is missing if a workgroup takes `time` nanoseconds, and
            // gives the number of all who work then.
            let mut invite = |time: f64| {
                let wanted = self.helpers_worth(time);
                if wanted > helpers {
                    others.send((wanted - helpers) as usize);
                    helpers = wanted;
                }
                helpers + 1
            };
            let mut threads = invite(*Lock::get(&self.program.group_time));
            let mut part = if threads == self.threads { self.part(threads) } else { 1 };
            let (mut measured, mut time) = (0, 0.0);
            let mut start = Instant::now();
            while let Some(groups) = self.take(part) {
                let size = groups.end - groups.start;
                if !self.run(groups, frame) {
                    return;
                }
                if threads == self.threads && measured > 0 {
                    break;
                }
                // How long they take depends on loops and data, so this goes on until all
                // threads are called.
                let now = Instant::now();
                let last = now - std::mem::replace(&mut start, now);
                (measured, time) = (measured + size, time + last.as_nanos() as f64);
                threads = invite(last.as_nanos() as f64 / size as f64);
                // The clock takes time, too, so it is not asked too often. But the
                // next workgroups may take much longer than those so far, so a
                // part is hardly more than with all threads.
                let most = self.part(threads).min(self.part(self.threads) * 4);
                part = if last * 4 < Self::WORTH { part * 2 } else { part }.min(most);
            }
            if self.run_rest(frame) && measured > 0 {
                *Lock::get(&self.program.group_time) = time / measured as f64;
            }
        });
        if let Err(error) = done {
            Lock::get(&self.failure).get_or_insert(error);
        }
    }

    /// What a helper does.
    fn help(&self) -> Result<()> {
        if self.left() == 0 {
            return Ok(());
        }
        self.with_frame(|frame| {
            self.run_rest(frame);
        })
    }

    /// Takes and runs workgroups until none are left. `false` if one of them failed.
    fn run_rest(&self, frame: Frame) -> bool {
        while let Some(groups) = self.take(self.part(self.threads)) {
            if !self.run(groups, frame) {
                return false;
            }
        }
        true
    }

    fn take(&self, part: u64) -> Option<Range<u64>> {
        let start = self.next.fetch_add(part, Ordering::Relaxed);
        (start < self.total).then(|| start..self.total.min(start.saturating_add(part)))
    }

    /// How many workgroups to take at once if so many threads work.
    fn part(&self, threads: u64) -> u64 {
        let left = self.left();
        let part = (left / (threads * 4)).max(1);
        let together = self.program.code.groups_together() as u64;
        // (Threads that would each get a few, and leave lanes without work, take as long for them as
        // half as many threads whose lanes are full.)
        if part >= together || left >= together * threads / 2 { part.next_multiple_of(together) } else { part }
    }

    /// How many more threads are worth calling for what is left, if a workgroup
    /// takes `time` nanoseconds.
    fn helpers_worth(&self, time: f64) -> u64 {
        let left = self.left();
        // (Casts saturate.)
        let worth = (left as f64 * time / Self::WORTH.as_nanos() as f64) as u64;
        worth.min(left).min(self.threads - 1)
    }

    /// How many workgroups nobody took.
    fn left(&self) -> u64 {
        self.total.saturating_sub(self.next.load(Ordering::Relaxed))
    }

    /// Runs some workgroups with memory from `with_frame`. `false` if one of
    /// them failed, and then nobody takes any more.
    fn run(&self, groups: Range<u64>, frame: Frame) -> bool {
        let [width, height, _] = self.count;
        let mut group = self.position(groups.start);
        let at_once = self.program.code.groups_at_once();
        let mut left = groups.end - groups.start;
        while left > 0 {
            let in_row = left.min(at_once.min(width - group[0]) as u64) as u32;
            let frame = Frame { group, groups: in_row, ..frame };
            let is_done = if self.is_alone {
                // SAFETY: as below, and the thread has tables of its own in place of what it counts in.
                unsafe { self.program.code.run_alone(&frame) };
                true
            } else {
                // SAFETY: the frame was prepared, and the frontend keeps the
                // buffers alive.
                unsafe { self.program.code.run(frame) }
            };
            if !is_done {
                self.next.store(self.total, Ordering::Relaxed);
                let message = "not all invocations of a workgroup came to the same barrier";
                Lock::get(&self.failure).get_or_insert(Executor::failed(message));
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

    /// Where a workgroup is, by its number.
    fn position(&self, number: u64) -> [u32; 3] {
        let (width, height) = (self.count[0] as u64, self.count[1] as u64);
        // (Mostly so, and short dispatches notice the divisions.)
        if number < width {
            return [number as u32, 0, 0];
        }
        let row = number / width;
        [(number % width) as u32, (row % height) as u32, (row / height) as u32]
    }

    /// Calls `f` with memory that is ready for workgroups, if there is any.
    fn with_frame(&self, f: impl FnOnce(Frame)) -> Result<()> {
        let mut arguments = None;
        let mut tables = Vec::new();
        for (tally, buffer) in &self.tallies {
            let table = AlignedMemory::new((buffer.end - buffer.start) as usize)?;
            // SAFETY: the memory was just made for it, and has the alignment of words.
            let words = unsafe { std::slice::from_raw_parts_mut(table.pointer().as_ptr().cast(), table.size() / 4) };
            tally.begin(arguments.get_or_insert_with(|| self.arguments.clone()).bytes_mut(), words);
            tables.push(table);
        }
        let arguments = arguments.as_ref().unwrap_or(self.arguments).as_ptr();
        Scratch::with(self.program, |shared, context| {
            let frame = Frame { arguments, shared, context, group: [0; 3], count: self.count, subgroup: 0, groups: 1 };
            // SAFETY: the frontend made the arguments for this kernel and
            // keeps its buffers alive; the memory has the sizes the program
            // asks for, and was zero when it was new.
            unsafe { self.program.code.prepare(frame) };
            f(frame);
        })?;
        for ((tally, buffer), table) in self.tallies.iter().zip(&tables) {
            // SAFETY: as above, and the kernel is done with it.
            let table = unsafe { std::slice::from_raw_parts(table.pointer().as_ptr().cast(), table.size() / 4) };
            // SAFETY: the table has as many elements as the buffer, which the frontend keeps alive. All
            // threads only add to it, and the kernel cannot reach it in another way.
            unsafe { tally.end(table, buffer.start) };
        }
        Ok(())
    }
}

thread_local! {
    /// What this thread keeps for the next dispatch.
    static SCRATCH: RefCell<Option<AlignedMemory>> = const { RefCell::new(None) };
}

/// Shared memory and contexts for the workgroups that a thread runs.
struct Scratch;

impl Scratch {
    /// Bytes that a thread keeps, at most: one kernel that needs much must not take it from
    /// all others.
    const KEPT: usize = 4 << 20;

    /// Calls `f` with the shared memory and the contexts for a workgroup of this program.
    fn with(program: &CPUProgram, f: impl FnOnce(*mut u8, *mut u8)) -> Result<()> {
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
        if memory.size() <= Self::KEPT {
            let _ = SCRATCH.try_with(|scratch| scratch.replace(Some(memory)));
        }
        Ok(())
    }
}
