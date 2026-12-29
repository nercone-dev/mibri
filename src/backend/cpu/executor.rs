//! What each command does, on the threads of the device.

use super::program::CPUProgram;
use super::team::Team;
use super::workgroups::Workgroups;
use crate::backend::{Allocation, Command, GroupCount};
use crate::device::BackendKind;
use crate::error::{Error, Result};
use crate::system::{HostMemory, Lock};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

/// Runs commands one after the other. The threads share the work of a large one, or a run of small ones.
pub(super) struct Executor<'a> {
    pub team: &'a Team,
}

impl Executor<'_> {
    /// Bytes from which on copies and fills are shared between threads.
    const PARALLEL: usize = 4 << 20;

    pub fn run(&self, mut commands: &[Command]) -> Result<()> {
        while let Some((first, rest)) = commands.split_first() {
            // (A barrier always ends a run of them.)
            let single_groups = if self.team.size() > 1 {
                commands.iter().take_while(|command| Self::is_single_group(command)).count()
            } else {
                0
            };
            if single_groups > 1 {
                self.run_single_groups(&commands[..single_groups])?;
                commands = &commands[single_groups..];
            } else if let Some((merged, count)) = first.merged(rest) {
                self.run_one(&merged)?;
                commands = &rest[count..];
            } else {
                self.run_one(first)?;
                commands = rest;
            }
        }
        Ok(())
    }

    pub fn failed(message: &str) -> Error {
        Error::Driver { backend: BackendKind::CPU, message: message.to_owned() }
    }

    /// Whether this is a dispatch of one workgroup, which has nothing to share.
    fn is_single_group(command: &Command) -> bool {
        matches!(command, Command::Dispatch { groups: GroupCount::Direct([1, 1, 1]), .. })
    }

    /// Runs dispatches of one workgroup each, which do not depend on each other.
    fn run_single_groups(&self, commands: &[Command]) -> Result<()> {
        /// So many are measured before others are asked for help.
        const SAMPLE: usize = 4;
        let run = |part: &[Command]| part.iter().try_for_each(|command| self.run_one(command));
        if commands.len() <= SAMPLE {
            return run(commands);
        }
        let (sample, rest) = commands.split_at(SAMPLE);
        let start = Instant::now();
        run(sample)?;
        let estimate = start.elapsed().as_nanos() * rest.len() as u128 / SAMPLE as u128;
        let most = (self.team.size() - 1).min(rest.len() - 1);
        let helpers = (estimate / Workgroups::WORTH.as_nanos()).min(most as u128) as usize;
        let part = rest.len().div_ceil((helpers + 1) * 4);
        self.share(rest.len(), part, helpers, &|range| run(&rest[range]))
    }

    fn run_one(&self, command: &Command) -> Result<()> {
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
                Workgroups::run_all(self.team, program, arguments, groups)
            }
            Command::Copy { from, to, size } => {
                let (from, to) = (from.0.address() + from.1, to.0.address() + to.1);
                self.share_bytes(*size, &|bytes| {
                    let start = bytes.start as u64;
                    // SAFETY: the frontend checked that both ranges exist and
                    // do not overlap.
                    unsafe { HostMemory::copy((from + start) as *const u8, (to + start) as *mut u8, bytes.len()) };
                    Ok(())
                })
            }
            Command::Fill { memory, offset, size, value } => self.fill(memory, *offset, *size, *value),
            Command::CopyToTexture { .. } | Command::CopyFromTexture { .. } | Command::Render(_) => {
                Err(Self::failed("textures are plain memory here"))
            }
        }
    }

    fn fill(&self, memory: &Arc<dyn Allocation>, offset: u64, size: u64, value: u32) -> Result<()> {
        let to = memory.address() + offset;
        self.share_bytes(size, &|bytes| {
            let start = (to + bytes.start as u64) as *mut u32;
            // SAFETY: the frontend checked that the range exists and is made of whole
            // aligned words, and each thread has a part of its own.
            unsafe { std::slice::from_raw_parts_mut(start, bytes.len() / 4) }.fill(value);
            Ok(())
        })
    }

    /// Calls `run` for all of so many bytes, in parts of whole pages if they are many.
    fn share_bytes(&self, size: u64, run: &(dyn Fn(Range<usize>) -> Result<()> + Sync)) -> Result<()> {
        let size = size as usize;
        if size < Self::PARALLEL {
            return run(0..size);
        }
        let part = size.div_ceil(self.team.size()).next_multiple_of(4096);
        self.share(size, part, size.div_ceil(part) - 1, run)
    }

    /// Calls `run` for all of `0..size` in parts, on this thread and on as many others as come.
    /// The first error ends it.
    fn share(
        &self,
        size: usize,
        part: usize,
        helpers: usize,
        run: &(dyn Fn(Range<usize>) -> Result<()> + Sync),
    ) -> Result<()> {
        if helpers == 0 {
            return run(0..size);
        }
        let next = AtomicUsize::new(0);
        let failure = Mutex::new(None);
        let work = || {
            loop {
                let start = next.fetch_add(part, Ordering::Relaxed);
                if start >= size {
                    return;
                }
                if let Err(error) = run(start..start + part.min(size - start)) {
                    next.store(size, Ordering::Relaxed);
                    Lock::get(&failure).get_or_insert(error);
                    return;
                }
            }
        };
        self.team.lead(&work, |others| {
            others.send(helpers);
            work();
        });
        failure.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
    }
}
