//! Queues, each of which is a stream of the driver. It runs in order, so barriers need nothing.

use super::device::StreamDevice;
use super::driver::StreamFunctions;
use super::event::Event;
use super::memory::StreamAllocation;
use super::program::StreamProgram;
use super::reclaimer::Reclaimer;
use crate::backend::{Allocation, Command, GroupCount, QueueObject};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::error::Result;
use crate::system::Lock;
use std::any::Any;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(super) struct StreamQueue {
    device: StreamDevice,
    reclaimer: Arc<Reclaimer>,
    stream: *mut c_void,
    /// Held while commands are given to the driver, so that those of two
    /// submissions do not mix. With an indirect dispatch among them that
    /// lasts, and nobody who only asks for progress may wait for it.
    ///
    /// Has the place where the sizes of such dispatches are read, once there
    /// is one.
    turn: Mutex<Option<StreamAllocation>>,
    state: Mutex<StreamState>,
}

// SAFETY: streams can be used from any thread.
unsafe impl Send for StreamQueue {}
// SAFETY: as above.
unsafe impl Sync for StreamQueue {}

impl StreamQueue {
    pub(super) fn new(device: StreamDevice, reclaimer: &Arc<Reclaimer>) -> Result<Self> {
        let functions = device.functions()?;
        let mut stream = null_mut();
        // SAFETY: writes one pointer.
        device.check(unsafe { (functions.create_stream)(&mut stream, 0) })?;
        Ok(Self { device, reclaimer: reclaimer.clone(), stream, turn: Mutex::default(), state: Mutex::default() })
    }

    /// The event at the end of a submission, unless it is known to be done.
    fn event(&self, submission: u64) -> Option<Arc<Event>> {
        let state = Lock::get(&self.state);
        // (The numbers have no gaps.)
        let (first, _) = state.running.front()?;
        let index = usize::try_from(submission.checked_sub(*first)?).ok()?;
        state.running.get(index).map(|(_, event)| event.clone())
    }

    fn finish(&self, submission: u64) {
        let mut state = Lock::get(&self.state);
        while state.running.pop_front_if(|(number, _)| *number <= submission).is_some() {}
    }

    /// Whether events of the other queue mean something here: not to the driver of another vendor.
    fn has_same_driver(&self, other: &Self) -> bool {
        std::ptr::eq(other.device.driver, self.device.driver)
    }

    /// Lets what comes now wait for a fence.
    fn follow(&self, fence: &Fence) -> Result<()> {
        match fence.queue.as_any().downcast_ref::<Self>() {
            Some(other) if self.has_same_driver(other) => match other.event(fence.submission) {
                Some(event) => event.hold_back(self.device, self.stream),
                None => Ok(()),
            },
            // (If it failed, those who read what it wrote get to know.)
            _ => {
                drop(fence.wait());
                Ok(())
            }
        }
    }

    /// The numbers of an indirect dispatch, once everything before is done:
    /// these drivers take them from the host only.
    fn read_groups(
        &self,
        counts: &mut Option<StreamAllocation>,
        memory: &Arc<dyn Allocation>,
        offset: u64,
    ) -> Result<[u32; 3]> {
        let host = match counts {
            Some(host) => host,
            none => none.insert(StreamAllocation::new(&self.reclaimer, 12, MemoryLocation::HostRead)?),
        };
        let host = host.mapped().ok_or_else(|| self.device.driver.failed("host memory is not mapped"))?;
        // SAFETY: the memory has room for the three numbers, and the frontend
        // checked that they exist. One thread submits at a time, and when this
        // returns the copy is done, or the driver has given up.
        unsafe {
            let event = Event::new(self.device)?;
            self.device.copy(host.as_ptr() as u64, memory.address() + offset, 12, self.stream)?;
            event.record(self.stream)?;
            event.wait(None)?;
            Ok(std::ptr::read(host.as_ptr().cast()))
        }
    }

    fn run(&self, functions: &StreamFunctions, command: &Command, counts: &mut Option<StreamAllocation>) -> Result<()> {
        let failed = |message: &str| self.device.driver.failed(message);
        match command {
            // A stream does one thing after the other.
            Command::Barrier => Ok(()),
            Command::Dispatch { program, arguments, workgroup, groups, .. } => {
                let Some(program) = program.as_any().downcast_ref::<StreamProgram>() else {
                    return Err(failed("a program of another backend"));
                };
                let [x, y, z] = match groups {
                    GroupCount::Direct(groups) => *groups,
                    GroupCount::Indirect(memory, offset) => self.read_groups(counts, memory, *offset)?,
                };
                if [x, y, z].contains(&0) {
                    return Ok(());
                }
                // One aligned argument, borrowed while the driver copies it.
                let mut parameters = [arguments.as_ptr().cast_mut().cast::<c_void>()];
                let [width, height, depth] = *workgroup;
                // SAFETY: the block has the size the kernel was built for,
                // which the frontend checked. The driver copies it.
                self.device.check(unsafe {
                    (functions.launch)(
                        program.function,
                        x,
                        y,
                        z,
                        width,
                        height,
                        depth,
                        0,
                        self.stream,
                        parameters.as_mut_ptr(),
                        null_mut(),
                    )
                })
            }
            Command::Copy { from, to, size } => {
                // SAFETY: the frontend checked the ranges and keeps the memory.
                unsafe { self.device.copy(to.0.address() + to.1, from.0.address() + from.1, *size, self.stream) }
            }
            Command::Fill { memory, offset, size, value } => {
                let (start, count) = (memory.address() + offset, (size / 4) as usize);
                // SAFETY: as above.
                self.device.check(unsafe { (functions.fill)(start, *value, count, self.stream) })
            }
            Command::CopyToTexture { .. } | Command::CopyFromTexture { .. } | Command::Render(_) => {
                Err(failed("textures are plain memory here"))
            }
        }
    }
}

impl QueueObject for StreamQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        waits.iter().try_for_each(|fence| self.follow(fence))?;
        let mut counts = Lock::get(&self.turn);
        let _submitting = self.reclaimer.submitting();
        let result = self.device.functions().and_then(|functions| {
            // Before the first command: without an event nobody could tell that the work was done.
            let event = Event::new(self.device)?;
            Command::for_each_merged(&commands, |command| self.run(functions, command, &mut counts))?;
            event.record(self.stream)?;
            Ok(event)
        });
        let event = match result {
            Ok(event) => Arc::new(event),
            Err(error) => {
                // What did start uses resources that are freed after this. If
                // waiting fails, too, the driver has given up on the device.
                if let Ok(functions) = self.device.functions() {
                    // SAFETY: the stream exists.
                    unsafe { (functions.finish_stream)(self.stream) };
                }
                return Err(error);
            }
        };
        self.reclaimer.note_work(self.stream, event.clone());
        // Before the turn ends, so that the numbers have the order of the work.
        let mut state = Lock::get(&self.state);
        state.last += 1;
        let submission = state.last;
        state.running.push_back((submission, event));
        Ok(submission)
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        let Some(event) = self.event(submission) else { return Ok(true) };
        let done = event.is_done()?;
        if done {
            self.finish(submission);
        }
        Ok(done)
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        let Some(event) = self.event(submission) else { return Ok(()) };
        event.wait(timeout.and_then(|timeout| Instant::now().checked_add(timeout)))?;
        self.finish(submission);
        Ok(())
    }

    fn can_follow(&self, other: &dyn QueueObject) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| self.has_same_driver(other))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamQueue {
    fn drop(&mut self) {
        // HIP looks at the stream of an event that it is asked about, so none may outlive it.
        Lock::get(&self.state).running.clear();
        self.reclaimer.forget_stream(self.stream);
        if let Ok(functions) = self.device.functions() {
            // SAFETY: the frontend waited for the work of the queue.
            unsafe { (functions.destroy_stream)(self.stream) };
        }
    }
}

/// The submissions of a queue.
#[derive(Default)]
struct StreamState {
    last: u64,
    /// Those that are not known to be done.
    running: VecDeque<(u64, Arc<Event>)>,
}
