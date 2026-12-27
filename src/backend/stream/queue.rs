//! Streams, and events in them.

use super::super::{Allocation, Command, GroupCount, QueueObject};
use super::StreamProgram;
use super::driver::{StreamDevice, StreamDriver, StreamFunctions};
use super::memory::{Reclaimer, StreamAllocation};
use crate::buffer::MemoryLocation;
use crate::commands::Fence;
use crate::device::Lock;
use crate::error::{Error, Result};
use std::any::Any;
use std::collections::VecDeque;
use std::ffi::{c_uint, c_void};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// A point in a stream.
pub(super) struct Event {
    pub(super) device: StreamDevice,
    event: *mut c_void,
    /// Since when the driver cannot say whether it is done.
    silent: Mutex<Option<Instant>>,
}

// SAFETY: events can be used from any thread.
unsafe impl Send for Event {}
// SAFETY: as above.
unsafe impl Sync for Event {}

impl Event {
    /// How long a driver may fail to answer before the device counts as lost.
    const PATIENCE: Duration = Duration::from_secs(10);

    fn new(device: StreamDevice) -> Result<Self> {
        const DISABLE_TIMING: c_uint = 2;
        let mut event = null_mut();
        // SAFETY: writes one pointer.
        device.check(unsafe { (device.functions()?.create_event)(&mut event, DISABLE_TIMING) })?;
        Ok(Self { device, event, silent: Mutex::default() })
    }

    /// Only a lost device ends the work with an error. After any other the driver
    /// could not say whether it is over, and what it uses must stay. (Not for
    /// ever: nobody could end the program then.)
    pub(super) fn is_done(&self) -> Result<bool> {
        // SAFETY: the event was recorded.
        let asked = self.device.functions().map(|functions| unsafe { (functions.query_event)(self.event) });
        let asked = match asked {
            Ok(0) => return Ok(true),
            Ok(StreamDriver::NOT_READY) => {
                Lock::get(&self.silent).take();
                return Ok(false);
            }
            Ok(code) => self.device.check(code),
            Err(error) => Err(error),
        };
        let since = *Lock::get(&self.silent).get_or_insert_with(Instant::now);
        match asked {
            Err(error @ Error::DeviceLost { .. }) => Err(error),
            Err(error) if since.elapsed() >= Self::PATIENCE => Err(self.device.lose(error)),
            _ => Ok(false),
        }
    }

    /// Waits until it is done, or gives [`Error::Timeout`] at the deadline.
    ///
    /// The drivers' own functions keep a processor busy all the time, HIP's
    /// even for events that are made to block. This one does so only as long
    /// as falling asleep would take much of the time that short work takes.
    /// Then it sleeps for a part of the time that has passed, so that long work
    /// is noticed late by that part at most.
    fn wait(&self, deadline: Option<Instant>) -> Result<()> {
        const AWAKE: Duration = Duration::from_micros(500);
        const LONGEST: Duration = Duration::from_millis(1);
        let start = Instant::now();
        while !self.is_done()? {
            let now = Instant::now();
            if deadline.is_some_and(|deadline| now >= deadline) {
                return Err(Error::Timeout);
            }
            let passed = now - start;
            if passed < AWAKE {
                std::hint::spin_loop();
            } else {
                std::thread::sleep((passed / 16).min(LONGEST));
            }
        }
        Ok(())
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(functions) = self.device.functions() {
            // SAFETY: nothing else has the event; the driver keeps what is
            // still in a stream.
            unsafe { (functions.destroy_event)(self.event) };
        }
    }
}

#[derive(Default)]
pub(super) struct StreamState {
    last: u64,
    /// Those that are not known to be done.
    running: VecDeque<(u64, Arc<Event>)>,
}

pub(super) struct StreamQueue {
    pub(super) device: StreamDevice,
    pub(super) reclaimer: Arc<Reclaimer>,
    pub(super) stream: *mut c_void,
    /// Held while commands are given to the driver, so that those of two
    /// submissions do not mix. With an indirect dispatch among them that
    /// lasts, and nobody who only asks for progress may wait for it.
    ///
    /// Has the place where the sizes of such dispatches are read, once there
    /// is one.
    pub(super) turn: Mutex<Option<StreamAllocation>>,
    pub(super) state: Mutex<StreamState>,
}

// SAFETY: streams can be used from any thread.
unsafe impl Send for StreamQueue {}
// SAFETY: as above.
unsafe impl Sync for StreamQueue {}

impl StreamQueue {
    /// The event at the end of a submission, unless it is known to be done.
    fn event(&self, submission: u64) -> Option<Arc<Event>> {
        let state = Lock::get(&self.state);
        state.running.iter().find(|(number, _)| *number == submission).map(|(_, event)| event.clone())
    }

    fn finish(&self, submission: u64) {
        let mut state = Lock::get(&self.state);
        while state.running.pop_front_if(|(number, _)| *number <= submission).is_some() {}
    }

    fn mark(&self) -> Result<Event> {
        let event = Event::new(self.device)?;
        // SAFETY: the event and the stream exist.
        self.device.check(unsafe { (self.device.functions()?.record_event)(event.event, self.stream) })?;
        Ok(event)
    }

    /// The numbers of an indirect dispatch, once everything before is done:
    /// these drivers take them from the host only.
    fn read_groups(
        &self,
        room: &mut Option<StreamAllocation>,
        memory: &Arc<dyn Allocation>,
        offset: u64,
    ) -> Result<[u32; 3]> {
        let host = match room {
            Some(host) => host,
            none => none.insert(StreamAllocation::new(&self.reclaimer, 12, MemoryLocation::HostRead)?),
        };
        let host = host.mapped.ok_or_else(|| self.device.driver.failed("host memory is not mapped"))?;
        // SAFETY: the memory has room for the three numbers, and the frontend
        // checked that they exist. One thread submits at a time, and when this
        // returns the copy is done, or the driver has given up.
        unsafe {
            self.device.copy(host.as_ptr() as u64, memory.address() + offset, 12, self.stream)?;
            self.mark()?.wait(None)?;
            Ok(std::ptr::read(host.as_ptr().cast()))
        }
    }

    /// `functions` are those of this device, and `words` memory for arguments.
    fn run(
        &self,
        functions: &StreamFunctions,
        command: &Command,
        room: &mut Option<StreamAllocation>,
        words: &mut Vec<u128>,
    ) -> Result<()> {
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
                    GroupCount::Indirect(memory, offset) => self.read_groups(room, memory, *offset)?,
                };
                if [x, y, z].contains(&0) {
                    return Ok(());
                }
                // The driver reads the block as the one parameter of the
                // kernel, which has the alignment of 16 bytes.
                words.clear();
                words.resize(arguments.len().div_ceil(16), 0);
                bytemuck::cast_slice_mut::<u128, u8>(words)[..arguments.len()].copy_from_slice(arguments);
                let mut parameters = [words.as_ptr().cast_mut().cast::<c_void>()];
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
        for fence in waits {
            match fence.queue.as_any().downcast_ref::<Self>() {
                // Events mean nothing to the driver of another vendor.
                Some(other) if std::ptr::eq(other.device.driver, self.device.driver) => {
                    if let Some(event) = other.event(fence.submission) {
                        let functions = self.device.functions()?;
                        // SAFETY: the event was recorded.
                        self.device.check(unsafe { (functions.wait_in_stream)(self.stream, event.event, 0) })?;
                    }
                }
                // (If it failed, those who read what it wrote get to know.)
                _ => drop(fence.wait()),
            }
        }
        let mut room = Lock::get(&self.turn);
        let _open = self.reclaimer.yard.gate.read().unwrap_or_else(PoisonError::into_inner);
        let mut words = Vec::new();
        let result = self.device.functions().and_then(|functions| {
            commands.iter().try_for_each(|command| self.run(functions, command, &mut room, &mut words))?;
            self.mark()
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
        Lock::get(&self.reclaimer.yard.ends).insert(self.stream as usize, event.clone());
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
        // Events mean nothing to the driver of another vendor.
        other.as_any().downcast_ref::<Self>().is_some_and(|other| std::ptr::eq(other.device.driver, self.device.driver))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for StreamQueue {
    fn drop(&mut self) {
        // HIP looks at the stream of an event that it is asked about, so none may outlive it.
        Lock::get(&self.state).running.clear();
        Lock::get(&self.reclaimer.yard.ends).remove(&(self.stream as usize));
        if let Ok(functions) = self.device.functions() {
            // SAFETY: the frontend waited for the work of the queue.
            unsafe { (functions.destroy_stream)(self.stream) };
        }
    }
}
