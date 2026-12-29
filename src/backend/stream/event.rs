//! Points in streams, and waiting for them.

use super::device::StreamDevice;
use super::driver::StreamDriver;
use crate::error::{Error, Result};
use crate::system::Lock;
use std::ffi::{c_uint, c_void};
use std::ptr::null_mut;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A point in a stream.
pub(super) struct Event {
    device: StreamDevice,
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

    /// Marks what is the end of a stream now. Nobody asks for the event before.
    pub(super) fn record(&self, stream: *mut c_void) -> Result<()> {
        // SAFETY: the event and the stream exist.
        self.device.check(unsafe { (self.device.functions()?.record_event)(self.event, stream) })
    }

    /// An event that marks nothing yet.
    pub(super) fn new(device: StreamDevice) -> Result<Self> {
        const DISABLE_TIMING: c_uint = 2;
        let mut event = null_mut();
        // SAFETY: writes one pointer.
        device.check(unsafe { (device.functions()?.create_event)(&mut event, DISABLE_TIMING) })?;
        Ok(Self { device, event, silent: Mutex::default() })
    }

    /// Lets a stream wait until this is done, before it does what it is given from now on.
    pub(super) fn hold_back(&self, device: StreamDevice, stream: *mut c_void) -> Result<()> {
        let functions = device.functions()?;
        // SAFETY: the event was recorded, and the stream exists.
        device.check(unsafe { (functions.wait_in_stream)(stream, self.event, 0) })
    }

    /// Whether the work before it is over.
    ///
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
    pub(super) fn wait(&self, deadline: Option<Instant>) -> Result<()> {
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
