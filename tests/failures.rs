//! Failures of work on the device reach the program.

mod common;

use common::Devices;
use mibri::backend::{Allocation, Backend, Backends, Command, Program, QueueObject};
use mibri::ir::{Kernel, Target};
use mibri::prelude::*;
use mibri::{DeviceInfo, DeviceOptions, Error, Fence, MemoryLocation, QueueKind, Result};
use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

/// A backend that says its first submission failed.
struct Faulty(Arc<dyn Backend>);

struct FaultyQueue(Arc<dyn QueueObject>);

impl FaultyQueue {
    fn check(submission: u64) -> Result<()> {
        if submission == 1 { Err(Error::Invalid("made to fail".to_owned())) } else { Ok(()) }
    }
}

impl Backend for Faulty {
    fn info(&self) -> &DeviceInfo {
        self.0.info()
    }

    fn target(&self) -> &Target {
        self.0.target()
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        self.0.allocate(size, location)
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        self.0.compile(kernel)
    }

    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        Ok(Arc::new(FaultyQueue(self.0.queue(kind)?)))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl QueueObject for FaultyQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        // SAFETY: passed on to the caller.
        unsafe { self.0.submit(commands, waits) }
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        let done = self.0.is_done(submission)?;
        if done { Self::check(submission).map(|()| true) } else { Ok(false) }
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        self.0.wait(submission, timeout)?;
        Self::check(submission)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[kernel]
fn ones(out: &mut [u32]) {
    out[Global::id().x] = 1;
}

/// Later work that succeeds hides nothing, and what failed is reported once.
#[test]
fn waiting_reports_failures_of_earlier_work() {
    Devices::each(|device| {
        let options = DeviceOptions::default();
        let backend = Backends::open(device.info(), &options, true).unwrap();
        // SAFETY: it does what Mibri's own backend does.
        let device = unsafe { Device::from_backend(Arc::new(Faulty(backend)), &options) }.unwrap();
        let out = device.buffer_in::<u32>(8, MemoryLocation::HostRead).unwrap();
        let failed = device.run(ones(&out), 8).unwrap();
        device.run(ones(&out), 8).unwrap().wait().unwrap();
        assert!(device.wait().is_err());
        assert!(failed.wait().is_err());
        assert_eq!(out.read().unwrap(), [1; 8]);
    });
}
