//! Failures of work on the device reach the program.

mod common;

use common::Devices;
use mibri::backend::{Allocation, Backend, Backends, Command, Program, QueueObject};
use mibri::ir::{Kernel, Target};
use mibri::prelude::*;
use mibri::{DeviceInfo, DeviceOptions, Error, Fence, MemoryLocation, QueueKind, Result};
use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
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

/// A backend with little memory, which starts one workgroup at a time.
struct Small {
    backend: Arc<dyn Backend>,
    target: Target,
    left: Arc<AtomicU64>,
}

struct SmallAllocation {
    memory: Arc<dyn Allocation>,
    size: u64,
    left: Arc<AtomicU64>,
}

impl Small {
    fn device(device: &Device, memory: u64) -> Device {
        let options = DeviceOptions::default();
        let backend = Backends::open(device.info(), &options, true).unwrap();
        let target = Target { max_groups: [1; 3], ..backend.target().clone() };
        let small = Self { backend, target, left: Arc::new(AtomicU64::new(memory)) };
        // SAFETY: it does what Mibri's own backend does, or less.
        unsafe { Device::from_backend(Arc::new(small), &options) }.unwrap()
    }
}

impl Backend for Small {
    fn info(&self) -> &DeviceInfo {
        self.backend.info()
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        let taken = self.left.try_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(size));
        taken.map_err(|_| Error::OutOfMemory { bytes: size })?;
        let memory = self.backend.allocate(size, location)?;
        Ok(Arc::new(SmallAllocation { memory, size, left: self.left.clone() }))
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        self.backend.compile(kernel)
    }

    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        self.backend.queue(kind)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Allocation for SmallAllocation {
    fn address(&self) -> u64 {
        self.memory.address()
    }

    fn size(&self) -> u64 {
        self.memory.size()
    }

    fn mapped(&self) -> Option<NonNull<u8>> {
        self.memory.mapped()
    }

    fn location(&self) -> MemoryLocation {
        self.memory.location()
    }

    fn as_any(&self) -> &dyn Any {
        self.memory.as_any()
    }
}

impl Drop for SmallAllocation {
    fn drop(&mut self) {
        self.left.fetch_add(self.size, Ordering::SeqCst);
    }
}

/// What Mibri only keeps for later does not take the room of what is needed now.
#[test]
fn memory_of_finished_work_is_there_for_new_buffers() {
    const MEMORY: usize = 4 << 20;
    Devices::each(|device| {
        let device = Small::device(device, MEMORY as u64);
        let small = device.buffer::<u32>(1024).unwrap();
        let mut commands = device.commands();
        commands.write(&small, &[7; 1024]).unwrap();
        let fence = commands.submit().unwrap();
        fence.wait().unwrap();
        assert_eq!(small.read().unwrap(), [7; 1024]);
        drop(small);
        let large = device.buffer::<u8>(MEMORY).unwrap();
        assert!(matches!(device.buffer::<u8>(1), Err(Error::OutOfMemory { bytes: 1 })));
        drop(large);
        device.buffer::<u8>(MEMORY).unwrap();
    });
}

/// A dispatch is divided into as many parts as the device needs, and one that
/// would take all memory of the host for its parts is refused.
#[test]
fn dispatches_have_a_sensible_number_of_parts() {
    Devices::each(|device| {
        let device = Small::device(device, 4 << 20);
        let out = device.buffer::<u32>(1000).unwrap();
        out.write(&[0; 1000]).unwrap();
        device.run(ones(&out), 1000).unwrap();
        assert_eq!(out.read().unwrap(), [1; 1000]);
        let refused = device.commands().dispatch(ones(&out), Dispatch::Groups([1 << 20; 3])).map(|_| ());
        assert!(matches!(refused, Err(Error::Invalid(_))));
    });
}

#[kernel]
fn many_groups(size: &mut [u32]) {
    size[0] = 1000;
    size[1] = 1;
    size[2] = 1;
}

/// The device itself never asks for more than it can start.
#[test]
fn indirect_dispatches_keep_to_the_limits() {
    Devices::each(|device| {
        let device = Small::device(device, 4 << 20);
        let (size, out) = (device.buffer::<u32>(3).unwrap(), device.buffer::<u32>(1000).unwrap());
        let mut commands = device.commands();
        commands.fill(&out, 0).unwrap();
        commands.dispatch(many_groups(&size), 1).unwrap();
        commands.dispatch(ones(&out), Dispatch::Indirect(size)).unwrap();
        commands.submit().unwrap();
        // One workgroup is all that this device starts at once.
        let started: u32 = out.read().unwrap().iter().sum();
        assert_eq!(started, 64);
    });
}

/// Memory that Mibri would like to be larger, to use it again, can be as small
/// as is needed.
#[test]
fn uploads_need_no_more_memory_than_they_have_bytes() {
    const LENGTH: usize = 5 << 18;
    Devices::each(|device| {
        let device = Small::device(device, 2 * LENGTH as u64 + 1024);
        let buffer = device.buffer::<u8>(LENGTH).unwrap();
        let mut commands = device.commands();
        commands.write(&buffer, &vec![3; LENGTH]).unwrap();
        commands.submit().unwrap().wait().unwrap();
        // What reading takes may be the memory of the upload.
        assert!(buffer.read().unwrap() == vec![3; LENGTH]);
    });
}
