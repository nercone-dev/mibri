//! Failures of work on the device reach the program.

mod common;

use common::Devices;
use mibri::algorithm::{MatMul, Operation, Scan, Sort};
use mibri::backend::{Allocation, Backend, Backends, Command, Program, QueueObject, TextureObject};
use mibri::ir::{Kernel, Target};
use mibri::prelude::*;
use mibri::{DeviceInfo, DeviceOptions, Error, Fence, MemoryLocation, MemoryStatus, QueueKind, Result};
use std::any::Any;
use std::collections::HashSet;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A backend that says that submissions failed.
struct Faulty {
    backend: Arc<dyn Backend>,
    /// Whether the next submission will.
    fails: Arc<AtomicBool>,
}

struct FaultyQueue {
    queue: Arc<dyn QueueObject>,
    fails: Arc<AtomicBool>,
    failed: Mutex<HashSet<u64>>,
}

impl Faulty {
    /// A device, and what makes its next submission fail.
    fn device(device: &Device) -> (Device, impl Fn()) {
        let options = DeviceOptions::default();
        let backend = Backends::open(device.info(), &options, true).unwrap();
        let fails = Arc::new(AtomicBool::new(false));
        let faulty = Self { backend, fails: fails.clone() };
        // SAFETY: it does what Mibri's own backend does.
        let device = unsafe { Device::from_backend(Arc::new(faulty), &options) }.unwrap();
        (device, move || fails.store(true, Ordering::SeqCst))
    }
}

impl FaultyQueue {
    fn check(&self, submission: u64) -> Result<()> {
        if self.failed.lock().unwrap().contains(&submission) {
            return Err(Error::Invalid("made to fail".to_owned()));
        }
        Ok(())
    }
}

impl Backend for Faulty {
    fn info(&self) -> &DeviceInfo {
        self.backend.info()
    }

    fn target(&self) -> &Target {
        self.backend.target()
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        self.backend.allocate(size, location)
    }

    fn compile(&self, kernel: &Kernel) -> Result<Arc<dyn Program>> {
        self.backend.compile(kernel)
    }

    fn queue(&self, kind: QueueKind) -> Result<Arc<dyn QueueObject>> {
        let (queue, fails) = (self.backend.queue(kind)?, self.fails.clone());
        Ok(Arc::new(FaultyQueue { queue, fails, failed: Mutex::default() }))
    }

    fn texture(&self, descriptor: &TextureDescriptor) -> Result<Arc<dyn TextureObject>> {
        self.backend.texture(descriptor)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl QueueObject for FaultyQueue {
    unsafe fn submit(&self, commands: Arc<Vec<Command>>, waits: &[Fence]) -> Result<u64> {
        let mut failed = self.failed.lock().unwrap();
        // SAFETY: passed on to the caller.
        let submission = unsafe { self.queue.submit(commands, waits) }?;
        if self.fails.swap(false, Ordering::SeqCst) {
            failed.insert(submission);
        }
        Ok(submission)
    }

    fn is_done(&self, submission: u64) -> Result<bool> {
        let done = self.queue.is_done(submission)?;
        if done { self.check(submission).map(|()| true) } else { Ok(false) }
    }

    fn wait(&self, submission: u64, timeout: Option<Duration>) -> Result<()> {
        self.queue.wait(submission, timeout)?;
        self.check(submission)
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
        let (device, fail) = Faulty::device(device);
        let out = device.buffer_in::<u32>(8, MemoryLocation::HostRead).unwrap();
        fail();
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
    info: DeviceInfo,
    target: Target,
    left: Arc<AtomicUsize>,
}

struct SmallAllocation {
    memory: Arc<dyn Allocation>,
    size: u64,
    left: Arc<AtomicUsize>,
}

impl Small {
    fn device(device: &Device, memory: u64) -> Device {
        let options = DeviceOptions::default();
        let backend = Backends::open(device.info(), &options, true).unwrap();
        let target = Target { max_groups: [1; 3], ..backend.target().clone() };
        // The least that Vulkan lets a device have.
        let info = DeviceInfo { max_shared_memory: 16384, ..backend.info().clone() };
        let small = Self { backend, info, target, left: Arc::new(AtomicUsize::new(memory as usize)) };
        // SAFETY: it does what Mibri's own backend does, or less.
        unsafe { Device::from_backend(Arc::new(small), &options) }.unwrap()
    }
}

impl Backend for Small {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn memory(&self) -> Result<MemoryStatus> {
        Ok(MemoryStatus { total: self.info.memory, available: self.left.load(Ordering::SeqCst) as u64 })
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        let taken = self.left.try_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(size as usize));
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
        self.left.fetch_add(self.size as usize, Ordering::SeqCst);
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

/// Whoever reads what failed work should have written gets the error, also
/// after others have read something else.
#[test]
fn failures_are_not_lost_to_other_readers() {
    Devices::each(|device| {
        let (device, fail) = Faulty::device(device);
        let [broken, copy, other] = [(); 3].map(|()| device.buffer_in::<u32>(16, MemoryLocation::HostRead).unwrap());
        fail();
        let failed = device.run(ones(&broken.slice(..8)), 8).unwrap();
        device.run(ones(&other), 16).unwrap();
        let mut commands = device.commands();
        commands.copy(&broken.slice(4..12), &copy.slice(..8)).unwrap();
        commands.submit().unwrap();

        assert_eq!(other.read().unwrap(), [1; 16]);
        assert!(broken.slice(8..).read().is_ok() && copy.slice(8..).read().is_ok(), "nobody lost these");
        assert!(broken.slice(..1).read().is_err());
        assert!(broken.read().is_err(), "the rest of it is still lost");
        assert!(copy.read().is_err(), "a copy of what is lost");
        assert!(broken.read().is_ok() && copy.read().is_ok(), "everyone was told");
        assert!(failed.wait().is_err());
    });
}

/// What was written anew is fine, however that was done.
#[test]
fn failures_end_with_new_contents() {
    const LARGE: usize = 3 << 20;
    Devices::each(|device| {
        let (device, fail) = Faulty::device(device);
        let buffer = device.buffer::<u32>(LARGE).unwrap();
        let lose = || {
            fail();
            let mut commands = device.commands();
            commands.fill(&buffer, 1).unwrap();
            commands.submit().unwrap()
        };
        let data = vec![7; LARGE];

        // In two halves.
        lose();
        let mut commands = device.commands();
        commands.write(&buffer.slice(LARGE / 2..), &data[LARGE / 2..]).unwrap();
        commands.write(&buffer, &data[..LARGE / 2]).unwrap();
        commands.submit().unwrap();
        assert!(buffer.read().unwrap() == data);

        // In pieces, perhaps while the device is still busy.
        lose();
        buffer.write(&data).unwrap();
        assert!(buffer.read().unwrap() == data);

        // By the host itself where it can, after the failure was seen.
        assert!(lose().wait().is_err());
        buffer.write(&data).unwrap();
        assert!(buffer.read().unwrap() == data);

        // Half of it is not all of it.
        lose();
        buffer.write(&data[..LARGE / 2]).unwrap();
        assert!(buffer.slice(..LARGE / 2).read().unwrap() == data[..LARGE / 2]);
        assert!(buffer.read().is_err());
    });
}

/// Work that waits for some that fails, only for the order, does not fail.
#[test]
fn failures_do_not_spread_along_fences() {
    Devices::each(|device| {
        let (device, fail) = Faulty::device(device);
        let queue = device.queue(QueueKind::Compute).unwrap();
        let [broken, whole] = [(); 2].map(|()| device.buffer::<u32>(8).unwrap());
        fail();
        let failed = device.run(ones(&broken), 8).unwrap();
        let mut commands = queue.commands();
        commands.wait_for(&failed).dispatch(ones(&whole), 8).unwrap();
        commands.submit().unwrap().wait().unwrap();
        assert_eq!(whole.read().unwrap(), [1; 8]);
        assert!(failed.wait().is_err());
        assert!(broken.read().is_err());
    });
}

/// Queues are looked at in any order, but the order of their work counts.
#[test]
fn failures_have_a_place_in_the_order_of_work() {
    Devices::each(|device| {
        let (device, fail) = Faulty::device(device);
        let queue = device.queue(QueueKind::Compute).unwrap();
        let [a, b, c] = [(); 3].map(|()| device.buffer::<u32>(16).unwrap());
        fail();
        let mut commands = queue.commands();
        commands.fill(&a, 1).unwrap().fill(&c, 1).unwrap();
        assert!(commands.submit().unwrap().wait().is_err());
        let mut commands = device.commands();
        commands.copy(&a, &b).unwrap().fill(&c, 2).unwrap();
        commands.submit().unwrap();
        assert!(b.read().is_err());
        assert_eq!(c.read().unwrap(), [2; 16]);
    });
}

/// Levels of textures are lost and written one by one, and parts are not all.
#[test]
fn textures_remember_what_was_not_written() {
    Devices::each(|device| {
        let (device, fail) = Faulty::device(device);
        let texture = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 16, 16).levels(2)).unwrap();
        let part = TextureRegion::new(3, 3, 5, 5);
        let lose = |level: u32| {
            fail();
            let mut commands = device.commands();
            commands.write_texture(&texture, level, &vec![1; 256 >> (2 * level)]).unwrap();
            commands.submit().unwrap();
        };
        lose(0);
        assert!(texture.read_region(part).is_err());
        assert!(texture.read(0).is_ok(), "who reads it was told");

        lose(0);
        texture.write(1, &[2; 64]).unwrap();
        texture.write_region(TextureRegion::new(0, 0, 1, 1), &[3]).unwrap();
        assert_eq!(texture.read(1).unwrap(), [2; 64]);
        assert!(texture.read(0).is_err());

        lose(0);
        texture.write(0, &[4; 256]).unwrap();
        assert_eq!(texture.read(0).unwrap(), [4; 256]);
        assert_eq!(texture.read_region(part).unwrap(), [4; 25]);
    });
}

#[kernel]
fn plus(#[constant] amount: u32, out: &mut [u32]) {
    out[Global::id().x] += amount;
}

/// Kernels that were let go are compiled again.
#[test]
fn few_kernels_are_enough() {
    Devices::each(|device| {
        // HIP takes long for each.
        let count = if device.info().backend == BackendKind::HIP { 3 } else { 12 };
        let device = Device::open(device.info(), DeviceOptions { kept_programs: 2, ..DeviceOptions::default() });
        let device = device.unwrap();
        let out = device.buffer_from(&[0u32; 4]).unwrap();
        for _ in 0..2 {
            for amount in 0..count {
                device.run(plus(amount, &out), 4).unwrap();
            }
        }
        assert_eq!(out.read().unwrap(), [count * (count - 1); 4]);
    });
}

/// Products, sums and sorts fit into what a workgroup can share, however little
/// that is.
#[test]
fn algorithms_share_no_more_memory_than_there_is() {
    Devices::each(|device| {
        let device = Small::device(device, 256 << 20);
        for size in [1u32, 33, 200] {
            let length = (size * size) as usize;
            let a: Vec<f32> = (0..length).map(|i| (i % 7) as f32 - 3.0).collect();
            let b: Vec<f32> = (0..length).map(|i| (i % 5) as f32 - 2.0).collect();
            let (x, y) = (device.buffer_from(&a).unwrap(), device.buffer_from(&b).unwrap());
            let product = device.buffer::<f32>(length).unwrap();
            let keys: Vec<u32> = (0..length as u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
            let (sorted, sums) = (device.buffer_from(&keys).unwrap(), device.buffer::<u32>(length).unwrap());
            let mut commands = device.commands();
            MatMul::new(size, size, size).record(&mut commands, &x, &y, &product).unwrap();
            Sort::ascending().record(&mut commands, &sorted).unwrap();
            Scan::inclusive(Operation::Sum).record(&mut commands, &x.cast::<u32>().unwrap(), &sums).unwrap();
            commands.submit().unwrap();
            let expected = |i: usize| -> f32 {
                let (row, column) = (i / size as usize, i % size as usize);
                (0..size as usize).map(|k| a[row * size as usize + k] * b[k * size as usize + column]).sum()
            };
            let found = product.read().unwrap();
            assert!((0..length).all(|i| (found[i] - expected(i)).abs() < 1e-3), "product of {size}");
            let mut keys = keys;
            keys.sort_unstable();
            assert_eq!(sorted.read().unwrap(), keys);
            let mut sum = 0u32;
            let expected: Vec<u32> = a.iter().map(|v| (sum = sum.wrapping_add(v.to_bits()), sum).1).collect();
            assert_eq!(sums.read().unwrap(), expected);
        }
    });
}

/// A backend whose `Fma` may round twice, as with many drivers of Vulkan.
struct Careless {
    backend: Arc<dyn Backend>,
    target: Target,
}

impl Backend for Careless {
    fn info(&self) -> &DeviceInfo {
        self.backend.info()
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn allocate(&self, size: u64, location: MemoryLocation) -> Result<Arc<dyn Allocation>> {
        self.backend.allocate(size, location)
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

#[kernel]
fn waves(x: &[f32], out: &mut [Float2]) {
    let i = Global::id().x;
    out[i] = float2(x[i].sin(), x[i].cos());
}

/// Sines need no exact `Fma`, and are numbers for every number.
#[test]
fn waves_need_no_exact_products() {
    Devices::each(|device| {
        let options = DeviceOptions::default();
        let backend = Backends::open(device.info(), &options, true).unwrap();
        let target = Target { exact_fma: false, own_math: true, ..backend.target().clone() };
        // SAFETY: it does what Mibri's own backend does.
        let device = unsafe { Device::from_backend(Arc::new(Careless { backend, target }), &options) }.unwrap();
        let small = [0.5f32, -3.0, 100.0, 31_415.0, -1.0e5];
        let large = [1.0e10f32, 1.0e34, 2.0e35, 1.0e36, -3.0e38];
        let numbers = [small, large, [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0]].concat();
        let (x, out) = (device.buffer_from(&numbers).unwrap(), device.buffer::<Float2>(15).unwrap());
        device.run(waves(&x, &out), 15).unwrap();
        let out = out.read().unwrap();
        for (x, found) in small.iter().zip(&out) {
            let (sine, cosine) = ((*x as f64).sin(), (*x as f64).cos());
            let error = (found.0[0] as f64 - sine).abs().max((found.0[1] as f64 - cosine).abs());
            assert!(error < 1.0e-6, "{x}: {found:?}, not {sine} and {cosine}");
        }
        assert!(out[5..10].iter().all(|wave| wave.0.iter().all(|value| value.abs() <= 1.0)), "{out:?}");
        assert!(out[10..13].iter().all(|wave| wave.0.iter().all(|value| value.is_nan())), "{out:?}");
    });
}

/// Who waits for the work of another device does not take its failures away.
#[test]
fn failures_stay_with_their_device() {
    Devices::each(|device| {
        let ((first, fail), (second, _)) = (Faulty::device(device), Faulty::device(device));
        let (lost, whole) = (first.buffer::<u32>(8).unwrap(), second.buffer::<u32>(8).unwrap());
        fail();
        let failed = first.run(ones(&lost), 8).unwrap();
        let mut commands = second.commands();
        commands.wait_for(&failed).dispatch(ones(&whole), 8).unwrap();
        commands.submit().unwrap().wait().unwrap();
        // (Looks at all that is over.)
        assert_eq!(whole.read().unwrap(), [1; 8]);
        assert!(second.wait().is_ok());
        assert!(lost.read().is_err());
        assert!(first.wait().is_err());
    });
}

/// Who waited for work has its memory back, without doing anything else.
#[test]
fn fences_let_go_of_what_their_work_used() {
    Devices::each(|device| {
        let device = Small::device(device, 4 << 20);
        let left = || device.memory().unwrap().available;
        let before = left();
        for _ in 0..100 {
            let out = device.buffer::<u32>(1).unwrap();
            let fence = device.run(ones(&out), 1).unwrap();
            drop(out);
            // Whoever of them frees it, all of them find it freed.
            std::thread::scope(|scope| {
                for _ in 0..3 {
                    scope.spawn(|| {
                        fence.wait().unwrap();
                        assert_eq!(left(), before);
                    });
                }
            });
        }
    });
}

/// A part of a texture that is copied to a buffer fills the buffer, whatever was lost there.
#[test]
fn failures_end_with_a_part_of_a_texture() {
    Devices::each(|device| {
        let (device, fail) = Faulty::device(device);
        let texture = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 8, 8)).unwrap();
        texture.write(0, &[5; 64]).unwrap();
        let [buffer, copy] = [(); 2].map(|()| device.buffer::<u8>(16).unwrap());
        fail();
        let mut commands = device.commands();
        commands.fill(&buffer, 1).unwrap();
        commands.submit().unwrap();
        let mut commands = device.commands();
        commands.copy_region_to_buffer(&texture, TextureRegion::new(1, 1, 4, 4), &buffer).unwrap();
        commands.copy(&buffer, &copy).unwrap();
        commands.submit().unwrap();
        assert_eq!(copy.read().unwrap(), [5; 16]);
        assert_eq!(buffer.read().unwrap(), [5; 16]);
    });
}

#[test]
fn a_failed_execution_does_not_poison_the_plan() {
    Devices::each(|device| {
        let (device, fail) = Faulty::device(device);
        let out = device.buffer::<u32>(64).unwrap();
        let mut commands = device.commands();
        commands.dispatch(ones(&out), 64).unwrap();
        let plan = commands.finish();
        fail();
        let failed = plan.submit().unwrap();
        assert!(failed.wait().is_err());
        assert!(out.read().is_err());
        plan.submit().unwrap().wait().unwrap();
        assert_eq!(out.read().unwrap(), [1; 64]);
        assert!(failed.wait().is_err());
    });
}

#[test]
fn divided_dispatches_are_one_step_in_a_plan() {
    Devices::each(|device| {
        let device = Small::device(device, 4 << 20);
        let out = device.buffer::<u32>(1000).unwrap();
        let copy = device.buffer::<u32>(1000).unwrap();
        let mut commands = device.commands();
        commands.clear(&out).unwrap();
        commands.dispatch(ones(&out), 1000).unwrap();
        commands.copy(&out, &copy).unwrap();
        let plan = commands.finish();
        assert_eq!(plan.batches(), 3);
        plan.submit().unwrap().wait().unwrap();
        assert_eq!(copy.read().unwrap(), [1; 1000]);
    });
}
