//! What failed work should have written is lost: who hears of it, and when it ends.

use super::*;
use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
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
        assert!(texture.read(part).is_err());
        assert!(texture.read(0).is_ok(), "who reads it was told");

        lose(0);
        texture.write(1, &[2; 64]).unwrap();
        texture.write(TextureRegion::new(0, 0, 1, 1), &[3]).unwrap();
        assert_eq!(texture.read(1).unwrap(), [2; 64]);
        assert!(texture.read(0).is_err());

        lose(0);
        texture.write(0, &[4; 256]).unwrap();
        assert_eq!(texture.read(0).unwrap(), [4; 256]);
        assert_eq!(texture.read(part).unwrap(), [4; 25]);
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
        commands.copy_texture_to_buffer(&texture, TextureRegion::new(1, 1, 4, 4), &buffer).unwrap();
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
