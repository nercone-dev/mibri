//! Devices with little memory, small dispatches or careless arithmetic.

use super::*;
use mibri::algorithm::{MatMul, Operation, Scan, Sort};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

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
