//! How much memory there is, and how it goes back.

use super::*;
use std::alloc::Layout;
use std::ptr::NonNull;
use std::time::{Duration, Instant};

#[test]
fn the_host_tells_its_memory() {
    let Some(status) = MemoryStatus::of_host() else { return };
    assert!(status.total >= 256 << 20 && status.available > 0 && status.available <= status.total, "{status:?}");
    // Memory in use is not available.
    let held = vec![1u8; 128 << 20];
    let now = MemoryStatus::of_host().unwrap();
    assert_eq!(now.total, status.total);
    assert!(now.available + held.len() as u64 <= now.total, "{now:?}");
}

/// Memory taken of a graphics card is missing from what is left, whatever the
/// size of the buffers it is taken in, and is back when they are gone.
#[test]
fn what_is_left_of_a_device_follows_its_buffers() {
    const SIZE: usize = 48 << 20;
    const COUNT: usize = 10;
    for device in Devices::all() {
        let status = device.memory().unwrap();
        assert!(status.available <= status.total && status.total > 0, "{status:?}");
        if device.info().kind != DeviceKind::Discrete {
            continue;
        }
        let options = DeviceOptions { memory_block: 16 << 20, ..DeviceOptions::default() };
        let device = Device::open(device.info(), options).unwrap();
        let left = || device.memory().unwrap().available as i64;
        let before = left();
        // (Other programs may take or give a little meanwhile, and a driver a
        // moment to clear what it got back.)
        let expect_missing = |bytes: usize| {
            let start = Instant::now();
            loop {
                let missing = before - left();
                if (missing - bytes as i64).abs() < 2 * SIZE as i64 {
                    break;
                }
                assert!(start.elapsed() < Duration::from_secs(2), "{missing} bytes are missing, not {bytes}");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let mut buffers: Vec<Buffer<u8>> = (0..COUNT).map(|_| device.buffer(SIZE).unwrap()).collect();
        for buffer in &buffers {
            let mut commands = device.commands();
            commands.clear(buffer).unwrap();
            commands.submit().unwrap();
        }
        device.wait().unwrap();
        expect_missing(COUNT * SIZE);
        // Every second one: nothing holds on to the room between the others.
        let mut keep = false;
        buffers.retain(|_| {
            keep = !keep;
            keep
        });
        expect_missing(COUNT / 2 * SIZE);
        drop(buffers);
        expect_missing(0);
    }
}

/// Whole pages of the host, on any system.
struct Pages(NonNull<u32>);

impl Pages {
    const LAYOUT: Layout = match Layout::from_size_align(128 << 10, 64 << 10) {
        Ok(layout) => layout,
        Err(_) => panic!("no such layout"),
    };
    const LENGTH: usize = Self::LAYOUT.size() / size_of::<u32>();

    fn new() -> Self {
        // SAFETY: the size is not zero.
        Self(NonNull::new(unsafe { std::alloc::alloc_zeroed(Self::LAYOUT) }).unwrap().cast())
    }

    fn numbers(&self) -> NonNull<[u32]> {
        NonNull::slice_from_raw_parts(self.0, Self::LENGTH)
    }

    fn read(&self) -> Vec<u32> {
        // SAFETY: whoever calls this waited for all work on them.
        unsafe { self.numbers().as_ref() }.to_vec()
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: they were allocated with this layout, and no buffer is left.
        unsafe { std::alloc::dealloc(self.0.as_ptr().cast(), Self::LAYOUT) };
    }
}

#[kernel]
fn raise(values: &mut [u32]) {
    let i = Global::id().x;
    values[i] = values[i] + i;
}

/// Memory of the host is used in place. A second import of it is a buffer of its own or an error, and
/// never takes the memory from the first.
#[test]
fn memory_of_the_host_can_be_imported() {
    Devices::each(|device| {
        let pages = Pages::new();
        let length = Pages::LENGTH as u32;
        // SAFETY: the pages outlive the buffers and all work on them.
        let import = || unsafe { device.import(pages.numbers()) };
        let first = match import() {
            Ok(first) => first,
            // (Not every driver of Vulkan can.)
            Err(Error::Unavailable(_)) => return,
            Err(error) => panic!("{error}"),
        };
        device.run(raise(&first), length).unwrap().wait().unwrap();
        let mut rounds = 1;
        for _ in 0..3 {
            match import() {
                Ok(second) => {
                    device.run(raise(&second), length).unwrap().wait().unwrap();
                    rounds += 1;
                }
                Err(error) => assert!(matches!(error, Error::Invalid(_)), "{error}"),
            }
            device.run(raise(&first), length).unwrap().wait().unwrap();
            rounds += 1;
            assert!(pages.read().into_iter().eq((0..length).map(|i| i * rounds)));
        }
        drop(first);
        device.wait().unwrap();
        // Once the first is gone, everybody can.
        let again = import().unwrap();
        device.run(raise(&again), length).unwrap().wait().unwrap();
        assert!(pages.read().into_iter().eq((0..length).map(|i| i * (rounds + 1))));
        drop(again);
        device.wait().unwrap();
    });
}
