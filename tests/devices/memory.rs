//! How much memory there is, and how it goes back.

use super::*;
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
