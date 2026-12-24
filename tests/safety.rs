//! Safe code cannot make the device or the host touch memory it should not:
//! mistakes give an error or a defined result.

mod common;

use common::Devices;
use mibri::ir::{Access, Stage};
use mibri::prelude::*;
use mibri::{Buffer, Commands, Device, Invocation, MemoryLocation, QueueKind};
use std::sync::atomic::{AtomicBool, Ordering};

#[kernel]
fn sample(texture: Texture2D, sampler: Sampler, out: &mut [Float4]) {
    out[0] = texture.sample_level(sampler, float2(0.5, 0.5), 0.0);
}

#[kernel]
fn mark(out: &mut [u32]) {
    out[Global::id().x] = 1;
}

/// Another device, which may be the same hardware.
fn other(device: &Device) -> Device {
    Device::open(device.info(), Default::default()).unwrap()
}

#[test]
fn resources_of_other_devices_are_refused() {
    Devices::each(|device| {
        let stranger = other(device);
        let texture =
            |device: &Device| device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1, 1)).unwrap();
        let sampler = |device: &Device| device.sampler(SamplerDescriptor::NEAREST).unwrap();
        let out = device.buffer::<Float4>(1).unwrap();
        assert!(device.run(sample(&texture(device), &sampler(device), &out), 1).is_ok());
        assert!(device.run(sample(&texture(device), &sampler(&stranger), &out), 1).is_err());
        assert!(device.run(sample(&texture(&stranger), &sampler(device), &out), 1).is_err());
        let marks = device.buffer::<u32>(64).unwrap();
        let size = stranger.buffer_from(&[1u32, 1, 1]).unwrap();
        assert!(device.commands().dispatch(mark(&marks), Dispatch::Indirect(size)).is_err());
        assert!(device.run(mark(&stranger.buffer::<u32>(64).unwrap()), 64).is_err());
    });
}

#[kernel]
fn much_shared(#[constant] length: u32, out: &mut [u32]) {
    let shared = Group::shared::<u32>(length);
    let i = Global::id().x;
    shared[i * 1000] = i;
    out[i] = shared[i * 1000];
}

#[kernel]
fn much_private(#[constant] length: u32, out: &mut [u32]) {
    let i = Global::id().x;
    let array = View::<u32>::private(length);
    array[i * 1000] = i;
    out[i] = array[i * 1000];
}

#[kernel(workgroup = [x, y, z])]
fn much_work(#[constant] x: u32, #[constant] y: u32, #[constant] z: u32, out: &mut [u32]) {
    out[Local::index()] = 1;
}

#[test]
fn too_much_memory_is_refused() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(64).unwrap();
        for length in [0x4000_0001, u32::MAX, 1 << 28, 0] {
            assert!(device.run(much_shared(length, &out), 64).is_err(), "{length}");
            assert!(device.run(much_private(length, &out), 64).is_err(), "{length}");
        }
        for [x, y, z] in [[1 << 22, 1 << 21, 1 << 21], [0, 1, 1], [1 << 16, 1 << 16, 1]] {
            assert!(device.run(much_work(x, y, z, &out), Dispatch::Groups([1; 3])).is_err());
        }
    });
}

/// An invocation whose arguments are not what its body takes.
fn mismatched(argument: impl Fn(&mut Invocation), body: impl Fn() + Send + Sync + 'static) -> Invocation {
    let mut invocation = Invocation::new(Stage::Compute, "mismatched", "tests/safety.rs");
    argument(&mut invocation);
    invocation.body(body);
    invocation
}

#[test]
fn arguments_have_to_fit_the_body() {
    Devices::each(|device| {
        let bytes = device.buffer::<u8>(16).unwrap();
        let write = |access: Access| {
            move || {
                let view = View::<UInt4>::parameter(access);
                if access == Access::ReadWrite {
                    view.at(0u32).set(UInt4::splat(7));
                }
            }
        };
        let give = |invocation: &mut Invocation| invocation.buffer(&bytes, Access::ReadWrite);
        assert!(device.run(mismatched(give, write(Access::ReadWrite)), 1).is_err());
        let words: Buffer<UInt4> = bytes.cast().unwrap();
        let read = |invocation: &mut Invocation| invocation.buffer(&words, Access::Read);
        assert!(device.run(mismatched(read, write(Access::ReadWrite)), 1).is_err());
        let numbers = |invocation: &mut Invocation| {
            invocation.data(&0x1234u64);
            invocation.data(&1u32);
            invocation.data(&0u32);
        };
        assert!(device.run(mismatched(numbers, write(Access::ReadWrite)), 1).is_err());
        let right = |invocation: &mut Invocation| invocation.buffer(&words, Access::ReadWrite);
        assert!(device.run(mismatched(right, write(Access::ReadWrite)), 1).is_ok());
        assert_eq!(words.read().unwrap(), [UInt4::splat(7)]);
    });
}

#[kernel(workgroup = 64)]
fn uneven(places: &[u32], out: &mut [u32]) {
    let shared = Group::shared::<u32>(8);
    let j = places[0] & 7;
    if Subgroup::id() == 1 {
        Group::barrier();
        shared[j] = 1;
        out[j] = shared[j];
    }
}

/// Hardware may do anything short of touching other memory, but Mibri's own
/// backend can tell.
#[test]
fn barriers_that_some_miss_are_reported_on_the_processor() {
    Devices::each(|device| {
        if device.info().backend != BackendKind::CPU {
            return;
        }
        // Failures are reported to whoever waits, so other tests must not.
        let device = &other(device);
        let (places, out) = (device.buffer_from(&[5u32]).unwrap(), device.buffer::<u32>(8).unwrap());
        let fence = device.run(uneven(&places, &out), 64).unwrap();
        assert!(fence.wait().is_err());
        assert!(device.wait().is_err());
    });
}

#[kernel]
fn slowly(values: &mut [u32]) {
    let i = Global::id().x;
    let mut x = values[i];
    for _ in 0..200 {
        x = x * 1664525u32 + 1013904223u32;
    }
    values[i] = x;
}

/// What the host writes and reads is whole, whatever other threads and queues
/// do meanwhile.
#[test]
fn the_host_waits_for_all_queues() {
    Devices::each(|device| {
        const LENGTH: usize = 1 << 16;
        let shared = device.buffer_in::<u32>(LENGTH, MemoryLocation::Device).unwrap();
        let busy = device.buffer::<u32>(LENGTH).unwrap();
        let queue = device.queue(QueueKind::Compute).unwrap();
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut commands: Commands = queue.commands();
                    commands.dispatch(slowly(&busy), LENGTH as u32).unwrap();
                    commands.submit().unwrap().wait().unwrap();
                }
            });
            scope.spawn(|| {
                for round in 0..50 {
                    shared.write(&vec![round * 2 + 1; LENGTH]).unwrap();
                }
            });
            for round in 0..50 {
                shared.write(&vec![round * 2; LENGTH]).unwrap();
                let found = shared.read().unwrap();
                assert!(found.iter().all(|value| *value == found[0]), "a read saw two writes");
            }
            stop.store(true, Ordering::Relaxed);
        });
    });
}

#[kernel]
fn negative_zero(out: &mut [f32], x: f32) {
    out[0] = x.signum();
    out[1] = x.powf(f32::INFINITY);
}

#[test]
fn signs_and_infinite_powers() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(2).unwrap();
        for x in [-0.0f32, 0.0, -1.0, 1.0, f32::NEG_INFINITY, 0.5, -3.0] {
            device.run(negative_zero(&out, x), 1).unwrap();
            assert_eq!(out.read().unwrap(), [x.signum(), x.powf(f32::INFINITY)], "{x}");
        }
    });
}
