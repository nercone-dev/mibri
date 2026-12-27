//! Safe code cannot make the device or the host touch memory it should not:
//! mistakes give an error or a defined result.

mod common;

use common::Devices;
use mibri::ir::{Access, CompareOp, Scalar, Stage, TileShape};
use mibri::prelude::*;
use mibri::{Buffer, Commands, Device, Error, Invocation, MemoryLocation, QueueKind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
        // Work that comes after it has nothing to do with that.
        let (marks, queue) = (device.buffer::<u32>(8).unwrap(), device.queue(QueueKind::Compute).unwrap());
        let mut commands = queue.commands();
        commands.wait_for(&fence).dispatch(mark(&marks), 8).unwrap();
        commands.submit().unwrap().wait().unwrap();
        assert_eq!(marks.read().unwrap(), [1; 8]);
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

/// The same for more than goes to a device or comes from it at a time.
#[test]
fn large_copies_are_whole() {
    Devices::each(|device| {
        const LENGTH: usize = (13 << 20) / size_of::<UInt3>() + 5;
        let shared = device.buffer::<UInt3>(LENGTH + 3).unwrap().slice(3..);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for round in 0..6 {
                    shared.write(&vec![UInt3::splat(round * 2 + 1); LENGTH]).unwrap();
                }
            });
            for round in 0..6 {
                shared.write(&vec![UInt3::splat(round * 2); LENGTH]).unwrap();
                let found = shared.read().unwrap();
                assert!(found.iter().all(|value| *value == found[0]), "a read saw two writes");
            }
        });
        let numbers: Vec<UInt3> = (0..LENGTH as u32).map(|i| UInt3::new(i, i ^ 0x5555, !i)).collect();
        shared.write(&numbers).unwrap();
        assert!(shared.read().unwrap() == numbers);
        // Only a part, and into memory that is there.
        let mut part = vec![UInt3::splat(0); LENGTH / 2];
        shared.slice(7..).read_into(&mut part).unwrap();
        assert!(part[..] == numbers[7..7 + LENGTH / 2]);
        assert!(shared.write(&vec![UInt3::splat(0); LENGTH + 1]).is_err());
    });
}

#[kernel(workgroup = 4)]
fn counted(counts: &mut [u32], numbers: &mut [u32], late: u32) {
    let i = Global::id().x;
    let mut x = i;
    if i >= late {
        for _ in 0..3000 {
            x = x * 1664525u32 + 1013904223u32;
        }
    }
    numbers[i] = x;
    counts[i].atomic_add(1);
}

/// Also if the work is spread unevenly, or little.
#[test]
fn every_invocation_runs_once() {
    Devices::each(|device| {
        for (length, late) in [(1u32, 0u32), (5, 9), (64, 0), (1000, 990), (100_000, 99_000), (300_001, 400_000)] {
            let counts = device.buffer_from(&vec![0u32; length as usize]).unwrap();
            let numbers = device.buffer::<u32>(length as usize).unwrap();
            for _ in 0..3 {
                device.run(counted(&counts, &numbers, late), length).unwrap();
            }
            assert!(counts.read().unwrap().iter().all(|count| *count == 3), "{length}, {late}");
        }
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

/// What was made in one kernel means something else in another.
#[test]
fn nothing_leaves_its_kernel() {
    Devices::each(|device| {
        let whole = device.buffer_from(&[7u32; 64]).unwrap();
        let bytes: Buffer<u8> = whole.cast().unwrap();
        let view = Arc::new(Mutex::new(None));
        let place = Arc::new(Mutex::new(None));
        let handle = Arc::new(Mutex::new(None));
        let texture = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1, 1)).unwrap();
        let mut first = Invocation::new(Stage::Compute, "first", "tests/safety.rs, first");
        first.buffer(&whole, Access::ReadWrite);
        first.texture::<Texture2D>(&texture);
        let kept = (view.clone(), place.clone(), handle.clone());
        first.body(move || {
            let own = View::<u32>::parameter(Access::ReadWrite);
            *kept.0.lock().unwrap() = Some(own);
            *kept.1.lock().unwrap() = Some(own.at(1u32));
            *kept.2.lock().unwrap() = Some(Shader::argument::<Texture2D>());
        });
        device.run(first, 1).unwrap();
        let uses: [Box<dyn Fn() + Send + Sync>; 5] = [
            Box::new({
                let view = view.clone();
                move || view.lock().unwrap().unwrap().at(40u32).set(1)
            }),
            Box::new({
                let view = view.clone();
                move || view.lock().unwrap().unwrap().slice(1u64, 2u32).at(0u32).set(1)
            }),
            Box::new({
                let place = place.clone();
                move || place.lock().unwrap().unwrap().set(1)
            }),
            Box::new({
                let place = place.clone();
                move || {
                    let _ = place.lock().unwrap().unwrap().atomic_add(1);
                }
            }),
            Box::new(move || {
                let _ = 0u64.constant();
                let texel = handle.lock().unwrap().unwrap().load(uint2(0, 0), 0);
                View::<u8>::parameter(Access::ReadWrite).at(0u32).set(texel.x().cast::<u8>());
            }),
        ];
        for (number, body) in uses.into_iter().enumerate() {
            let location: &'static str = ["0", "1", "2", "3", "4"][number];
            let mut second = Invocation::new(Stage::Compute, "second", location);
            second.buffer(&bytes.slice(..16), Access::ReadWrite);
            second.body(move || {
                if number < 4 {
                    View::<u8>::parameter(Access::ReadWrite);
                }
                body();
            });
            assert!(device.run(second, 1).is_err(), "{number}");
        }
        assert_eq!(whole.read().unwrap(), [7; 64]);
    });
}

/// A branch that is not taken is not even described, so nothing of it is left
/// that later values could be mistaken for.
#[test]
fn nothing_leaves_a_branch_that_is_not_taken() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(1).unwrap();
        let mut invocation = Invocation::new(Stage::Compute, "stale", "tests/safety.rs, stale");
        invocation.buffer(&out, Access::ReadWrite);
        invocation.body(|| {
            let out = View::<u32>::parameter(Access::ReadWrite);
            let kept = std::cell::Cell::new(None);
            Flow::for_each(Flow::range::<u32>(0, 1), |_| {
                Flow::if_else_leaving(true, true, Flow::break_loop, || kept.set(Some(out.slice(0u64, 1u32))));
            });
            assert!(kept.get().is_none());
            out.at(0u32).set(1);
        });
        device.run(invocation, 1).unwrap();
        assert_eq!(out.read().unwrap(), [1]);
    });
}

/// Elements of the same size can need another alignment.
#[test]
fn arguments_have_to_be_aligned_for_the_body() {
    Devices::each(|device| {
        let bytes = device.buffer::<u8>(20).unwrap();
        let unaligned: Buffer<Vector<u8, 4>> = bytes.slice(1..17).cast().unwrap();
        let give = |invocation: &mut Invocation| invocation.buffer(&unaligned, Access::Read);
        let take = || {
            let _ = View::<u32>::parameter(Access::Read).at(0u32).get();
        };
        assert!(device.run(mismatched(give, take), 1).is_err());
    });
}

/// Fills the memory that private arrays are made of.
#[kernel]
fn dirty_private(out: &mut [u32]) {
    let i = Global::id().x;
    let array = Flow::array(0xabcdef12u32, 200);
    array[i & 127] = i;
    out[i] = array[(i * 7 + 1) & 127];
}

#[kernel]
fn untouched(out: &mut [u32]) {
    let i = Global::id().x;
    let array = View::<u32>::private(40);
    array[i] = 5;
    out[i] = array[(i * 7 + 1) % 40];
}

#[test]
fn private_arrays_start_with_zeros() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(40).unwrap();
        for _ in 0..4 {
            device.run(dirty_private(&out), 40).unwrap();
        }
        device.run(untouched(&out), 40).unwrap();
        let expected: Vec<u32> = (0..40).map(|i| if (i * 7 + 1) % 40 == i { 5 } else { 0 }).collect();
        assert_eq!(out.read().unwrap(), expected);
    });
}

/// What only a fragment shader knows is no zero elsewhere.
#[test]
fn compute_kernels_have_no_pixels() {
    Devices::each(|device| {
        let bodies: [fn(); 4] = [
            || {
                let _ = FragmentInput::position();
            },
            || {
                let _ = FragmentInput::is_front();
            },
            || {
                let _ = Shader::input::<u32>();
            },
            || Shader::set_depth(0.5f32.constant()),
        ];
        for (body, location) in bodies.into_iter().zip(["a", "b", "c", "d"]) {
            let mut invocation = Invocation::new(Stage::Compute, "no pixel", location);
            invocation.body(body);
            assert!(device.run(invocation, 1).is_err(), "{location}");
        }
    });
}

#[kernel(workgroup = 64)]
fn dirty(out: &mut [u32]) {
    let shared = Group::shared::<u32>(64);
    shared[Local::index()] = 0xabcdef12u32;
    Group::barrier();
    out[Local::index()] = shared[63 - Local::index()];
}

#[kernel(workgroup = 64)]
fn undefined_choice(out: &mut [u32]) {
    let i = Local::index();
    let unwritten = Group::shared::<bool>(128);
    let x = unwritten[i];
    let chosen = x.select::<u32>(0x8000, 0x7fff);
    let mut ways = 0u32;
    if x {
        ways += 1;
    } else {
        ways += 2;
    }
    out[i] = ((chosen == 0x8000 || chosen == 0x7fff) && (ways == 1 || ways == 2)).select::<u32>(1, 0);
}

/// Shared memory starts with undefined contents, but a `bool` is one of two
/// things whatever is there.
#[test]
fn undefined_bools_are_true_or_false() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(64).unwrap();
        for _ in 0..4 {
            device.run(dirty(&out), 64).unwrap();
            device.run(undefined_choice(&out), 64).unwrap();
            assert_eq!(out.read().unwrap(), [1; 64]);
        }
    });
}

/// Operations mean something for some types only.
#[test]
fn meaningless_operations_are_errors() {
    use mibri::ir::{BinaryOp, UnaryOp};
    Devices::each(|device| {
        let bodies: [fn(); 8] = [
            || {
                let _ = 1u32.constant().unary(UnaryOp::Sqrt);
            },
            || {
                let _ = 1.0f32.constant().unary(UnaryOp::Not);
            },
            || {
                let _ = true.constant().unary(UnaryOp::Neg);
            },
            || {
                let _ = 1.0f32.constant().binary(BinaryOp::And, 1.0);
            },
            || {
                let _ = 1u32.constant().binary(BinaryOp::Atan2, 1);
            },
            || {
                let _ = 1.0f32.constant().binary(BinaryOp::Shl, 1.0);
            },
            || {
                let _ = u64::MAX.constant().binary(BinaryOp::MulHigh, u64::MAX);
            },
            || {
                let _ = true.constant().binary(BinaryOp::Add, true);
            },
        ];
        for (number, body) in bodies.into_iter().enumerate() {
            let location = ["a", "b", "c", "d", "e", "f", "g", "h"][number];
            let mut invocation = Invocation::new(Stage::Compute, "meaningless", location);
            invocation.body(body);
            assert!(device.run(invocation, 1).is_err(), "{number}");
        }
    });
}

#[kernel]
fn plain_remainder(pairs: &[Float2], out: &mut [f32]) {
    let i = Global::id().x;
    let pair = pairs[i];
    out[i] = pair.x.binary(mibri::ir::BinaryOp::Rem, pair.y);
}

#[kernel]
fn plain_angle(pairs: &[Float2], out: &mut [f32]) {
    let i = Global::id().x;
    let pair = pairs[i];
    out[i] = pair.x.binary(mibri::ir::BinaryOp::Atan2, pair.y);
}

#[kernel]
fn plain_exponential(pairs: &[Float2], out: &mut [f32]) {
    let i = Global::id().x;
    let pair = pairs[i];
    out[i] = pair.x.unary(mibri::ir::UnaryOp::Exp);
}

/// Not every target has an instruction for each operation of the representation.
#[test]
fn operations_that_a_target_lacks_are_errors() {
    const PAIRS: [(f32, f32); 6] = [(1.0, 0.75), (2.25, 1.0), (2.25, 9.75), (7.5, 2.0), (5.0, 3.0), (0.5, 0.375)];
    Devices::each(|device| {
        // A build script refuses all kernels if there is one that the device can never run.
        if std::env::var_os("MIBRI_TEST_RECORD").is_some() && device.info().backend != mibri::BackendKind::CPU {
            return;
        }
        let pairs = device.buffer_from(&PAIRS.map(|(x, y)| Float2::new(x, y))).unwrap();
        let check = |describe: fn(&Buffer<Float2>, &Buffer<f32>) -> Invocation, expected: fn(f32, f32) -> f32| {
            let out = device.buffer_from(&[0f32; PAIRS.len()]).unwrap();
            if device.run(describe(&pairs, &out), PAIRS.len() as u32).is_err() {
                return;
            }
            for (result, (x, y)) in out.read().unwrap().into_iter().zip(PAIRS) {
                let expected = expected(x, y);
                assert!((result - expected).abs() <= expected.abs() * 1e-4, "{x} and {y}: {result}, not {expected}");
            }
        };
        check(plain_remainder, |x, y| x % y);
        check(plain_angle, f32::atan2);
        check(plain_exponential, |x, _| x.exp());
    });
}

/// Every step through a kernel is recursive, so its depth has a limit that a
/// thread's stack has room for.
#[test]
fn kernels_can_only_be_so_deep() {
    fn nest(depth: u32) {
        let out = View::<u32>::parameter(Access::ReadWrite);
        fn inner(out: View<u32>, depth: u32) {
            match depth {
                0 => out.at(0u32).set(1),
                depth => Flow::if_then(out.at(depth).get().compare(CompareOp::Eq, 0), || inner(out, depth - 1)),
            }
        }
        inner(out, depth);
    }
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32; 1]).unwrap();
        // (Some blocks are the test's own.)
        let most = device.backend().target().deepest - 10;
        for (depth, location, works) in [(most, "shallow", true), (5000, "deep", false)] {
            let mut invocation = Invocation::new(Stage::Compute, "nested", location);
            invocation.buffer(&out, Access::ReadWrite);
            invocation.body(move || nest(depth));
            // Describing a kernel of any depth is the test's own recursion. One that is not too deep
            // has to do with the stack that Rust gives to threads.
            let thread = std::thread::Builder::new().stack_size(if works { 2 << 20 } else { 64 << 20 });
            let device = device.clone();
            let result = thread.spawn(move || device.run(invocation, 1).map(|_| ())).unwrap().join().unwrap();
            assert_eq!(result.is_ok(), works, "{depth}");
        }
        assert_eq!(out.read().unwrap(), [1]);
    });
}

#[kernel(workgroup = 4)]
fn smuggled_variable(texture: Texture2D, on: u32, out: &mut [f32]) {
    let slot = host!(std::cell::Cell::new(None));
    if on != 0 {
        host!(slot.set(Some(Flow::variable(texture))));
    }
    let texture = host!(slot.get().unwrap().get());
    out[Global::id().x] = texture.load(uint2(1, 1), 0).x;
}

#[kernel(workgroup = 4)]
fn smuggled_array(texture: Texture2D, on: u32, out: &mut [f32]) {
    let slot = host!(std::cell::Cell::new(None));
    if on != 0 {
        host!(slot.set(Some(Flow::array(texture, 4))));
    }
    let texture = host!(slot.get().unwrap().at(1u32).get());
    out[Global::id().x] = texture.load(uint2(1, 1), 0).x;
}

/// Where the block did not run they were never written, and a handle that is
/// zero, or left over, leads anywhere.
#[test]
fn variables_do_not_leave_their_block() {
    Devices::each(|device| {
        let texture = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 4, 4)).unwrap();
        let out = device.buffer::<f32>(4).unwrap();
        for kernel in [smuggled_variable(&texture, 0, &out), smuggled_array(&texture, 0, &out)] {
            let error = device.run(kernel, 4).unwrap_err();
            assert!(matches!(&error, Error::Kernel(message) if message.contains("block")), "{error}");
        }
    });
}

#[kernel(workgroup = 32)]
fn tile_to_what_is_read(#[constant] shape: TileShape, from: &[f32]) {
    let tile = Tile::<f32>::accumulator(shape);
    // SAFETY: never run.
    unsafe { tile.store(from, 0u32, shape.columns) };
}

/// Nobody would wait for such a write.
#[test]
fn tiles_are_not_stored_to_buffers_that_are_read() {
    Devices::each(|device| {
        let shapes = device.backend().target().tiles.clone();
        let Some(shape) = shapes.into_iter().find(|shape| shape.accumulator == Scalar::F32) else { return };
        let from = device.buffer::<f32>((shape.rows * shape.columns) as usize).unwrap();
        let error = device.run(tile_to_what_is_read(shape, &from), 32).unwrap_err();
        assert!(matches!(&error, Error::Kernel(message) if message.contains("&mut")), "{error}");
    });
}

/// What comes after the end of a kernel does not run, also if it is a barrier.
#[kernel(workgroup = 16)]
fn ended(out: &mut [u32], n: u32) {
    let mut a = 1u32;
    a += n;
    let i = Global::id().x;
    out[i] = a;
    if n > 3 {
        return;
    } else {
        return;
    }
    Group::barrier();
    out[i] = 8;
}

#[test]
fn barriers_after_the_end() {
    Devices::each(|device| {
        let out = device.buffer_from(&[0u32; 16]).unwrap();
        device.run(ended(&out, 5), 16).unwrap();
        assert_eq!(out.read().unwrap(), [6; 16]);
    });
}

#[kernel(workgroup = 5)]
fn extremes(values: &[f32], out: &mut [f32]) {
    let i = Global::id().x;
    out[i * 2] = Subgroup::min(values[i]);
    out[i * 2 + 1] = Subgroup::max(values[i]);
}

/// Lanes that do not exist add nothing, not even where there is no number.
#[test]
fn extremes_of_no_numbers() {
    Devices::each(|device| {
        let values = device.buffer_from(&[f32::NAN; 5]).unwrap();
        let out = device.buffer_from(&[0f32; 10]).unwrap();
        device.run(extremes(&values, &out), 5).unwrap();
        let result = out.read().unwrap();
        // (SPIR-V does not say what becomes of a NaN here.)
        if device.info().backend == mibri::BackendKind::Vulkan {
            return;
        }
        assert!(result.iter().all(|value| value.is_nan()), "{result:?}");
    });
}

/// More aligned for the host than any device needs.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
struct Wide {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

/// Buffers hold what they are asked to, wherever that lies for the host.
#[test]
fn elements_need_not_be_aligned_for_the_host() {
    Devices::each(|device| {
        let numbers: Vec<f32> = (0..16).map(|i| i as f32).collect();
        for location in [MemoryLocation::Device, MemoryLocation::HostRead, MemoryLocation::HostWrite] {
            let buffer = device.buffer_in::<f32>(16, location).unwrap();
            buffer.write(&numbers).unwrap();
            let wide = buffer.slice(1..9).cast::<Wide>().unwrap();
            let expected = [Wide { x: 1.0, y: 2.0, z: 3.0, w: 4.0 }, Wide { x: 5.0, y: 6.0, z: 7.0, w: 8.0 }];
            assert_eq!(wide.read().unwrap(), expected);
            wide.write(&[expected[1]]).unwrap();
            assert_eq!(buffer.read().unwrap()[..6], [0.0, 5.0, 6.0, 7.0, 8.0, 5.0]);
        }
    });
}

#[kernel]
fn strides(from: &[u32], pairs: &[UInt2], start: u32, out: &mut [u32], back: &mut [u32]) {
    let i = Global::id().x;
    out[i * 3] = from[i * 2 + start];
    out[i * 3 + 1] = pairs[i + start].y;
    out[i * 3 + 2] = from[start - i];
    back[i * 2 + start] = i + 1;
}

/// A row of lanes may begin inside of a buffer and end outside, or go once around
/// all numbers there are.
#[test]
fn strides_are_checked_in_every_lane() {
    Devices::each(|device| {
        const COUNT: u32 = 64;
        let numbers: Vec<u32> = (0..100).map(|i| i * 7 + 1).collect();
        let from = device.buffer_from(&numbers).unwrap();
        let pairs = from.cast::<UInt2>().unwrap();
        let get = |index: u32| numbers.get(index as usize).copied().unwrap_or(0);
        for start in [0, 1, 37, 90, 99, 100, u32::MAX, u32::MAX - 6, u32::MAX - 63, 1 << 31] {
            let out = device.buffer::<u32>(COUNT as usize * 3).unwrap();
            let guarded = device.buffer_from(&[0u32; 120]).unwrap();
            device.run(strides(&from, &pairs, start, &out, &guarded.slice(10..110)), COUNT).unwrap();
            let expected = (0..COUNT).flat_map(|i| {
                let (double, single) = ((i * 2).wrapping_add(start), i.wrapping_add(start));
                let second = if single < 50 { get(single * 2 + 1) } else { 0 };
                [get(double), second, get(start.wrapping_sub(i))]
            });
            assert_eq!(out.read().unwrap(), expected.collect::<Vec<_>>(), "from {start}");
            let mut written = [0u32; 120];
            for i in 0..COUNT {
                let index = (i * 2).wrapping_add(start);
                if index < 100 {
                    written[index as usize + 10] = i + 1;
                }
            }
            assert_eq!(guarded.read().unwrap(), written, "from {start}");
        }
    });
}

/// What a panic leaves behind does not take the checks from what comes after it.
#[test]
fn caught_panics_leave_the_checks() {
    use mibri::ir::{Address, Op, Stage, Statement};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    Devices::each(|device| {
        let build = |panics: bool| {
            let mut invocation = Invocation::new(Stage::Compute, "caught", "tests/safety.rs caught");
            invocation.body(move || {
                let (values, out) =
                    (View::<u32>::parameter(mibri::Access::Read), View::<u32>::parameter(mibri::Access::ReadWrite));
                if panics {
                    // SAFETY: nothing is accessed.
                    let caught = catch_unwind(AssertUnwindSafe(|| unsafe { Language::unchecked(|| panic!("caught")) }));
                    assert!(caught.is_err());
                }
                let i = Global::id().x();
                Variable::set(&out.at(i), Variable::get(&values.at(i + 1000)));
            });
            let kernel = invocation.build(device.backend().target()).unwrap();
            let is_checked = |statement: &Statement| {
                matches!(statement, Statement::Let(_, Op::Load(Address { bound: Some(_), .. })))
            };
            kernel.contains(&is_checked)
        };
        assert!(build(false) && build(true));
    });
}

/// A branch that a panic ended is not a kernel.
#[test]
fn caught_panics_in_branches_are_errors() {
    use mibri::ir::Stage;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let device = &Devices::all()[0];
    let mut invocation = Invocation::new(Stage::Compute, "half", "tests/safety.rs half");
    invocation.body(|| {
        let first = Global::id().x().compare(mibri::ir::CompareOp::Eq, 0);
        let _ = catch_unwind(AssertUnwindSafe(|| Flow::if_then(first, || panic!("caught"))));
    });
    assert!(invocation.build(device.backend().target()).is_err());
}

struct Text(&'static str);

impl std::fmt::Debug for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// Constants whose texts give the same when they are put together are not the same.
#[test]
fn constants_are_told_apart() {
    use mibri::ir::Stage;
    let key = |constants: [&'static str; 2]| {
        let mut invocation = Invocation::new(Stage::Compute, "constants", "tests/safety.rs constants");
        constants.into_iter().for_each(|text| invocation.constant(&Text(text)));
        format!("{invocation:?}")
    };
    assert_eq!(key(["1", "2"]), key(["1", "2"]));
    assert_ne!(key(["1;2", "3"]), key(["1", "2;3"]));
    assert_ne!(key(["1;1;2", "3"]), key(["1", "2;1;3"]));
}

/// Devices may change their places after they were listed.
#[test]
fn a_device_is_the_one_that_was_asked_for() {
    for device in Devices::all() {
        let other = mibri::DeviceInfo { name: "Another".to_owned(), ..device.info().clone() };
        let error = Device::open(&other, mibri::DeviceOptions::default()).unwrap_err();
        assert!(matches!(error, Error::Unavailable(_)), "{error}");
    }
}

/// While a queue is dropped and waits, its work still counts.
#[test]
fn the_host_waits_for_queues_that_go_away() {
    Devices::each(|device| {
        const LENGTH: usize = 1 << 14;
        let values = device.buffer::<u32>(LENGTH).unwrap();
        for round in 0..20 {
            values.write(&[0; LENGTH]).unwrap();
            let queue = device.queue(QueueKind::Compute).unwrap();
            let mut commands = queue.commands();
            for _ in 0..4 {
                commands.dispatch(slowly(&values), LENGTH as u32).unwrap();
            }
            commands.submit().unwrap();
            std::thread::scope(|scope| {
                scope.spawn(move || drop(queue));
                values.write(&vec![round; LENGTH]).unwrap();
            });
            // Nobody said what comes first, but each element is one or the other number after
            // some of the kernels, and never a mixture of both.
            let step = |x: u32| (0..200).fold(x, |x, _| x.wrapping_mul(1664525).wrapping_add(1013904223));
            let after = |first: u32| std::iter::successors(Some(first), |x| Some(step(*x))).take(5);
            let possible: Vec<u32> = after(0).chain(after(round)).collect();
            let found = values.read().unwrap();
            assert!(found.iter().all(|value| possible.contains(value)), "round {round}");
        }
    });
}

/// Memory goes back to the driver when no work is left, and nobody asks a queue that is gone for that.
#[test]
fn memory_may_outlive_its_queue() {
    Devices::each(|device| {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        let marks = device.buffer::<u32>(256).unwrap();
                        let queue = device.queue(QueueKind::General).unwrap();
                        let mut commands = queue.commands();
                        commands.dispatch(mark(&marks), 256).unwrap();
                        commands.submit().unwrap();
                        drop(queue);
                        assert_eq!(marks.read().unwrap(), [1; 256]);
                        drop(marks);
                        drop(device.buffer::<u32>(64).unwrap());
                    }
                });
            }
        });
    });
}

#[kernel(workgroup = 4)]
fn shares_bools(#[constant] length: u32, out: &mut [u32]) {
    let shared = Group::shared::<bool>(length);
    let i = Global::id().x;
    shared[i] = true;
    Group::barrier();
    out[i] = shared[i] as u32;
}

/// Vulkan counts a `bool` in shared memory as four bytes.
#[test]
fn shared_bools_have_the_size_that_the_device_gives_them() {
    Devices::each(|device| {
        let (out, most) = (device.buffer::<u32>(4).unwrap(), device.info().max_shared_memory);
        let size = if device.info().backend == mibri::BackendKind::Vulkan { 4 } else { 1 };
        device.run(shares_bools(most / size, &out), 4).unwrap();
        assert_eq!(out.read().unwrap(), [1; 4]);
        assert!(device.run(shares_bools(most / size + 16, &out), 4).is_err());
    });
}
