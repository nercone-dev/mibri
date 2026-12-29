//! Operations that mean nothing for their types, in their stage or on the device.

use super::*;
use common::Recording;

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

/// Operations mean something for some types only.
#[test]
fn meaningless_operations_are_errors() {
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
    out[i] = pair.x.binary(BinaryOp::Rem, pair.y);
}

#[kernel]
fn plain_angle(pairs: &[Float2], out: &mut [f32]) {
    let i = Global::id().x;
    let pair = pairs[i];
    out[i] = pair.x.binary(BinaryOp::Atan2, pair.y);
}

#[kernel]
fn plain_exponential(pairs: &[Float2], out: &mut [f32]) {
    let i = Global::id().x;
    let pair = pairs[i];
    out[i] = pair.x.unary(UnaryOp::Exp);
}

/// Not every target has an instruction for each operation of the representation.
#[test]
fn operations_that_a_target_lacks_are_errors() {
    const PAIRS: [(f32, f32); 6] = [(1.0, 0.75), (2.25, 1.0), (2.25, 9.75), (7.5, 2.0), (5.0, 3.0), (0.5, 0.375)];
    Devices::each(|device| {
        // A build script refuses all kernels if there is one that the device can never run.
        if Recording::directory().is_some() && device.info().backend != BackendKind::CPU {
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
    Devices::each_processor(|device| {
        // Failures are reported to whoever waits, so other tests must not.
        let device = &Devices::another(device);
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
