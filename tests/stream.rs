//! What CUDA and HIP have for themselves: arguments that do not fit into the
//! parameter of a kernel, grids of several launches, and kernels that come with
//! the program as text. Each test runs on both, where they are there.
#![cfg(all(any(feature = "cuda", feature = "hip"), any(target_os = "linux", windows), target_pointer_width = "64"))]

use mibri::backend::idle::IdleBackend;
use mibri::compile::Format;
use mibri::ir::{AtomicOp, Axis, BinaryOp, Builder, Kernel, Operation, Parameter, Scalar, Target};
use mibri::precompile::Code;
use mibri::prelude::*;
use mibri::{Engine, Engines, Error, Precompiled};
use std::sync::{Arc, Mutex};

/// The backends that the machine has a device for, with what their kernels are
/// written as.
fn backends() -> Vec<(BackendKind, Format)> {
    // (One of them alone if `MIBRI_BACKEND` names it: ZLUDA is CUDA on top of HIP.)
    let wanted = std::env::var(Device::BACKEND).unwrap_or_default();
    let mut backends = vec![(BackendKind::CUDA, Format::PTX), (BackendKind::HIP, Format::HIP)];
    backends.retain(|(kind, _)| wanted.is_empty() || kind.name() == wanted);
    backends.retain(|(kind, _)| !Device::list_of(*kind).is_empty());
    backends
}

fn text(kernel: &Kernel, format: Format) -> String {
    let text = match format {
        #[cfg(feature = "cuda")]
        Format::PTX => mibri::compile::ptx::Writer::write(kernel),
        #[cfg(feature = "hip")]
        Format::HIP => mibri::compile::c::Writer::hip(kernel),
        other => panic!("no kernels are written as {other:?}"),
    };
    text.expect("the kernel is written")
}

struct Total;

/// A kernel that adds the sum of its arguments to its position, for the place that
/// the position belongs to.
fn total(arguments: &[u64], out: &Buffer<u64>) -> Invocation {
    let count = arguments.len();
    let invocation = Invocation::new::<Total>().constant(&count);
    let invocation = arguments.iter().fold(invocation, |invocation, argument| invocation.value(*argument));
    invocation.write(out).body(move || {
        Builder::with(|builder| {
            let mut sum = builder.constant(Scalar::U64, 0);
            for _ in 0..count {
                let parameter = builder.parameter(Parameter::Value(Scalar::U64));
                let argument = builder.compute(Operation::Parameter(parameter));
                sum = builder.binary(BinaryOp::Add, sum, argument);
            }
            let out = builder.parameter(Parameter::Buffer { stride: 8, writable: true });
            let id = builder.compute(Operation::Id(Axis::X));
            let wide = builder.cast(id, Scalar::U64);
            let sum = builder.binary(BinaryOp::Add, sum, wide);
            let mask = builder.constant(Scalar::U32, 63);
            let place = builder.binary(BinaryOp::And, id, mask);
            builder.atomic(AtomicOp::Add, out, place, 0, sum);
        });
    })
}

#[test]
fn arguments_arrive_however_many_there_are() -> mibri::Result<()> {
    for (kind, _) in backends() {
        let device = Device::with_backend(kind, DeviceOptions::default())?;
        // The block has six slots besides, and 512 of them are the most of a
        // parameter.
        for count in [0, 1, 505, 506, 507, 508, 3000] {
            let arguments: Vec<u64> = (0..count).map(|number| number * number + 1).collect();
            let out = device.buffer::<u64>(64)?;
            // The second time the block of the first may still be in use.
            device.run(total(&arguments, &out), 64)?;
            device.run(total(&arguments, &out), 64)?;
            let sum = arguments.iter().sum::<u64>();
            assert_eq!(out.read()?, (0..64).map(|id| 2 * (sum + id)).collect::<Vec<_>>(), "{kind}, {count} arguments");
        }
    }
    Ok(())
}

#[test]
fn grids_of_several_launches_have_one_set_of_positions() -> mibri::Result<()> {
    // More than 65535 blocks of 256.
    let size = 40_000_000u32;
    for (kind, _) in backends() {
        let device = Device::with_backend(kind, DeviceOptions::default())?;
        for count in [1, 600] {
            let out = device.buffer::<u64>(64)?;
            device.run(total(&vec![1; count], &out), size)?;
            let runs = size as u64 / 64;
            let expected = (0..64).map(|id| runs * (count as u64 + id) + 64 * (runs * (runs - 1) / 2));
            assert_eq!(out.read()?, expected.collect::<Vec<_>>(), "{kind}, {count} arguments");
        }
    }
    Ok(())
}

#[kernel]
fn scale(values: &mut [u32], #[constant] factor: u32) {
    let i = Grid::id().x;
    values[i] *= factor;
}

/// The kernel `scale` as a device of this kind is asked for it, which a build
/// script finds out without the device.
fn scale_by(info: &mibri::DeviceInfo, factor: u32) -> mibri::Result<Kernel> {
    let kernels = Arc::new(Mutex::new(Vec::new()));
    let idle = IdleBackend::new(info.clone(), Target::gpu(true, true), kernels.clone());
    let idle = Device::from_backend(Box::new(idle));
    idle.run(scale(&idle.buffer::<u32>(1)?, factor), 1)?;
    let kernel = kernels.lock().expect("no thread panicked").pop();
    Ok(kernel.expect("the device was asked for the kernel"))
}

/// A program with one kernel that came with it.
fn precompiled(kernel: &Kernel, format: Format, text: String) -> &'static Precompiled {
    let table = vec![(format.fingerprint(kernel).0, Code::Bytes(text.leak().as_bytes()))];
    // SAFETY: the table holds what the kernels were written to.
    Box::leak(Box::new(unsafe { Precompiled::new(table.leak()) }))
}

#[test]
fn kernels_come_with_the_program_as_text() -> mibri::Result<()> {
    for (kind, format) in backends() {
        let info = Device::list_of(kind).remove(0);
        let kernel = scale_by(&info, 3)?;
        let options = DeviceOptions {
            engines: Engines::only(Engine::Precompiled),
            precompiled: vec![precompiled(&kernel, format, text(&kernel, format))],
            ..DeviceOptions::default()
        };
        let device = Device::open(&info, options)?;
        let values = device.buffer_from(&[1u32, 2, 3])?;
        device.run(scale(&values, 3), 3)?;
        assert_eq!(values.read()?, [3, 6, 9]);
        // Another constant makes another kernel, which did not come with the program.
        let refused = device.run(scale(&values, 4), 3);
        assert!(matches!(refused, Err(Error::Compile(_))), "{refused:?}");
        assert_eq!(values.read()?, [3, 6, 9]);
    }
    Ok(())
}

#[test]
fn text_that_the_driver_refuses_is_passed_over() -> mibri::Result<()> {
    for (kind, format) in backends() {
        let info = Device::list_of(kind).remove(0);
        let kernel = scale_by(&info, 5)?;
        let broken = precompiled(&kernel, format, "this is no kernel".to_owned());
        // Alone it is an error.
        let options = DeviceOptions {
            engines: Engines::only(Engine::Precompiled),
            precompiled: vec![broken],
            ..DeviceOptions::default()
        };
        let device = Device::open(&info, options)?;
        let values = device.buffer_from(&[1u32, 2, 3])?;
        let refused = device.run(scale(&values, 5), 3);
        assert!(matches!(refused, Err(Error::Compile(_))), "{refused:?}");
        assert_eq!(values.read()?, [1, 2, 3]);
        // With the other engines the kernel is compiled when it is first used.
        let options = DeviceOptions { precompiled: vec![broken], ..DeviceOptions::default() };
        let device = Device::open(&info, options)?;
        let values = device.buffer_from(&[1u32, 2, 3])?;
        device.run(scale(&values, 5), 3)?;
        assert_eq!(values.read()?, [5, 10, 15]);
    }
    Ok(())
}

#[test]
fn memory_that_nobody_holds_makes_room() -> mibri::Result<()> {
    for (kind, _) in backends() {
        let device = Device::with_backend(kind, DeviceOptions::default())?;
        // More than any device has.
        assert!(matches!(device.buffer::<u8>(1 << 50), Err(Error::OutOfMemory(_))));
        assert!(matches!(device.buffer::<u8>(usize::MAX), Err(Error::OutOfMemory(_))));
        // The device still works.
        let values = device.buffer_from(&[1u32, 2, 3])?;
        device.run(scale(&values, 7), 3)?;
        assert_eq!(values.read()?, [7, 14, 21]);
        // Several times the memory of the device, one after the other: what was
        // dropped is given out again, or back to the driver.
        let part = (device.info().memory / 10) as usize;
        for round in 0..40 {
            let buffer = device.buffer::<u8>(part + round * (part / 100))?;
            assert_eq!(buffer.slice(..4).read()?, [0; 4]);
            buffer.slice(..4).write(&[1; 4])?;
        }
    }
    Ok(())
}

/// Fills an array of the most bytes that a kernel can have, and adds it up from its
/// end.
#[kernel]
fn table(out: &mut [u32]) {
    let i = Grid::id().x;
    let mut multiples = [0u32; 16384];
    for n in 0..16384u32 {
        multiples[n] = n * (i + 1);
    }
    let mut sum = 0u32;
    for n in 0..16384u32 {
        sum += multiples[16383 - n];
    }
    out[i] = sum;
}

#[test]
fn arrays_can_be_as_large_as_the_target_says() -> mibri::Result<()> {
    assert_eq!(Target::gpu(true, true).arrays, 16384 * 4);
    for (kind, _) in backends() {
        let device = Device::with_backend(kind, DeviceOptions::default())?;
        let out = device.buffer::<u32>(50_000)?;
        device.run(table(&out), 50_000)?;
        let expected: Vec<u32> = (1..=50_000u32).map(|i| i.wrapping_mul(16383 * 16384 / 2)).collect();
        assert_eq!(out.read()?, expected, "{kind}");
    }
    Ok(())
}

struct Stray;

/// A kernel that writes far outside of its buffer, as only one that is built by hand
/// can.
fn stray(out: &Buffer<u64>) -> Invocation {
    Invocation::new::<Stray>().write(out).body(|| {
        Builder::with(|builder| {
            let out = builder.parameter(Parameter::Buffer { stride: 8, writable: true });
            let id = builder.compute(Operation::Id(Axis::X));
            let far = builder.constant(Scalar::U32, 0xffff_ff00);
            let index = builder.binary(BinaryOp::Add, id, far);
            let value = builder.constant(Scalar::U64, 1);
            // SAFETY: every index of the kernel is inside.
            unsafe { builder.set_unchecked(true) };
            builder.store(out, index, 0, value);
            // SAFETY: this only turns the checks on again.
            unsafe { builder.set_unchecked(false) };
        });
    })
}

/// The device is lost for the whole process afterwards, so this runs alone.
#[test]
#[ignore = "makes the GPU fault"]
fn a_device_that_failed_is_lost_for_everybody() -> mibri::Result<()> {
    for (kind, _) in backends() {
        let (device, other) = (
            Device::with_backend(kind, DeviceOptions::default())?,
            Device::with_backend(kind, DeviceOptions::default())?,
        );
        let (values, others) = (device.buffer_from(&[1u64, 2, 3])?, other.buffer_from(&[1u32, 2, 3])?);
        // The fault shows at the latest when something waits for the work.
        let started = device.run(stray(&values), 3);
        let waited = device.wait();
        println!("{started:?}, {waited:?}");
        assert!(matches!(started.and(waited), Err(Error::DeviceLost(_))));
        // From then on everything fails with the same error, and nothing waits.
        assert!(matches!(values.read(), Err(Error::DeviceLost(_))));
        assert!(matches!(values.write(&[4, 5, 6]), Err(Error::DeviceLost(_))));
        assert!(matches!(device.buffer::<u32>(4), Err(Error::DeviceLost(_))));
        assert!(matches!(device.run(stray(&values), 3), Err(Error::DeviceLost(_))));
        assert!(matches!(device.wait(), Err(Error::DeviceLost(_))));
        assert!(matches!(other.run(scale(&others, 3), 3), Err(Error::DeviceLost(_))));
        assert!(matches!(others.read(), Err(Error::DeviceLost(_))));
        if let Some(info) = Device::list_of(kind).first() {
            assert!(Device::open(info, DeviceOptions::default()).is_err());
        }
    }
    Ok(())
}
