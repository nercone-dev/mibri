//! What is Metal's own: its limits, and kernels that come with the program as
//! source.
#![cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]

use mibri::backend::Backend;
use mibri::backend::idle::IdleBackend;
use mibri::backend::metal::MetalBackend;
use mibri::compile::Format;
use mibri::compile::c::Writer;
use mibri::precompile::Code;
use mibri::prelude::*;
use mibri::support::Support;
use mibri::{Engine, Engines, Error, Precompiled};
use std::sync::{Arc, Mutex};

/// The GPU, or `None` on a machine without one.
fn device(options: DeviceOptions) -> Option<Device> {
    let info = Device::list_of(BackendKind::Metal).into_iter().next()?;
    Some(Device::open(&info, options).expect("a GPU that is listed opens"))
}

struct Sum;

/// A kernel that adds up the elements of as many buffers as it is given.
fn sum(inputs: &[Buffer<u32>], out: &Buffer<u32>) -> Invocation {
    let count = inputs.len();
    let invocation = Invocation::new::<Sum>().constant(&count);
    let invocation = inputs.iter().fold(invocation, |invocation, input| invocation.read(input));
    invocation.write(out).body(move || {
        let inputs: Vec<View<u32>> = (0..count).map(|_| Support::view()).collect();
        let out = Support::view_mut::<u32>();
        let i = Grid::id().x;
        let mut total = Support::lift(0u32);
        for input in inputs {
            total += input.get(i);
        }
        out.set(i, total);
    })
}

#[test]
fn a_kernel_takes_thirty_buffers_and_no_more() -> mibri::Result<()> {
    let Some(device) = device(DeviceOptions::default()) else { return Ok(()) };
    let inputs = (0..30u32).map(|number| device.buffer_from(&[number + 1, 100 * number]));
    let inputs = inputs.collect::<mibri::Result<Vec<_>>>()?;
    let out = device.buffer::<u32>(2)?;
    device.run(sum(&inputs[..29], &out), 2)?;
    assert_eq!(out.read()?, [(1..=29).sum::<u32>(), 100 * (0..29).sum::<u32>()]);
    let refused = device.run(sum(&inputs, &out), 2);
    assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
    Ok(())
}

#[kernel]
fn widen(values: &mut [f64]) {
    let i = Grid::id().x;
    values[i] *= 2.0;
}

#[kernel]
fn count(counters: &mut [u64]) {
    counters.atomic_add(0, 1);
}

#[test]
fn what_a_gpu_lacks_is_refused_as_its_info_says() -> mibri::Result<()> {
    let Some(device) = device(DeviceOptions::default()) else { return Ok(()) };
    assert!(!device.info().float64 && !device.info().atomic64);
    let doubles = device.buffer_from(&[1.5f64])?;
    assert!(matches!(device.run(widen(&doubles), 1), Err(Error::Unavailable(_))));
    assert_eq!(doubles.read()?, [1.5]);
    let counters = device.buffer_from(&[7u64])?;
    assert!(matches!(device.run(count(&counters), 100), Err(Error::Unavailable(_))));
    assert_eq!(counters.read()?, [7]);
    Ok(())
}

#[kernel]
fn scale(values: &mut [u32], #[constant] factor: u32) {
    let i = Grid::id().x;
    values[i] *= factor;
}

#[test]
fn kernels_come_with_the_program_as_source() -> mibri::Result<()> {
    let Some(first) = device(DeviceOptions::default()) else { return Ok(()) };
    // What a build script does: the kernel that a device of this kind is asked
    // for, written without the device.
    let info = first.info().clone();
    let target = MetalBackend::open(&info, DeviceOptions::default())?.target().clone();
    let kernels = Arc::new(Mutex::new(Vec::new()));
    let idle = Device::from_backend(Box::new(IdleBackend::new(info, target, kernels.clone())));
    idle.run(scale(&idle.buffer::<u32>(1)?, 3), 1)?;
    let kernel = kernels.lock().expect("no thread panicked").pop().expect("the device was asked for the kernel");
    let source = Writer::msl(&kernel)?;
    assert_eq!(source, Writer::msl(&kernel)?, "the source depends on the kernel alone");
    let table = vec![(Format::MSL.fingerprint(&kernel).0, Code::Bytes(source.leak().as_bytes()))];
    let precompiled: &'static Precompiled = {
        // SAFETY: the table holds what the kernels were written to.
        Box::leak(Box::new(unsafe { Precompiled::new(table.leak()) }))
    };

    let options = DeviceOptions {
        engines: Engines::only(Engine::Precompiled),
        precompiled: vec![precompiled],
        ..DeviceOptions::default()
    };
    let device = device(options).expect("the GPU is still there");
    let values = device.buffer_from(&[1u32, 2, 3])?;
    device.run(scale(&values, 3), 3)?;
    assert_eq!(values.read()?, [3, 6, 9]);
    // Another constant makes another kernel, which did not come with the program.
    let refused = device.run(scale(&values, 4), 3);
    assert!(matches!(refused, Err(Error::Compile(_))), "{refused:?}");
    assert_eq!(values.read()?, [3, 6, 9]);
    Ok(())
}

#[test]
fn source_that_metal_refuses_is_passed_over() -> mibri::Result<()> {
    let Some(first) = device(DeviceOptions::default()) else { return Ok(()) };
    let info = first.info().clone();
    let target = MetalBackend::open(&info, DeviceOptions::default())?.target().clone();
    let kernels = Arc::new(Mutex::new(Vec::new()));
    let idle = Device::from_backend(Box::new(IdleBackend::new(info, target, kernels.clone())));
    idle.run(scale(&idle.buffer::<u32>(1)?, 5), 1)?;
    let kernel = kernels.lock().expect("no thread panicked").pop().expect("the device was asked for the kernel");
    let table =
        vec![(Format::MSL.fingerprint(&kernel).0, Code::Bytes(b"kernel void mibri_kernel() { this is no source; }"))];
    let precompiled: &'static Precompiled = {
        // SAFETY: the table holds what the kernels were written to.
        Box::leak(Box::new(unsafe { Precompiled::new(table.leak()) }))
    };

    // Alone it is an error, which names what Metal said.
    let options = DeviceOptions {
        engines: Engines::only(Engine::Precompiled),
        precompiled: vec![precompiled],
        ..DeviceOptions::default()
    };
    let device = self::device(options).expect("the GPU is still there");
    let values = device.buffer_from(&[1u32, 2, 3])?;
    match device.run(scale(&values, 5), 3) {
        Err(Error::Compile(reason)) => assert!(reason.contains("this"), "{reason}"),
        other => panic!("not refused: {other:?}"),
    }
    assert_eq!(values.read()?, [1, 2, 3]);

    // With the other engines the kernel is compiled when it is first used.
    let options = DeviceOptions { precompiled: vec![precompiled], ..DeviceOptions::default() };
    let device = self::device(options).expect("the GPU is still there");
    let values = device.buffer_from(&[1u32, 2, 3])?;
    device.run(scale(&values, 5), 3)?;
    assert_eq!(values.read()?, [5, 10, 15]);
    Ok(())
}
