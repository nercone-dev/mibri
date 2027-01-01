//! Devices that may only run kernels that were compiled with the program: the
//! processor, and the GPUs of the machine.

#[allow(dead_code)]
#[path = "../../common/algorithms.rs"]
mod algorithms;
#[allow(dead_code)]
#[path = "../../common/random.rs"]
mod random;

use mibri::{BackendKind, Device, DeviceOptions, Engine, Engines, Error};
use mibri_precompiled_tests::{HIP_SEEDS, SEEDS, axpy, power};
use random::Comparison;

mibri::precompiled!(static KERNELS);

fn device(engine: Engine) -> Device {
    let options =
        DeviceOptions { engines: Engines::only(engine), precompiled: vec![&KERNELS], ..DeviceOptions::default() };
    Device::with_backend(BackendKind::CPU, options).expect("the processor opens")
}

/// The GPUs of this machine that kernels were compiled for, which may only run
/// those kernels.
fn gpus() -> Vec<Device> {
    let options = || DeviceOptions {
        engines: Engines::only(Engine::Precompiled),
        precompiled: vec![&KERNELS],
        ..DeviceOptions::default()
    };
    let devices = [BackendKind::Metal, BackendKind::Vulkan].into_iter();
    let devices = devices.filter_map(|kind| Device::with_backend(kind, options()).ok());
    // The kernels for Vulkan use `f64` and atomic operations of 64 bits, as the
    // build script asked for: a device without them gets other random kernels.
    let fits = |info: &mibri::DeviceInfo| info.backend != BackendKind::Vulkan || (info.float64 && info.atomic64);
    devices.filter(|device| fits(device.info())).collect()
}

#[test]
fn compiled_kernels_run_on_gpus() -> mibri::Result<()> {
    for device in gpus() {
        let name = &device.info().name;
        let wrong = Comparison::check(&device, &self::device(Engine::Interpreter), 0..SEEDS);
        assert!(wrong.is_empty(), "{name}: these seeds differ from the reference, or were not found: {wrong:?}");
        let x = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
        let y = device.buffer_from(&[10.0f32, 20.0, 30.0])?;
        device.run(axpy(2.0, &x, &y), 3)?;
        assert_eq!(y.read()?, [12.0, 24.0, 36.0], "{name}");
        let values = device.buffer_from(&[1i64, -2, 3])?;
        device.run(power(&values, 5), 3)?;
        assert_eq!(values.read()?, [1, -32, 243], "{name}");
        // Another constant makes another kernel, which the build script never saw.
        let refused = device.run(power(&values, 4), 3);
        assert!(matches!(refused, Err(Error::Compile(_))), "{name}: {refused:?}");
        // Every kernel of the algorithms is found.
        algorithms::Work::run(&device, device.info().float64)?;
    }
    Ok(())
}

/// Machine code for the GPU of AMD that `MIBRI_HIP` named when the tests were built.
/// It starts at once, where HIP would take a fifth of a second for each kernel.
#[test]
fn machine_code_runs_on_gpus_of_amd() -> mibri::Result<()> {
    if option_env!("MIBRI_HIP").is_none() {
        return Ok(());
    }
    let options = DeviceOptions {
        engines: Engines::only(Engine::Precompiled),
        precompiled: vec![&KERNELS],
        ..DeviceOptions::default()
    };
    let device = Device::with_backend(BackendKind::HIP, options)?;
    let y = device.buffer_from(&[10.0f32, 20.0, 30.0])?;
    let begin = std::time::Instant::now();
    device.run(axpy(2.0, &device.buffer_from(&[1.0f32, 2.0, 3.0])?, &y), 3)?;
    assert_eq!(y.read()?, [12.0, 24.0, 36.0]);
    assert!(begin.elapsed().as_millis() < 100, "the kernel took {:?}, as if it was compiled now", begin.elapsed());
    let wrong = Comparison::check(&device, &self::device(Engine::Interpreter), 0..HIP_SEEDS);
    assert!(wrong.is_empty(), "these seeds differ from the reference, or were not found: {wrong:?}");
    Ok(())
}

#[test]
fn compiled_kernels_give_what_the_reference_gives() {
    let wrong = Comparison::check(&device(Engine::Precompiled), &device(Engine::Interpreter), 0..SEEDS);
    assert!(wrong.is_empty(), "the kernels of these seeds differ from the reference, or were not found: {wrong:?}");
}

#[test]
fn compiled_algorithms_give_what_the_reference_gives() -> mibri::Result<()> {
    let (compiled, reference) = (
        algorithms::Work::run(&device(Engine::Precompiled), true)?,
        algorithms::Work::run(&device(Engine::Interpreter), true)?,
    );
    let differing: Vec<usize> = (0..reference.len()).filter(|at| compiled.get(*at) != Some(&reference[*at])).collect();
    assert!(differing.is_empty(), "the results {differing:?} differ from the reference");
    Ok(())
}

#[test]
fn kernels_of_the_macros_are_found() -> mibri::Result<()> {
    let device = device(Engine::Precompiled);
    let x = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
    let y = device.buffer_from(&[10.0f32, 20.0, 30.0])?;
    device.run(axpy(2.0, &x, &y), 3)?;
    assert_eq!(y.read()?, [12.0, 24.0, 36.0]);
    let values = device.buffer_from(&[1i64, -2, 3])?;
    device.run(power(&values, 5), 3)?;
    assert_eq!(values.read()?, [1, -32, 243]);
    Ok(())
}

#[test]
fn a_kernel_that_was_not_compiled_is_refused() -> mibri::Result<()> {
    let device = device(Engine::Precompiled);
    let values = device.buffer_from(&[1i64, -2, 3])?;
    // Another constant makes another kernel, which the build script never saw.
    let refused = device.run(power(&values, 4), 3);
    assert!(matches!(refused, Err(Error::Compile(_))), "{refused:?}");
    assert_eq!(values.read()?, [1, -2, 3]);
    Ok(())
}

/// Prints what the kernel of the seed that `MIBRI_SHOW` names gives on each engine.
#[test]
fn show_results() {
    let Some(seed) = std::env::var("MIBRI_SHOW").ok().and_then(|seed| seed.parse::<u64>().ok()) else { return };
    for engine in [Engine::Interpreter, Engine::Precompiled] {
        let device = device(engine);
        let results = Comparison::run(&device, seed, random::Abilities::of(&device), false);
        println!("{engine:?}: {:x?}", results.map(|results| results[..12].to_vec()));
    }
}
