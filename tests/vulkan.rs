//! What is Vulkan's own: the checks of its validation layer, kernels with more
//! buffers than other interfaces bind, and kernels that come with the program as
//! SPIR-V.
#![cfg(all(feature = "vulkan", any(windows, all(unix, not(target_vendor = "apple")))))]

mod common;

use common::Devices;
use common::random::Comparison;
use mibri::backend::idle::IdleBackend;
use mibri::compile::Format;
use mibri::precompile::Code;
use mibri::prelude::*;
use mibri::support::Support;
use mibri::{Engine, Engines, Error, Precompiled, Profile, Surface, Window};
use std::sync::{Arc, Mutex};

/// The first device of Vulkan, or `None` on a machine without one, or without
/// what the options ask for (the validation layer).
fn device(options: DeviceOptions) -> Option<Device> {
    let info = Device::list_of(BackendKind::Vulkan).into_iter().next()?;
    match Device::open(&info, options) {
        Ok(device) => Some(device),
        Err(Error::Unavailable(_)) => None,
        Err(error) => panic!("a device that is listed opens: {error}"),
    }
}

/// A device whose use of Vulkan the validation layer checks. Whatever the layer
/// reports is an error of the reads and waits that follow.
fn checked() -> Option<Device> {
    device(DeviceOptions { validation: true, ..DeviceOptions::default() })
}

#[kernel]
fn add(values: &mut [u32], amount: u32) {
    let i = Grid::id().x;
    values[i] += amount;
}

#[kernel]
fn mark(marks: &mut [u32]) {
    let (id, size) = (Grid::id(), Grid::size());
    marks[(id.z * size.y + id.y) * size.x + id.x] += id.x + 1;
}

#[kernel]
fn scale(values: &mut [u32], #[constant] factor: u32) {
    let i = Grid::id().x;
    values[i] *= factor;
}

#[test]
fn the_validation_layer_finds_nothing_in_random_kernels() {
    let Some(device) = checked() else { return };
    let wrong = Comparison::check(&device, &Devices::reference(), 0..150);
    assert!(
        wrong.is_empty(),
        "the kernels of these seeds differ from the reference, or the layer complains: {wrong:?}"
    );
    device.wait().expect("the layer has nothing to say");
}

/// Grids that take several dispatches, copies in several pieces, many small
/// runs, and buffers that go while their work is under way.
#[test]
fn the_validation_layer_finds_nothing_in_the_work_of_a_queue() -> mibri::Result<()> {
    let Some(device) = checked() else { return Ok(()) };
    for grid in [[5_000_011u32, 1, 1], [3, 70_001, 1], [2, 1, 70_001]] {
        let marks = device.buffer::<u32>(grid.iter().product::<u32>() as usize)?;
        device.run(mark(&marks), grid)?;
        let wrong = marks.read()?.into_iter().zip(0u32..).position(|(mark, place)| mark != place % grid[0] + 1);
        assert_eq!(wrong, None, "a grid of {grid:?}");
    }
    // 80 MiB: more than one piece of a copy.
    let length = 20usize << 20;
    let large = device.buffer_from(&(0..length as u32).collect::<Vec<_>>())?;
    for round in 0..3000 {
        device.run(add(&large.slice(round..round + 16), 1), 16)?;
        if round % 500 == 0 {
            large.slice(round..round + 2).write(&[7, 7])?;
            drop(device.buffer_from(&[round as u32; 1000])?);
        }
    }
    let values = large.read()?;
    // The last runs reach these elements three times, twice, once and not at all.
    assert_eq!(values[3012..3016], [3015; 4]);
    // What was written after the run that reached an element first stays, and
    // later runs add to it.
    assert_eq!(values[2500..2502], [7, 8]);
    assert_eq!(values[length - 1], length as u32 - 1);
    device.run(add(&device.buffer::<u32>(1 << 20)?, 1), 1 << 20)?;
    device.wait()
}

#[kernel]
fn shade(target: &mut Image<Rgba8>, frame: u32) {
    let id = Grid::id();
    let part = |value: Expr<u32>| (value & 255).cast::<u8>();
    target.set(id.x, id.y, Vector4::of(part(id.x + frame), part(id.y), part(frame), 255));
}

/// Shows frames of changing sizes, with work before, after and beside each.
fn frames(device: &Device, surface: &mut Surface, count: u32) -> mibri::Result<()> {
    let values = device.buffer::<u32>(1000)?;
    std::thread::scope(|scope| {
        let beside = scope.spawn(|| (0..count).try_for_each(|_| device.run(add(&values, 1), 1000)));
        let mut image = Image::new(device, 1, 1)?;
        for frame in 0..count {
            // Now and then a new size, in between the same one again.
            if frame % 7 == 0 {
                image = Image::new(device, 1 + frame * 13 % 500, 1 + frame * 29 % 300)?;
            }
            device.run(shade(&image, frame), image.size())?;
            surface.show(&image)?;
            device.run(shade(&image, 0), image.size())?;
            if frame % 50 == 0 {
                assert_eq!(image.read()?[0], Rgba8::new(0, 0, 0, 255));
            }
        }
        beside.join().expect("the thread did not panic")
    })?;
    assert_eq!(values.read()?, [count; 1000]);
    device.wait()
}

/// What the layer says when a device goes, after the last read or wait, is only in
/// the standard error stream. So this test runs itself once more, and looks there.
#[test]
fn the_validation_layer_finds_nothing_in_the_frames_of_a_window() -> mibri::Result<()> {
    const INSIDE: &str = "MIBRI_FRAMES";
    if std::env::var_os(INSIDE).is_none() {
        let name = "the_validation_layer_finds_nothing_in_the_frames_of_a_window";
        let program = std::env::current_exe().expect("the test is a program");
        let mut again = std::process::Command::new(program);
        let output = again.args(["--exact", name, "--nocapture"]).env(INSIDE, "1").output().expect("the test runs");
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && !errors.contains("validation layer"), "{errors}");
        return Ok(());
    }
    for vsync in [true, false] {
        for surface_last in [true, false] {
            let Some(device) = checked() else { return Ok(()) };
            // SAFETY: there is no window.
            let mut surface = match unsafe { Surface::new(&device, Window::Headless, vsync) } {
                Err(Error::Unavailable(_)) => return Ok(()),
                other => other?,
            };
            frames(&device, &mut surface, 300)?;
            // Work of the last frame is still under way when these go.
            let image = Image::new(&device, 640, 480)?;
            device.run(shade(&image, 1), image.size())?;
            surface.show(&image)?;
            if surface_last {
                drop((image, device));
                drop(surface);
            } else {
                drop(surface);
                device.wait()?;
            }
        }
    }
    Ok(())
}

#[test]
fn windows_that_the_system_has_not_are_errors() {
    let Some(device) = checked() else { return };
    let (null, some) = (std::ptr::null_mut(), std::ptr::dangling_mut());
    // SAFETY: nobody looks at a window of another system, or without a handle.
    let open = |window| unsafe { Surface::new(&device, window, true) }.map(drop);
    let other = match cfg!(windows) {
        true => Window::Android { window: some },
        false => Window::Win32 { instance: some, window: some },
    };
    assert!(matches!(open(other), Err(Error::Unavailable(_))));
    assert!(matches!(open(Window::AppKit { view: some }), Err(Error::Unavailable(_))));
    assert!(matches!(open(Window::Wayland { display: null, surface: null }), Err(Error::Invalid(_))));
    device.wait().expect("the layer has nothing to say");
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

/// Buffers are addresses among the arguments, which are as many as a kernel
/// takes: far more than fit the push constants of a device.
#[test]
fn a_kernel_takes_hundreds_of_buffers() -> mibri::Result<()> {
    let Some(device) = device(DeviceOptions::default()) else { return Ok(()) };
    for count in [1u32, 17, 400] {
        let inputs = (0..count).map(|number| device.buffer_from(&[number, 1, 1000 + number]));
        let inputs = inputs.collect::<mibri::Result<Vec<_>>>()?;
        let out = device.buffer::<u32>(3)?;
        device.run(sum(&inputs, &out), 3)?;
        let numbers = (0..count).sum::<u32>();
        assert_eq!(out.read()?, [numbers, count, 1000 * count + numbers]);
    }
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
fn every_device_runs_what_its_info_says() -> mibri::Result<()> {
    for info in Device::list_of(BackendKind::Vulkan) {
        let device = Device::open(&info, DeviceOptions::default())?;
        let doubles = device.buffer_from(&[1.5f64])?;
        match device.run(widen(&doubles), 1) {
            Ok(()) => assert!(info.float64, "{info:?}"),
            Err(error) => assert!(!info.float64 && matches!(error, Error::Unavailable(_)), "{info:?}: {error}"),
        }
        assert_eq!(doubles.read()?, [if info.float64 { 3.0 } else { 1.5 }], "{info:?}");
        let counters = device.buffer_from(&[7u64])?;
        match device.run(count(&counters), 100) {
            Ok(()) => assert!(info.atomic64, "{info:?}"),
            Err(error) => assert!(!info.atomic64 && matches!(error, Error::Unavailable(_)), "{info:?}: {error}"),
        }
        assert_eq!(counters.read()?, [if info.atomic64 { 107 } else { 7 }], "{info:?}");
    }
    Ok(())
}

/// What a build script does: the kernel that a device of this kind is asked for,
/// written without the device.
fn compiled(
    invocation: impl FnOnce(&Device) -> mibri::Result<Invocation>,
    bytes: Option<&'static [u8]>,
) -> mibri::Result<&'static Precompiled> {
    let profile = Profile::vulkan(true, true);
    let kernels = Arc::new(Mutex::new(Vec::new()));
    let idle = Device::from_backend(Box::new(IdleBackend::new(profile.info, profile.target, kernels.clone())));
    idle.run(invocation(&idle)?, 1)?;
    let kernel = kernels.lock().expect("no thread panicked").pop().expect("the device was asked for the kernel");
    let module = Format::SPIRV.write(&kernel, "")?;
    assert_eq!(module, Format::SPIRV.write(&kernel, "")?, "the module depends on the kernel alone");
    let table = vec![(Format::SPIRV.fingerprint(&kernel).0, Code::Bytes(bytes.unwrap_or(module.leak())))];
    // SAFETY: the table holds what the kernel was written to.
    Ok(Box::leak(Box::new(unsafe { Precompiled::new(table.leak()) })))
}

#[test]
fn kernels_come_with_the_program_as_modules() -> mibri::Result<()> {
    let precompiled = compiled(|idle| Ok(scale(&idle.buffer::<u32>(1)?, 3)), None)?;
    let options = DeviceOptions {
        engines: Engines::only(Engine::Precompiled),
        precompiled: vec![precompiled],
        ..DeviceOptions::default()
    };
    let Some(device) = device(options) else { return Ok(()) };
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
fn bytes_that_are_no_module_are_passed_over() -> mibri::Result<()> {
    // Not a whole number of words. (What only looks like a module is the driver's
    // to judge, and Vulkan lets it do anything with one that is wrong.)
    let precompiled = compiled(|idle| Ok(scale(&idle.buffer::<u32>(1)?, 5)), Some(b"no words"[..7].as_ref()))?;
    let options = DeviceOptions {
        engines: Engines::only(Engine::Precompiled),
        precompiled: vec![precompiled],
        ..DeviceOptions::default()
    };
    let Some(device) = device(options) else { return Ok(()) };
    let values = device.buffer_from(&[1u32, 2, 3])?;
    let refused = device.run(scale(&values, 5), 3);
    assert!(matches!(refused, Err(Error::Compile(_))), "{refused:?}");

    // With the other engines the kernel is compiled when it is first used.
    let Some(device) = self::device(DeviceOptions { precompiled: vec![precompiled], ..DeviceOptions::default() })
    else {
        return Ok(());
    };
    let values = device.buffer_from(&[1u32, 2, 3])?;
    device.run(scale(&values, 5), 3)?;
    assert_eq!(values.read()?, [5, 10, 15]);
    Ok(())
}
