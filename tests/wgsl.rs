//! Kernels as WGSL: what the translator promises about its source, which needs no
//! device. What the source computes is tested in a browser (`.docs/testing.md`).
#![cfg(feature = "webgpu")]

use mibri::backend::idle::IdleBackend;
use mibri::compile::Format;
use mibri::compile::wgsl::Writer;
use mibri::ir::Kernel;
use mibri::prelude::*;
use mibri::{Error, Profile, Result};
use std::sync::{Arc, Mutex};

/// The kernels that `work` asks a device of WebGPU for.
fn recorded(work: impl FnOnce(&Device) -> Result<()>) -> Result<Vec<Kernel>> {
    let (profile, kernels) = (Profile::webgpu(), Arc::new(Mutex::new(Vec::new())));
    work(&Device::from_backend(Box::new(IdleBackend::new(profile.info, profile.target, kernels.clone()))))?;
    let kernels = std::mem::take(&mut *kernels.lock().expect("no thread panics"));
    Ok(kernels)
}

/// The source of the kernel without the definitions before it.
fn body(source: &str) -> &str {
    &source[source.find("@group").expect("a module has bindings")..]
}

#[kernel]
fn invert(source: &Image<Rgba8>, target: &mut Image<Rgba8>) {
    let id = Grid::id();
    let pixel = source.get(id.x, id.y);
    target.set(id.x, id.y, Vector4::of(255 - pixel.x, 255 - pixel.y, 255 - pixel.z, pixel.w));
}

#[test]
fn a_pixel_is_stored_as_one_word() -> Result<()> {
    let kernels = recorded(|device| {
        let (source, target) = (Image::new(device, 2, 2)?, Image::new(device, 2, 2)?);
        device.run(invert(&source, &target), [2, 2])
    })?;
    let source = Writer::write(&kernels[0])?;
    let body = body(&source);
    assert!(!body.contains("atomic"), "{body}");
    assert_eq!(body.matches("m1[").count(), 1, "{body}");
    Ok(())
}

#[kernel]
fn red(target: &mut Image<Rgba8>, value: u8) {
    let id = Grid::id();
    let mut pixel = target.get(id.x, id.y);
    pixel.x = value;
    target.set(id.x, id.y, pixel);
}

#[kernel]
fn bytes(target: &mut [u8]) {
    let i = Grid::id().x;
    target[i] = i as u8;
}

/// Neighbours share a word, which only atomic operations change in parts.
#[test]
fn a_byte_alone_is_stored_with_atomic_operations() -> Result<()> {
    let kernels = recorded(|device| device.run(bytes(&device.buffer(8)?), 8))?;
    let source = Writer::write(&kernels[0])?;
    assert!(source.contains("array<atomic<u32>>") && !body(&source).contains("m0[o0"), "{source}");
    let kernels = recorded(|device| device.run(red(&Image::new(device, 2, 2)?, 7), [2, 2]))?;
    Writer::write(&kernels[0])?;
    Ok(())
}

#[kernel]
fn add(a: &[u32], b: &[u32], out: &mut [u32]) {
    let i = Grid::id().x;
    out[i] = a[i] + b[i];
}

/// WebGPU refuses memory that is bound twice, once of it for writing.
#[test]
fn buffers_in_one_memory_have_one_binding() -> Result<()> {
    let kernels = recorded(|device| device.run(add(&device.buffer(4)?, &device.buffer(4)?, &device.buffer(4)?), 4))?;
    let kernel = &kernels[0];
    let apart = Writer::write(kernel)?;
    assert_eq!((apart.matches("var<storage, read>").count(), apart.matches("var<storage, read_write>").count()), (2, 1), "{apart}");
    assert_eq!(apart, Writer::write_shared(kernel, &[0, 1, 2])?);
    assert_eq!(Writer::writable(kernel, &[0, 1, 2]), [false, false, true]);
    let shared = Writer::write_shared(kernel, &[0, 1, 0])?;
    assert_eq!((shared.matches("var<storage, read>").count(), shared.matches("var<storage, read_write>").count()), (1, 1), "{shared}");
    assert_eq!(Writer::writable(kernel, &[0, 1, 0]), [true, false]);
    assert!(matches!(Writer::write_shared(kernel, &[0, 1]), Err(Error::Invalid(_))));
    Ok(())
}

#[kernel]
fn halve(values: &mut [f64]) {
    let i = Grid::id().x;
    values[i] = values[i] * 0.5;
}

#[test]
fn what_wgsl_lacks_is_refused() {
    let refused = recorded(|device| device.run(halve(&device.buffer(4)?), 4));
    assert!(matches!(refused, Err(Error::Unavailable(_) | Error::Invalid(_))), "{refused:?}");
}

/// A build script may run on another machine than the one that compared it.
#[test]
fn a_kernel_gives_the_same_source_each_time() -> Result<()> {
    let record = || recorded(|device| device.run(add(&device.buffer(4)?, &device.buffer(4)?, &device.buffer(4)?), 4));
    let (first, second) = (record()?, record()?);
    assert_eq!(Format::WGSL.write(&first[0], "")?, Format::WGSL.write(&second[0], "")?);
    assert_eq!(Format::WGSL.fingerprint(&first[0]), Format::WGSL.fingerprint(&second[0]));
    Ok(())
}
