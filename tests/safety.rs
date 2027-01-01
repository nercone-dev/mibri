//! Safe code reaches no memory that is not its own, and gets errors for what means
//! nothing.
#![forbid(unsafe_code)]

mod common;

use common::Devices;
use mibri::ir::{Access, Builder, Operation, Scalar, Value};
use mibri::prelude::*;
use mibri::{Error, Result};
use std::ops::Bound;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[kernel]
fn next<T: Number>(source: &[T], out: &mut [T]) {
    let i = Grid::id().x;
    out[i] = source[i] + T::from_f64(1.0);
}

#[test]
fn an_empty_slice_reads_as_zeros_wherever_it_lies() -> Result<()> {
    let device = Devices::tested();
    let out = device.buffer::<u32>(4)?;
    for length in [1usize, 4096, 1 << 20, 1 << 24] {
        let source = device.buffer::<u32>(length)?;
        source.fill(9)?;
        for at in [0, length / 2, length] {
            device.run(next(&source.slice(at..at), &out), 4)?;
            assert_eq!(out.read()?, [1; 4], "{at} of {length}");
        }
    }
    Ok(())
}

/// A load that claims to need no check.
fn forged(buffer: u32, index: Expr<u32>) -> Expr<u32> {
    let access = Access { buffer, index: index.value(), displacement: 0, offset: 0, checked: false };
    let load = Operation::Load { access, scalar: Scalar::U32, volatile: false };
    Expr::from_value(Builder::with(|builder| builder.compute(load)))
}

#[kernel]
fn reads_forged(source: &[u32], out: &mut [u32], far: u32) {
    out[0] = forged(0, far) + source[0];
}

#[test]
fn checks_are_not_left_out_without_unsafe_code() -> Result<()> {
    let device = Devices::tested();
    let source = device.buffer_from(&[1u32, 2, 3, 4])?;
    let out = device.buffer::<u32>(1)?;
    let refused = device.run(reads_forged(&source.slice(..1), &out, 3), 1);
    assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
    assert_eq!(out.read()?, [0]);
    Ok(())
}

#[test]
fn values_of_nowhere_are_refused() -> Result<()> {
    let device = Devices::tested();
    let out = device.buffer::<u32>(1)?;
    let kernel = Invocation::new::<()>().write(&out).body(|| {
        ViewMut::<u32>::parameter().set(0u32, Expr::<u32>::from_value(Value(77)));
    });
    let refused = device.run(kernel, 1);
    assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
    Ok(())
}

#[test]
#[cfg_attr(target_family = "wasm", ignore = "a panic ends a program for WebAssembly")]
fn slices_outside_of_a_buffer_panic() -> Result<()> {
    let buffer = Devices::tested().buffer::<u32>(4)?;
    let panics = |range: (Bound<usize>, Bound<usize>)| catch_unwind(AssertUnwindSafe(|| buffer.slice(range))).is_err();
    for range in [
        (Bound::Included(5), Bound::Unbounded),
        (Bound::Included(0), Bound::Excluded(5)),
        (Bound::Included(0), Bound::Included(4)),
        (Bound::Included(0), Bound::Included(usize::MAX)),
        (Bound::Excluded(usize::MAX), Bound::Unbounded),
        (Bound::Included(3), Bound::Excluded(2)),
    ] {
        assert!(panics(range), "{range:?}");
    }
    assert!(!panics((Bound::Excluded(3), Bound::Unbounded)));
    Ok(())
}

#[test]
fn a_grid_without_an_end_is_an_error() -> Result<()> {
    let device = Devices::processor(mibri::Engine::Interpreter);
    let buffer = device.buffer::<u32>(1)?;
    let refused = device.run(next(&buffer, &device.buffer(1)?), [1 << 31, 1 << 31, 4]);
    assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
    Ok(())
}

#[kernel]
fn sampled(image: &Image<Rgba8>, places: &[f32], out: &mut [f32]) {
    let i = Grid::id().x;
    out[i] = image.sample(Vector2::of(places[i], 0.5)).x;
}

#[test]
fn a_picture_has_colours_everywhere() -> Result<()> {
    let device = Devices::tested();
    let image = Image::from_pixels(&device, 2, 1, &[Rgba8::new(1, 1, 1, 1), Rgba8::new(9, 9, 9, 9)])?;
    let places = [f32::NEG_INFINITY, -3.0e9, 0.0, 0.5, 1.0, 1.5, 2.0, 1.0e6, 3.0e9, f32::INFINITY];
    let out = device.buffer::<f32>(places.len())?;
    device.run(sampled(&image, &device.buffer_from(&places)?, &out), places.len() as u32)?;
    assert_eq!(out.read()?, [1.0, 1.0, 1.0, 1.0, 5.0, 9.0, 9.0, 9.0, 9.0, 9.0]);
    Ok(())
}
