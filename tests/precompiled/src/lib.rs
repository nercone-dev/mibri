//! Kernels that the build script compiles, and that the tests run.

use mibri::prelude::*;

/// The random kernels of the seeds below this number are compiled with the tests.
pub const SEEDS: u64 = 400;

/// The same for machine code for a GPU of AMD.
pub const HIP_SEEDS: u64 = 20;

#[kernel]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Grid::id().x;
    y[i] = a * x[i] + y[i];
}

#[kernel]
pub fn power<T: Integer>(values: &mut [T], #[constant] exponent: u32) {
    let i = Grid::id().x;
    let base = values[i];
    let mut result = base;
    #[unroll]
    for _ in 1..exponent {
        result *= base;
    }
    values[i] = result;
}

/// What a program does with its device, with all the kernels that it will need.
pub fn rehearse(device: &Device) -> mibri::Result<()> {
    let x = device.buffer::<f32>(4)?;
    device.run(axpy(1.0, &x, &x), 4)?;
    device.run(power(&device.buffer::<u16>(4)?, 3), 4)?;
    device.run(power(&device.buffer::<i64>(4)?, 5), 4)
}
