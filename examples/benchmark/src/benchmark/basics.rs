//! Single kernels and algorithms.

use super::Benchmark;
use mibri::Result;
use mibri::algorithm::{Operation, Reduce, Scan, Sort};
use mibri::prelude::*;

impl Benchmark {
    /// Single kernels and algorithms on many numbers.
    pub(super) fn basics(&self) -> Result<()> {
        let count = 1usize << 24;
        let a = self.device.buffer_from(&vec![1.0f32; count])?;
        let b = self.device.buffer_from(&vec![2.0f32; count])?;
        let seconds = self.time(|commands| commands.dispatch(axpy(0.5, &a, &b), count as u32).map(|_| ()))?;
        Self::report("axpy, 16 Mi f32", count as f64 * 12e-9, "GB/s  ", seconds);

        let small = count as u32 / 16;
        let seconds = self.time(|commands| commands.dispatch(polynomial(&a), small).map(|_| ()))?;
        Self::report("polynomials, 1 Mi f32", small as f64 * 512e-9, "GFLOPS", seconds);

        let sum = self.device.buffer::<f32>(1)?;
        let seconds = self.time(|commands| Reduce::new(Operation::Sum).record(commands, &a, &sum))?;
        Self::report("sum, 16 Mi f32", count as f64 * 1e-9, "G/s   ", seconds);

        let numbers: Vec<u32> = (0..count as u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let numbers = self.device.buffer_from(&numbers)?;
        let seconds = self.time(|commands| Scan::inclusive(Operation::Sum).record(commands, &numbers, &numbers))?;
        Self::report("running sums, 16 Mi u32", count as f64 * 1e-9, "G/s   ", seconds);

        let part = numbers.slice(..1 << 20);
        let seconds = self.time(|commands| Sort::ascending().record(commands, &part))?;
        Self::report("sort, 1 Mi u32", (1 << 20) as f64 * 1e-6, "M/s   ", seconds);
        Ok(())
    }
}

#[kernel]
pub(super) fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Global::id().x;
    y[i] = a * x[i] + y[i];
}

#[kernel]
fn polynomial(values: &mut [f32]) {
    let i = Global::id().x;
    let x = values[i];
    let mut a = x;
    let mut b = x + 1.0;
    #[unroll]
    for _ in 0..128 {
        a = a * x + 0.5;
        b = b * x + 0.25;
    }
    values[i] = (a + b) * 1.0e-9;
}
