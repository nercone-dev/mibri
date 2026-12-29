//! Single kernels and algorithms on many numbers.

use super::Benchmark;
use mibri::Result;
use mibri::algorithm::{Operation, Reduce, Scan, Sort};
use mibri::prelude::*;

impl Benchmark {
    pub(super) fn basics(&self) -> Result<()> {
        const MANY: u32 = 1 << 24;
        const FEWER: u32 = 1 << 20;
        let a = self.device.buffer_from(&vec![1.0f32; MANY as usize])?;
        let b = self.device.buffer_from(&vec![2.0f32; MANY as usize])?;
        self.measure("axpy, 16 Mi f32", MANY as f64 * 12e-9, "GB/s", |commands| {
            commands.dispatch(axpy(0.5, &a, &b), MANY).map(|_| ())
        })?;
        self.measure("polynomials, 1 Mi f32", FEWER as f64 * 512e-9, "GFLOPS", |commands| {
            commands.dispatch(polynomial(&a), FEWER).map(|_| ())
        })?;

        let sum = self.device.buffer::<f32>(1)?;
        self.measure("sum, 16 Mi f32", MANY as f64 * 1e-9, "G/s", |commands| {
            Reduce::new(Operation::Sum).record(commands, &a, &sum)
        })?;
        let numbers: Vec<u32> = (0..MANY).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let numbers = self.device.buffer_from(&numbers)?;
        self.measure("running sums, 16 Mi u32", MANY as f64 * 1e-9, "G/s", |commands| {
            Scan::inclusive(Operation::Sum).record(commands, &numbers, &numbers)
        })?;
        let part = numbers.slice(..FEWER as usize);
        self.measure("sort, 1 Mi u32", FEWER as f64 * 1e-6, "M/s", |commands| Sort::ascending().record(commands, &part))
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
