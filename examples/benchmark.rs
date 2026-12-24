//! Measures what each device of this machine reaches.
//!
//! ```bash
//! cargo run --release --example benchmark
//! ```

use mibri::algorithm::{MatMul, Operation, Reduce, Scan, Sort};
use mibri::half::f16;
use mibri::prelude::*;
use mibri::{Commands, DeviceOptions, Result};
use std::time::Instant;

struct Benchmark {
    device: Device,
}

impl Benchmark {
    /// Seconds a list of commands takes: the best of several runs, the first
    /// of which compiles the kernels.
    fn time(&self, record: impl Fn(&mut Commands) -> Result<()>) -> Result<f64> {
        let mut best = f64::INFINITY;
        for _ in 0..6 {
            let mut commands = self.device.commands();
            record(&mut commands)?;
            let start = Instant::now();
            commands.submit()?.wait()?;
            best = best.min(start.elapsed().as_secs_f64());
        }
        Ok(best)
    }

    fn report(name: &str, amount: f64, unit: &str, seconds: f64) {
        println!("  {name:<28} {:>10.1} {unit}  ({:.3} ms)", amount / seconds, seconds * 1e3);
    }

    fn run(&self) -> Result<()> {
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

        let n = 1024u32;
        let [x, y, z] = [(); 3].map(|()| self.device.buffer_from(&vec![0.5f32; (n * n) as usize]));
        let (x, y, z) = (x?, y?, z?);
        let operations = 2.0 * (n as f64).powi(3) * 1e-9;
        let seconds = self.time(|commands| MatMul::new(n, n, n).record(commands, &x, &y, &z))?;
        Self::report("matrices, 1024 x 1024, f32", operations, "GFLOPS", seconds);
        if self.device.info().float16 {
            let halves = vec![f16::from_f32(0.5); (n * n) as usize];
            let (x, y) = (self.device.buffer_from(&halves)?, self.device.buffer_from(&halves)?);
            let seconds = self.time(|commands| MatMul::new(n, n, n).record(commands, &x, &y, &z))?;
            Self::report("matrices, 1024 x 1024, f16", operations, "GFLOPS", seconds);
        }

        let descriptor = TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1920, 1080).target();
        let target = self.device.texture(descriptor)?;
        let depth = TextureDescriptor::new(TextureFormat::Depth32Float, 1920, 1080).target();
        let depth = self.device.texture(depth)?;
        let triangles = 200_000u32;
        let seconds = self.time(|commands| {
            let targets = Targets::new(&target, Load::Clear([0.0; 4])).depth(&depth, Load::Clear(1.0));
            commands.render(&targets, |pass| {
                pass.draw(scattered(), shaded(), DrawState::default().depth(), 0..triangles * 3, 0..1)
            })?;
            Ok(())
        })?;
        Self::report("200 k triangles, 1080p", triangles as f64 * 1e-6, "M/s   ", seconds);
        Ok(())
    }
}

#[kernel]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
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

#[function]
fn random(seed: u32) -> f32 {
    let mut x = seed * 747796405u32 + 2891336453u32;
    x = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u32;
    ((x >> 22) ^ x) as f32 / 4294967296.0
}

#[vertex]
fn scattered() -> (Float4, Float3) {
    let vertex = Vertex::index();
    let triangle = vertex / 3;
    let x = random(triangle * 4) * 2.0 - 1.0 + (random(vertex * 2 + 1000000) - 0.5) * 0.03;
    let y = random(triangle * 4 + 1) * 2.0 - 1.0 + (random(vertex * 2 + 1000001) - 0.5) * 0.05;
    let color = float3(random(triangle), random(triangle + 7), random(triangle + 13));
    (float4(x, y, random(triangle * 4 + 2), 1.0), color)
}

#[fragment]
fn shaded(#[input] color: Float3) -> Float4 {
    color.extend(1.0)
}

fn main() -> Result<()> {
    for info in Device::list() {
        println!("{}: {}", info.backend, info.name);
        let device = Device::open(&info, DeviceOptions::default())?;
        Benchmark { device }.run()?;
    }
    Ok(())
}
