//! What is measured. The build script goes through it, too, to find the kernels.

#[path = "workloads.rs"]
mod workloads;

use mibri::algorithm::{Luma, MatMul, Operation, PixelOrder, Reduce, Scan, Sort};
use mibri::half::f16;
use mibri::prelude::*;
use mibri::{Commands, DeviceKind, Result};
use std::time::Instant;

pub struct Benchmark {
    pub device: Device,
    /// Whether nothing is measured, and everything done once.
    pub is_rehearsal: bool,
}

impl Benchmark {
    /// Seconds a list of commands takes: the best of the runs in a third of a
    /// second, as devices need some work before they are at full speed. The
    /// first run compiles the kernels.
    fn time(&self, record: impl Fn(&mut Commands) -> Result<()>) -> Result<f64> {
        let mut best = f64::INFINITY;
        if self.is_rehearsal {
            let mut commands = self.device.commands();
            record(&mut commands)?;
            commands.submit()?;
            return Ok(best);
        }
        let (first, mut runs) = (Instant::now(), 0);
        while runs < 4 || first.elapsed().as_secs_f64() < 0.3 {
            runs += 1;
            let mut commands = self.device.commands();
            record(&mut commands)?;
            let start = Instant::now();
            commands.submit()?.wait()?;
            best = best.min(start.elapsed().as_secs_f64());
        }
        Ok(best)
    }

    fn report(name: &str, amount: f64, unit: &str, seconds: f64) {
        if seconds == f64::INFINITY {
            return;
        }
        println!("  {name:<28} {:>10.1} {unit}  ({:.3} ms)", amount / seconds, seconds * 1e3);
    }

    /// Products of large matrices, those with a vector, as language models need
    /// for each word, and those with a few columns.
    fn products(&self) -> Result<()> {
        let n = 2048u32;
        let [x, y, z] = [(); 3].map(|()| self.device.buffer_from(&vec![0.5f32; (n * n) as usize]));
        let (x, y, z) = (x?, y?, z?);
        let operations = 2.0 * (n as f64).powi(3) * 1e-9;
        let seconds = self.time(|commands| MatMul::new(n, n, n).record(commands, &x, &y, &z))?;
        Self::report("matrices, 2048 x 2048, f32", operations, "GFLOPS", seconds);
        if self.device.info().float16 {
            let halves = vec![f16::from_f32(0.5); (n * n) as usize];
            let (x, y) = (self.device.buffer_from(&halves)?, self.device.buffer_from(&halves)?);
            let seconds = self.time(|commands| MatMul::new(n, n, n).record(commands, &x, &y, &z))?;
            Self::report("matrices, 2048 x 2048, f16", operations, "GFLOPS", seconds);
        }

        let n = 4096u32;
        let matrix = self.device.buffer_from(&vec![f16::from_f32(0.5); (n * n) as usize])?;
        let vector = self.device.buffer_from(&vec![f16::from_f32(0.5); (n * 16) as usize])?;
        let result = self.device.buffer::<f32>((n * 16) as usize)?;
        let bytes = (n * n) as f64 * 2e-9;
        let seconds = self.time(|commands| MatMul::new(n, n, 1).record(commands, &matrix, &vector, &result))?;
        Self::report("matrix x vector, 4096, f16", bytes, "GB/s  ", seconds);
        let seconds = self.time(|commands| MatMul::new(1, n, n).record(commands, &vector, &matrix, &result))?;
        Self::report("vector x matrix, 4096, f16", bytes, "GB/s  ", seconds);
        let operations = (n * n) as f64 * 16.0 * 2e-9;
        let seconds = self.time(|commands| MatMul::new(n, n, 16).record(commands, &matrix, &vector, &result))?;
        Self::report("matrix x 16 columns, f16", operations, "GFLOPS", seconds);
        let seconds = self.time(|commands| MatMul::new(16, n, n).record(commands, &vector, &matrix, &result))?;
        Self::report("16 rows x matrix, f16", operations, "GFLOPS", seconds);
        let turned = MatMul::new(1, n, n).transposed(false, true);
        let seconds = self.time(|commands| turned.record(commands, &vector, &matrix, &result))?;
        Self::report("vector x transposed, f16", bytes, "GB/s  ", seconds);
        let turned = MatMul::new(16, n, n).transposed(false, true);
        let seconds = self.time(|commands| turned.record(commands, &vector, &matrix, &result))?;
        Self::report("16 rows x transposed, f16", operations, "GFLOPS", seconds);
        Ok(())
    }

    /// Two dependent dispatches per slice and no dependencies between slices.
    /// Measure the end-to-end cost of recording each time versus replaying.
    fn plans(&self) -> Result<()> {
        const CHAINS: usize = 512;
        const LANES: usize = 64;
        let x = self.device.buffer_from(&[1.0f32; LANES])?;
        let y = self.device.buffer_from(&vec![0.0f32; LANES * CHAINS])?;
        let record = || -> Result<Commands> {
            let mut commands = self.device.commands();
            for i in 0..CHAINS {
                let slice = y.slice(i * LANES..(i + 1) * LANES);
                for _ in 0..2 {
                    commands.dispatch(axpy(0.5, &x, &slice), LANES as u32)?;
                }
            }
            Ok(commands)
        };
        if self.is_rehearsal {
            // Only one specialization is needed for either path.
            self.device.run(axpy(0.5, &x, &y), LANES as u32)?;
            return Ok(());
        }
        record()?.submit()?.wait()?;
        let start = Instant::now();
        let plan = record()?.finish();
        let setup = start.elapsed();
        plan.submit()?.wait()?;

        const RUNS: usize = 11;
        let mut times = [(); 2].map(|_| Vec::with_capacity(RUNS));
        for i in 0..RUNS {
            for mode in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                let done = if mode == 0 { record()?.submit()? } else { plan.submit()? };
                done.wait()?;
                times[mode].push(start.elapsed().as_secs_f64());
            }
        }
        assert!(y.read()?.iter().all(|value| *value == (2 + 2 * RUNS) as f32));
        println!(
            "  {CHAINS} chains of two dispatches, {} batches, {:.3} ms to record and schedule",
            plan.batches(),
            setup.as_secs_f64() * 1e3
        );
        for (name, mut samples) in ["record and run", "replay"].into_iter().zip(times) {
            samples.sort_by(f64::total_cmp);
            Self::report(name, (2 * CHAINS) as f64 * 1e-6, "M/s   ", samples[RUNS / 2]);
        }
        Ok(())
    }

    /// One camera frame. Compare a layout-specific kernel with Luma, and
    /// measure the same operation including host transfers separately.
    fn video(&self) -> Result<()> {
        const WIDTH: u32 = 1920;
        const HEIGHT: u32 = 1080;
        const RUNS: usize = 101;
        let pixels = (WIDTH * HEIGHT) as usize;
        let frame: Vec<_> = (0..4 * pixels).map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8).collect();
        let input = self.device.buffer_from(&frame)?;
        let output = self.device.buffer::<u8>(pixels)?;
        let mut custom = self.device.commands();
        custom.dispatch(bgra_luma(&input, &output), WIDTH * HEIGHT)?;
        let mut fused = self.device.commands();
        Luma::new(WIDTH, HEIGHT, PixelOrder::BGRA).over_white().record(&mut fused, &input, &output)?;
        if self.is_rehearsal {
            custom.submit()?;
            fused.submit()?;
            return Ok(());
        }
        let (custom, fused) = (custom.finish(), fused.finish());
        let expected: Vec<u8> = frame
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                let over = |c: u8| 255 - ((255 - c as u32) * p[3] as u32 + 127) / 255;
                ((299 * over(p[2]) + 587 * over(p[1]) + 114 * over(p[0]) + 500) / 1000) as u8
            })
            .collect();
        let mut host = vec![0; pixels];
        for plan in [&custom, &fused] {
            output.write(&vec![0; pixels])?;
            plan.submit()?.wait()?;
            output.read_into(&mut host)?;
            assert!(host == expected);
        }
        let mut times = [[0.0; RUNS]; 3];
        for i in 0..RUNS + 10 {
            for j in 0..3 {
                let mode = (i + j) % 3;
                let start = Instant::now();
                if mode == 2 {
                    input.write(&frame)?;
                }
                let plan = if mode == 0 { &custom } else { &fused };
                plan.submit()?.wait()?;
                if mode == 2 {
                    output.read_into(&mut host)?;
                }
                if i >= 10 {
                    times[mode][i - 10] = start.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        assert!(host == expected);
        println!("  1080p BGRA over white to luma, {RUNS} frames");
        for (name, mut samples) in ["handwritten", "Luma", "Luma with upload and readback"].into_iter().zip(times) {
            samples.sort_by(f64::total_cmp);
            println!("  {name:<31} median {:.3} ms, p95 {:.3} ms", samples[RUNS / 2], samples[95]);
        }
        Ok(())
    }

    /// Many small pieces of work: what the library itself costs.
    fn many(&self) -> Result<()> {
        let values = self.device.buffer_from(&[1.0f32; 64])?;
        let seconds = self.time(|commands| commands.dispatch(axpy(0.5, &values, &values), 64).map(|_| ()))?;
        Self::report("one small dispatch", 1e-3, "k/s   ", seconds);

        let buffers: Vec<_> = (0..16).map(|_| self.device.buffer_from(&[1.0f32; 64])).collect::<Result<_>>()?;
        let count = 10_000;
        let is_real = !self.is_rehearsal;
        for (name, shared) in
            [("10 k dispatches, in order", true), ("10 k dispatches, apart", false)].into_iter().filter(|_| is_real)
        {
            let mut best = [f64::INFINITY; 2];
            for _ in 0..4 {
                let start = Instant::now();
                let mut commands = self.device.commands();
                for i in 0..count {
                    let to = if shared { &buffers[1] } else { &buffers[1 + i % 15] };
                    commands.dispatch(axpy(0.5, &buffers[0], to), 64)?;
                }
                let fence = commands.submit()?;
                best[0] = best[0].min(start.elapsed().as_secs_f64());
                fence.wait()?;
                best[1] = best[1].min(start.elapsed().as_secs_f64());
            }
            Self::report(name, count as f64 * 1e-6, "M/s   ", best[1]);
            Self::report("  of it recording", count as f64 * 1e-6, "M/s   ", best[0]);
        }

        let count = if self.device.info().kind == DeviceKind::CPU { 1_000 } else { 10_000u32 };
        let mut best = [f64::INFINITY; 2];
        for _ in 0..if self.is_rehearsal { 1 } else { 4 } {
            let times = self.small_draws(count)?;
            best = std::array::from_fn(|i| best[i].min(times[i]));
        }
        let best = if self.is_rehearsal { [f64::INFINITY; 2] } else { best };
        Self::report("small draws", count as f64 * 1e-6, "M/s   ", best[1]);
        Self::report("  of it recording", count as f64 * 1e-6, "M/s   ", best[0]);

        if self.is_rehearsal {
            return Ok(());
        }
        let data = vec![1u8; 64 << 20];
        let memory = self.device.buffer::<u8>(data.len())?;
        let mut best = [f64::INFINITY; 2];
        for _ in 0..4 {
            let start = Instant::now();
            memory.write(&data)?;
            self.device.wait()?;
            best[0] = best[0].min(start.elapsed().as_secs_f64());
            let start = Instant::now();
            std::hint::black_box(memory.read()?);
            best[1] = best[1].min(start.elapsed().as_secs_f64());
        }
        Self::report("upload, 64 MiB", data.len() as f64 * 1e-9, "GB/s  ", best[0]);
        Self::report("download, 64 MiB", data.len() as f64 * 1e-9, "GB/s  ", best[1]);
        Ok(())
    }

    /// Seconds until so many draws of a rectangle are recorded, and drawn.
    fn small_draws(&self, count: u32) -> Result<[f64; 2]> {
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1024, 1024).target();
        let target = self.device.texture(descriptor)?;
        let places = self.device.buffer_from(&vec![Float4::new(0.0, 0.0, 0.02, 0.02); 1024])?;
        let start = Instant::now();
        let mut commands = self.device.commands();
        commands.render(&Targets::new(&target, Load::Clear([0.0; 4])), |pass| {
            for i in 0..count {
                let color = Float4::new(0.1, 0.2, 0.3, 0.5);
                let state = DrawState::default().blend(Blend::Over).topology(Topology::TriangleStrip);
                pass.draw(rectangle(&places, i % 1024), plain(color), state, 0..4, 0..1)?;
            }
            Ok(())
        })?;
        let fence = commands.submit()?;
        let recorded = start.elapsed().as_secs_f64();
        fence.wait()?;
        Ok([recorded, start.elapsed().as_secs_f64()])
    }

    /// Whether the program was given this argument.
    pub fn is_asked(what: &str) -> bool {
        std::env::args().skip(1).any(|argument| argument == what)
    }

    /// An argument selects a single benchmark.
    pub fn run(&self) -> Result<()> {
        if Self::is_asked("workloads") {
            return self.workloads();
        }
        if Self::is_asked("video") {
            self.video()?;
            return self.delta();
        }
        if Self::is_asked("plans") {
            return self.plans();
        }
        if Self::is_asked("matrices") {
            return self.products();
        }
        if Self::is_asked("many") {
            return self.many();
        }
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

        self.workloads()?;
        self.video()?;
        self.delta()?;
        self.products()?;
        self.many()?;
        self.plans()?;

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

#[vertex]
fn rectangle(places: &[Float4], place: u32) -> Float4 {
    let corner = Vertex::index();
    let place = places[place];
    float4(place.x + (corner & 1) as f32 * place.z, place.y + (corner >> 1) as f32 * place.w, 0.0, 1.0)
}

#[fragment]
fn plain(color: Float4) -> Float4 {
    color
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

/// A single pass, specialized for tightly packed BGRA, one pixel per lane.
#[kernel]
fn bgra_luma(input: &[u8], out: &mut [u8]) {
    let i = Global::id().x;
    let alpha = input[i * 4 + 3] as u32;
    let white = 255 * (255 - alpha) + 127;
    let red = (input[i * 4 + 2] as u32 * alpha + white) / 255;
    let green = (input[i * 4 + 1] as u32 * alpha + white) / 255;
    let blue = (input[i * 4] as u32 * alpha + white) / 255;
    out[i] = ((299 * red + 587 * green + 114 * blue + 500) / 1000) as u8;
}
