//! Kernels against the same work written by hand in Rust, on one thread: what the code alone costs.

use super::Benchmark;
use mibri::prelude::*;
use mibri::{BackendKind, Result};
use std::hint::black_box;

impl Benchmark {
    /// Only for processors. Build with `RUSTFLAGS="-Ctarget-feature=+avx2,+fma,+f16c"` on x86-64: Mibri
    /// uses these instructions wherever they are, and Rust only if it is told to.
    pub(super) fn handwritten(&self) -> Result<()> {
        if self.device.info().backend != BackendKind::CPU {
            return Ok(());
        }
        self.dots()?;
        self.bodies()?;
        self.sparse()?;
        self.bins()?;
        self.hashes()
    }

    /// Measures a kernel on one thread, and what does the same without Mibri.
    fn against<T: Element + PartialEq>(
        &self,
        name: &str,
        out: &Buffer<T>,
        kernel: impl Fn() -> Invocation,
        size: impl Into<Dispatch>,
        mut by_hand: impl FnMut(&mut [T]),
        is_near: impl Fn(&T, &T) -> bool,
    ) -> Result<()> {
        let mut commands = self.alone.commands();
        commands.dispatch(kernel(), size)?;
        if self.is_rehearsal {
            return commands.submit().map(|_| ());
        }
        let plan = commands.finish();
        let mut expected = vec![T::zeroed(); out.len()];
        let times = Self::alternate::<2, { Self::ROUNDS }>(Self::WARMING, |mode| {
            if mode == 0 {
                return plan.submit()?.wait();
            }
            by_hand(black_box(&mut expected));
            Ok(())
        })?;
        assert!(out.read()?.iter().zip(&expected).all(|(a, b)| is_near(a, b)), "wrong results of {name}");
        let [kernel, by_hand] = times.map(|times| times[Self::ROUNDS / 2]);
        println!("  {name:<31} {kernel:>8.3} ms, by hand {by_hand:>8.3} ms, {:.2} times", kernel / by_hand);
        Ok(())
    }

    fn noise(count: usize) -> Vec<f32> {
        (0..count as u32).map(|i| (i.wrapping_mul(2654435761) >> 8) as f32 / (1 << 23) as f32 - 1.0).collect()
    }

    fn is_close(a: &f32, b: &f32) -> bool {
        (a - b).abs() <= 1e-3 * (1.0 + b.abs())
    }

    /// Dot products of rows, as attention needs them.
    fn dots(&self) -> Result<()> {
        const WIDTH: usize = 512;
        const ROWS: usize = 2048;
        let (rows, vector) = (Self::noise(WIDTH * ROWS), Self::noise(WIDTH));
        let (a, b) = (self.alone.buffer_from(&rows)?, self.alone.buffer_from(&vector)?);
        let out = self.alone.buffer::<f32>(ROWS)?;
        let by_hand = |out: &mut [f32]| {
            for (out, row) in out.iter_mut().zip(rows.as_chunks::<WIDTH>().0) {
                let mut sums = [0.0f32; 32];
                for (a, b) in row.as_chunks::<32>().0.iter().zip(vector.as_chunks::<32>().0) {
                    for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
                        *sum = a.mul_add(*b, *sum);
                    }
                }
                *out = sums.iter().sum();
            }
        };
        self.against("dot products", &out, || dot(&a, &b, &out), ROWS as u32, by_hand, Self::is_close)
    }

    /// Forces between all pairs of 1,024 bodies.
    fn bodies(&self) -> Result<()> {
        const BODIES: usize = 1024;
        let numbers = Self::noise(4 * BODIES);
        let body = |p: &[f32; 4]| Float4::new(p[0], p[1], p[2], p[3]);
        let bodies: Vec<_> = numbers.as_chunks::<4>().0.iter().map(body).collect();
        let from = self.alone.buffer_from(&bodies)?;
        let out = self.alone.buffer::<Float4>(BODIES)?;
        let by_hand = |out: &mut [Float4]| {
            for (out, own) in out.iter_mut().zip(&bodies) {
                let [x, y, z, _] = own.0;
                let mut force = [0.0f32; 3];
                for other in &bodies {
                    let away = [other.0[0] - x, other.0[1] - y, other.0[2] - z];
                    let square = away[0] * away[0] + away[1] * away[1] + away[2] * away[2] + 0.01;
                    let pull = other.0[3] / (square * square.sqrt());
                    force.iter_mut().zip(away).for_each(|(force, away)| *force += away * pull);
                }
                *out = Float4::new(force[0], force[1], force[2], 0.0);
            }
        };
        let is_close = |a: &Float4, b: &Float4| a.0.iter().zip(&b.0).all(|(a, b)| Self::is_close(a, b));
        self.against("forces of 1,024 bodies", &out, || attract(&from, &out), BODIES as u32, by_hand, is_close)
    }

    /// A sparse matrix times a vector: rows of different lengths, read through a list of places.
    fn sparse(&self) -> Result<()> {
        const ROWS: u32 = 1 << 16;
        let mix = |i: u32| i.wrapping_mul(2654435761) >> 7;
        let mut starts = vec![0u32];
        starts.extend((0..ROWS).scan(0, |end, row| {
            *end += 4 + mix(row) % 24;
            Some(*end)
        }));
        let columns: Vec<u32> = (0..starts[ROWS as usize]).map(|i| mix(i) % ROWS).collect();
        let (values, vector) = (Self::noise(columns.len()), Self::noise(ROWS as usize));
        let [a, b] = [&starts, &columns].map(|numbers| self.alone.buffer_from(numbers));
        let [c, d] = [&values, &vector].map(|numbers| self.alone.buffer_from(numbers));
        let (a, b, c, d) = (a?, b?, c?, d?);
        let out = self.alone.buffer::<f32>(ROWS as usize)?;
        let by_hand = |out: &mut [f32]| {
            for (out, ends) in out.iter_mut().zip(starts.windows(2)) {
                let row = ends[0] as usize..ends[1] as usize;
                let products = columns[row.clone()].iter().zip(&values[row]).map(|(at, x)| vector[*at as usize] * x);
                *out = products.sum();
            }
        };
        self.against("sparse matrix x vector", &out, || multiply(&a, &b, &c, &d, &out), ROWS, by_hand, Self::is_close)
    }

    /// How often each byte occurs. (Both add to what they counted before, and run equally often.)
    fn bins(&self) -> Result<()> {
        const BYTES: u32 = 4 << 20;
        let bytes: Vec<u8> = (0..BYTES).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let from = self.alone.buffer_from(&bytes)?;
        let out = self.alone.buffer_from(&[0u32; 256])?;
        let by_hand = |out: &mut [u32]| {
            let mut tables = [[0u32; 256]; 4];
            for four in bytes.as_chunks::<4>().0 {
                tables.iter_mut().zip(four).for_each(|(table, byte)| table[*byte as usize] += 1);
            }
            for (bin, out) in out.iter_mut().enumerate() {
                *out += tables.iter().map(|table| table[bin]).sum::<u32>();
            }
        };
        self.against("histogram, 4 MiB", &out, || histogram(&from, &out), BYTES, by_hand, |a, b| a == b)
    }

    /// A checksum of each page.
    fn hashes(&self) -> Result<()> {
        const WORDS: usize = 1024;
        const PAGES: usize = 1024;
        let words: Vec<u32> = (0..(WORDS * PAGES) as u32).map(|i| i.wrapping_mul(747796405)).collect();
        let from = self.alone.buffer_from(&words)?;
        let out = self.alone.buffer::<u32>(PAGES)?;
        let by_hand = |out: &mut [u32]| {
            for (out, page) in out.iter_mut().zip(words.as_chunks::<WORDS>().0) {
                *out = page.iter().fold(1, |hash, word| (hash ^ word).wrapping_mul(0x85eb_ca77).rotate_left(13));
            }
        };
        self.against("hashes of 1,024 pages", &out, || hash(&from, &out), PAGES as u32, by_hand, |a, b| a == b)
    }
}

#[kernel(workgroup = 1)]
fn dot(rows: &[f32], vector: &[f32], out: &mut [f32]) {
    let (row, width) = (Global::id().x, vector.len());
    let mut sum = 0.0f32;
    Language::any_order(|| {
        for i in 0..width {
            sum += rows[row * width + i] * vector[i];
        }
    });
    out[row] = sum;
}

#[kernel(workgroup = 1)]
fn attract(bodies: &[Float4], out: &mut [Float4]) {
    let own = bodies[Global::id().x].xyz();
    let mut force = float3(0.0, 0.0, 0.0);
    for j in 0..bodies.len() {
        let other = bodies[j];
        let away = other.xyz() - own;
        let square = away.dot(away) + 0.01;
        force += away * (other.w / (square * square.sqrt()));
    }
    out[Global::id().x] = float4(force.x, force.y, force.z, 0.0);
}

#[kernel]
fn multiply(starts: &[u32], columns: &[u32], values: &[f32], vector: &[f32], out: &mut [f32]) {
    let row = Global::id().x;
    let mut sum = 0.0f32;
    for i in starts[row]..starts[row + 1] {
        sum += values[i] * vector[columns[i]];
    }
    out[row] = sum;
}

#[kernel]
fn histogram(bytes: &[u8], bins: &mut [u32]) {
    bins[bytes[Global::id().x] as u32].atomic_add(1);
}

#[kernel(workgroup = 1)]
fn hash(words: &[u32], out: &mut [u32]) {
    let page = Global::id().x;
    let mut hash = 1u32;
    for i in 0..1024u32 {
        hash = (hash ^ words[page * 1024 + i]) * 0x85eb_ca77;
        hash = hash << 13 | hash >> 19;
    }
    out[page] = hash;
}
