//! The work that is measured, as kernels and in plain Rust.

use mibri::Result;
use mibri::algorithm::{Matrix, Order, Reduce, Sort};
use mibri::prelude::*;

#[kernel]
pub fn saxpy(a: f32, x: &[f32], y: &[f32], out: &mut [f32]) {
    let i = Grid::id().x;
    out[i] = a * x[i] + y[i];
}

/// The sum of the squares of each row of `width` numbers, with eight sums at once.
#[kernel]
pub fn squares(values: &[f32], out: &mut [f32], width: u32) {
    let row = Grid::id().x;
    let mut sums = [0.0f32; 8];
    for i in 0..width / 8 {
        #[unroll]
        for lane in 0..8u32 {
            let value = values[row * width + i * 8 + lane];
            sums[lane] += value * value;
        }
    }
    let mut sum = 0.0f32;
    #[unroll]
    for lane in 0..8u32 {
        sum += sums[lane];
    }
    out[row] = sum;
}

/// How many steps a point of the plane takes to leave the circle of radius 2.
#[kernel]
pub fn mandelbrot(out: &mut Image<u32>) {
    let id = Grid::id();
    let x0 = id.x as f32 / out.width() as f32 * 3.0 - 2.0;
    let y0 = id.y as f32 / out.height() as f32 * 2.0 - 1.0;
    let (mut x, mut y, mut steps) = (0.0f32, 0.0f32, 0u32);
    while steps < 200 && x * x + y * y <= 4.0 {
        (x, y) = (x * x - y * y + x0, 2.0 * x * y + y0);
        steps += 1;
    }
    out.set(id.x, id.y, steps);
}

/// A mix of the bits of each number (the finalizer of MurmurHash3).
#[kernel]
pub fn hash(values: &[u32], out: &mut [u32]) {
    let i = Grid::id().x;
    let mut h = values[i];
    h ^= h >> 16;
    h *= 0x85eb_ca6b;
    h ^= h >> 13;
    h *= 0xc2b2_ae35;
    h ^= h >> 16;
    out[i] = h;
}

/// One piece of work, with the size that it is measured at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Work {
    Saxpy,
    Squares,
    Mandelbrot,
    Hash,
    Sum,
    Sort,
    Product,
}

impl Work {
    pub const fn all() -> [Self; 7] {
        [Self::Saxpy, Self::Squares, Self::Mandelbrot, Self::Hash, Self::Sum, Self::Sort, Self::Product]
    }

    /// The numbers that the work is measured with.
    pub const fn size(self) -> u32 {
        match self {
            Self::Saxpy | Self::Hash | Self::Sum => 1 << 24,
            Self::Squares | Self::Sort => 1 << 22,
            Self::Mandelbrot => 1 << 10,
            Self::Product => 1 << 9,
        }
    }

    /// Does the work on a device once, and gives a function that does it again
    /// and returns a number that depends on every result.
    pub fn run(self, device: &Device, size: u32) -> Result<Box<dyn Fn() -> Result<f64>>> {
        let device = device.clone();
        let count = size as usize;
        let again: Box<dyn Fn() -> Result<f64>> = match self {
            Self::Saxpy => {
                let x = device.buffer_from(&(0..count).map(|i| i as f32).collect::<Vec<_>>())?;
                let y = device.buffer_from(&(0..count).map(|i| (i % 3) as f32).collect::<Vec<_>>())?;
                let out = device.buffer::<f32>(count)?;
                Box::new(move || {
                    device.run(saxpy(0.5, &x, &y, &out), size)?;
                    Ok(out.slice(count - 1..).read()?[0] as f64)
                })
            }
            Self::Squares => {
                let width = 256.min(size);
                let values = device.buffer_from(&(0..count).map(|i| (i % 7) as f32).collect::<Vec<_>>())?;
                let out = device.buffer::<f32>(count / width as usize)?;
                Box::new(move || {
                    device.run(squares(&values, &out, width), size / width)?;
                    Ok(out.read()?.iter().map(|value| *value as f64).sum())
                })
            }
            Self::Mandelbrot => {
                let out = Image::<u32>::new(&device, size, size)?;
                Box::new(move || {
                    device.run(mandelbrot(&out), out.size())?;
                    Ok(out.read()?.iter().map(|steps| *steps as f64).sum())
                })
            }
            Self::Hash => {
                let values = device.buffer_from(&(0..size).collect::<Vec<_>>())?;
                let out = device.buffer::<u32>(count)?;
                Box::new(move || {
                    device.run(hash(&values, &out), size)?;
                    Ok(out.slice(count - 1..).read()?[0] as f64)
                })
            }
            Self::Sum => {
                let values = device.buffer_from(&Self::floats(count))?;
                Box::new(move || Ok(Reduce::sum(&values)? as f64))
            }
            Self::Sort => {
                let source = device.buffer_from(&Self::keys(count))?;
                let keys = device.buffer::<u32>(count)?;
                Box::new(move || {
                    keys.copy_from(&source)?;
                    Sort::sort(&keys, Order::Ascending)?;
                    Ok(keys.slice(count / 3..count / 3 + 1).read()?[0] as f64)
                })
            }
            Self::Product => {
                let a = device.buffer_from(&Self::floats(count * count))?;
                let c = device.buffer::<f32>(count * count)?;
                Box::new(move || {
                    Matrix::product(&a, [size, size], &a, [size, size], &c)?;
                    Ok(c.read()?.iter().map(|value| *value as f64).sum())
                })
            }
        };
        again()?;
        Ok(again)
    }

    /// Small whole numbers, whose sums are exact in any order.
    fn floats(count: usize) -> Vec<f32> {
        (0..count).map(|i| (i % 5) as f32 - 2.0).collect()
    }

    /// Numbers without an order.
    fn keys(count: usize) -> Vec<u32> {
        (0..count as u32).map(|i| i.wrapping_mul(0x9e37_79b9).rotate_left(13) ^ i).collect()
    }

    /// The same work in plain Rust on one thread, as a function to call again.
    pub fn plain(self) -> Box<dyn FnMut() -> f64> {
        let count = self.size() as usize;
        match self {
            Self::Saxpy => {
                let x: Vec<f32> = (0..count).map(|i| i as f32).collect();
                let y: Vec<f32> = (0..count).map(|i| (i % 3) as f32).collect();
                let mut out = vec![0.0f32; count];
                Box::new(move || {
                    for ((out, x), y) in out.iter_mut().zip(&x).zip(&y) {
                        *out = 0.5 * x + y;
                    }
                    out[count - 1] as f64
                })
            }
            Self::Squares => {
                let values: Vec<f32> = (0..count).map(|i| (i % 7) as f32).collect();
                let mut out = vec![0.0f32; count / 256];
                Box::new(move || {
                    for (out, row) in out.iter_mut().zip(values.as_chunks::<256>().0) {
                        let mut sums = [0.0f32; 8];
                        for values in row.as_chunks::<8>().0 {
                            for (sum, value) in sums.iter_mut().zip(values) {
                                *sum += value * value;
                            }
                        }
                        *out = sums.iter().sum();
                    }
                    out.iter().map(|value| *value as f64).sum()
                })
            }
            Self::Mandelbrot => Box::new(move || {
                let mut sum = 0.0;
                for py in 0..count {
                    for px in 0..count {
                        let x0 = px as f32 / count as f32 * 3.0 - 2.0;
                        let y0 = py as f32 / count as f32 * 2.0 - 1.0;
                        let (mut x, mut y, mut steps) = (0.0f32, 0.0f32, 0u32);
                        while steps < 200 && x * x + y * y <= 4.0 {
                            (x, y) = (x * x - y * y + x0, 2.0 * x * y + y0);
                            steps += 1;
                        }
                        sum += steps as f64;
                    }
                }
                sum
            }),
            Self::Hash => {
                let values: Vec<u32> = (0..count as u32).collect();
                let mut out = vec![0u32; count];
                Box::new(move || {
                    for (out, value) in out.iter_mut().zip(&values) {
                        let mut h = *value;
                        h ^= h >> 16;
                        h = h.wrapping_mul(0x85eb_ca6b);
                        h ^= h >> 13;
                        h = h.wrapping_mul(0xc2b2_ae35);
                        h ^= h >> 16;
                        *out = h;
                    }
                    out[count - 1] as f64
                })
            }
            Self::Sum => {
                let values = Self::floats(count);
                Box::new(move || {
                    let mut sums = [0.0f32; 8];
                    for group in values.as_chunks::<8>().0 {
                        sums.iter_mut().zip(group).for_each(|(sum, value)| *sum += value);
                    }
                    sums.iter().sum::<f32>() as f64
                })
            }
            Self::Sort => {
                let source = Self::keys(count);
                Box::new(move || {
                    let mut keys = source.clone();
                    keys.sort_unstable();
                    keys[count / 3] as f64
                })
            }
            Self::Product => {
                let a = Self::floats(count * count);
                Box::new(move || {
                    let mut c = vec![0.0f32; count * count];
                    for (c, row) in c.chunks_exact_mut(count).zip(a.chunks_exact(count)) {
                        for (factor, b) in row.iter().zip(a.chunks_exact(count)) {
                            c.iter_mut().zip(b).for_each(|(c, b)| *c += factor * b);
                        }
                    }
                    c.iter().map(|value| *value as f64).sum()
                })
            }
        }
    }
}
