//! End-to-end work with user kernels, including a variable-size byte stream.

use super::Benchmark;
use mibri::algorithm::{Operation, RunLength, Scan, over_opaque};
use mibri::prelude::*;
use mibri::{Commands, Result};
use std::time::Instant;

impl Benchmark {
    /// Interleave alternatives so a clock or temperature change does
    /// not systematically favor the last implementation.
    fn latency<const N: usize>(&self, cases: [(&str, Commands); N]) -> Result<()> {
        if self.is_rehearsal {
            for (_, commands) in cases {
                commands.submit()?;
            }
            return Ok(());
        }
        let plans = cases.map(|(name, commands)| (name, commands.finish()));
        let mut samples = [[0.0; 101]; N];
        for i in 0..111 {
            for j in 0..N {
                let mode = (i + j) % N;
                let start = Instant::now();
                plans[mode].1.submit()?.wait()?;
                if i >= 10 {
                    samples[mode][i - 10] = start.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        for ((name, _), mut times) in plans.into_iter().zip(samples) {
            times.sort_by(f64::total_cmp);
            println!("  {name:<31} median {:.3} ms, p95 {:.3} ms", times[50], times[95]);
        }
        Ok(())
    }

    pub(super) fn workloads(&self) -> Result<()> {
        self.composite()?;
        self.runs()?;
        self.transfers()
    }

    /// Straight alpha over an opaque background, each pixel a packed word.
    fn composite(&self) -> Result<()> {
        const PIXELS: u32 = 1920 * 1080;
        let layer = |seed: u32| (0..PIXELS).map(|i| i.wrapping_mul(seed)).collect::<Vec<_>>();
        let (front, back) = (layer(2654435761), layer(747796405));
        let (a, b) = (self.device.buffer_from(&front)?, self.device.buffer_from(&back)?);
        let first = self.device.buffer::<u32>(PIXELS as usize)?;
        let second = self.device.buffer::<u32>(PIXELS as usize)?;
        let mut plain = self.device.commands();
        let mut packed = self.device.commands();
        plain.dispatch(over(&a, &b, &first), PIXELS)?;
        packed.dispatch(packed_over(&a, &b, &second), PIXELS)?;
        self.latency([("1080p alpha composite", plain), ("1080p over_opaque", packed)])?;
        if !self.is_rehearsal {
            for out in [first, second] {
                for ((&x, &y), pixel) in front.iter().zip(&back).zip(out.read()?) {
                    let alpha = x >> 24;
                    let mut expected = 0xff000000;
                    for shift in [0, 8, 16] {
                        let (a, b) = ((x >> shift) & 255, (y >> shift) & 255);
                        expected |= ((a * alpha + b * (255 - alpha) + 127) / 255) << shift;
                    }
                    assert_eq!(pixel, expected);
                }
            }
        }
        Ok(())
    }

    /// Run-length encoding of a byte mask. A prefix sum assigns each run
    /// its slot. The decoder reads the stored starts and bytes only.
    fn runs(&self) -> Result<()> {
        const SIZE: usize = 4 << 20;
        let mut bytes = Vec::with_capacity(SIZE);
        let mut starts = Vec::new();
        while bytes.len() < SIZE {
            let i = starts.len() as u32;
            starts.push(bytes.len() as u32);
            let length = 1 + (i.wrapping_mul(2654435761) >> 26) as usize;
            bytes.resize((bytes.len() + length).min(SIZE), i as u8);
        }
        let input = self.device.buffer_from(&bytes)?;
        let indices = self.device.buffer::<u32>(SIZE)?;
        let offsets = self.device.buffer::<u32>(SIZE)?;
        let values = self.device.buffer::<u8>(SIZE)?;
        let mut encode = self.device.commands();
        encode.dispatch(mark(&input, &indices), SIZE as u32)?;
        Scan::inclusive(Operation::Sum).record(&mut encode, &indices, &indices)?;
        encode.dispatch(pack(&input, &indices, &offsets, &values), SIZE as u32)?;
        let other_offsets = self.device.buffer::<u32>(SIZE)?;
        let other_values = self.device.buffer::<u8>(SIZE)?;
        let runs = self.device.buffer::<u32>(1)?;
        let mut compact = self.device.commands();
        RunLength::encode(&mut compact, &input, &other_offsets, &other_values, &runs)?;
        self.latency([("RLE encode, 4 MiB", encode), ("RunLength encode, 4 MiB", compact)])?;

        let count = starts.len();
        if !self.is_rehearsal {
            assert_eq!(indices.slice(SIZE - 1..).read()?, [count as u32]);
            assert_eq!(runs.read()?, [count as u32]);
            for (positions, data) in [(&offsets, &values), (&other_offsets, &other_values)] {
                assert!(positions.slice(..count).read()? == starts);
                assert!(data.slice(..count).read()?.into_iter().enumerate().all(|(i, v)| v == i as u8));
            }
        }
        let first = self.device.buffer::<u8>(SIZE)?;
        let second = self.device.buffer::<u8>(SIZE)?;
        let mut plain = self.device.commands();
        let mut compact = self.device.commands();
        plain.dispatch(expand(&offsets.slice(..count), &values.slice(..count), &first), count as u32)?;
        RunLength::decode(&mut compact, &other_offsets.slice(..count), &other_values.slice(..count), &second)?;
        self.latency([("RLE decode, 4 MiB", plain), ("RunLength decode, 4 MiB", compact)])?;
        if !self.is_rehearsal {
            assert!(first.read()? == bytes);
            assert!(second.read()? == bytes);
        }
        Ok(())
    }

    /// A lossless screen update. A rectangle changes in a 1080p frame.
    /// The stream contains the runs of the difference from the previous
    /// frame. Only the decoder has to know how many runs were produced.
    pub(super) fn delta(&self) -> Result<()> {
        const PIXELS: u32 = 1920 * 1080;
        let frame: Vec<_> = (0..PIXELS).map(|i| i.wrapping_mul(747796405) | 0xff000000).collect();
        let previous = self.device.buffer_from(&frame)?;
        let mut frame = frame;
        for row in 440..536 {
            for x in 720..976 {
                frame[row * 1920 + x] = 0xff56789a;
            }
        }
        let current = self.device.buffer_from(&frame)?;
        let residual = self.device.buffer::<u32>(frame.len())?;
        // At most one run per changed byte and one gap per row.
        let capacity = (256 * 4 + 1) * 96 + 1;
        let starts = self.device.buffer::<u32>(capacity)?;
        let bytes = self.device.buffer::<u8>(capacity)?;
        let count = self.device.buffer::<u32>(1)?;
        let mut encode = self.device.commands();
        encode.dispatch(difference(&current, &previous, &residual), PIXELS)?;
        RunLength::encode(&mut encode, &residual.cast()?, &starts, &bytes, &count)?;
        self.latency([("1080p frame delta encode", encode)])?;
        let runs = if self.is_rehearsal { capacity } else { count.read()?[0] as usize };
        assert!(runs > 0 && runs <= capacity);
        let decoded = self.device.buffer::<u32>(frame.len())?;
        let restored = self.device.buffer::<u32>(frame.len())?;
        let mut decode = self.device.commands();
        RunLength::decode(&mut decode, &starts.slice(..runs), &bytes.slice(..runs), &decoded.cast()?)?;
        decode.dispatch(difference(&decoded, &previous, &restored), PIXELS)?;
        self.latency([("1080p frame delta decode", decode)])?;
        if !self.is_rehearsal {
            assert!(restored.read()? == frame);
            println!("  {} bytes in the frame, {} bytes in the delta with count", frame.len() * 4, 5 * runs + 4);
        }
        Ok(())
    }

    /// Adjacent regions as submitted by a tiled renderer or file reader.
    fn transfers(&self) -> Result<()> {
        const SIZE: usize = 4 << 20;
        let data: Vec<_> = (0..SIZE).map(|i| (i ^ (i >> 12)) as u8).collect();
        let input = self.device.buffer_from(&data)?;
        let output = self.device.buffer::<u8>(SIZE)?;
        let mut commands = self.device.commands();
        for start in (0..SIZE).step_by(4096) {
            commands.copy(&input.slice(start..start + 4096), &output.slice(start..start + 4096))?;
        }
        self.latency([("1024 adjacent 4 KiB copies", commands)])?;
        if !self.is_rehearsal {
            assert!(output.read()? == data);
        }
        Ok(())
    }
}

#[kernel]
fn packed_over(front: &[u32], back: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = over_opaque(front[i], back[i]);
}

#[kernel]
fn over(front: &[u32], back: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    let (x, y) = (front[i], back[i]);
    let alpha = x >> 24;
    let mut pixel = 0xff000000u32;
    #[unroll]
    for shift in [0u32, 8, 16] {
        let (a, b) = ((x >> shift) & 255, (y >> shift) & 255);
        pixel |= ((a * alpha + b * (255 - alpha) + 127) / 255) << shift;
    }
    out[i] = pixel;
}

#[kernel]
fn mark(input: &[u8], indices: &mut [u32]) {
    let i = Global::id().x;
    indices[i] = if i == 0 || input[i] != input[i - 1] { 1u32 } else { 0u32 };
}

#[kernel]
fn pack(input: &[u8], indices: &[u32], offsets: &mut [u32], values: &mut [u8]) {
    let i = Global::id().x;
    let run = indices[i];
    if i == 0 || indices[i - 1] != run {
        offsets[run - 1] = i;
        values[run - 1] = input[i];
    }
}

#[kernel]
fn expand(offsets: &[u32], values: &[u8], output: &mut [u8]) {
    let run = Global::id().x;
    let end = if run + 1 < offsets.len() { offsets[run + 1] } else { output.len() };
    let value = values[run];
    for i in offsets[run]..end {
        output[i] = value;
    }
}

#[kernel]
fn difference(a: &[u32], b: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = a[i] ^ b[i];
}
