//! Frames of a video.

use super::Benchmark;
use mibri::Result;
use mibri::algorithm::{Luma, PixelOrder, RunLength};
use mibri::prelude::*;

impl Benchmark {
    pub(super) fn video(&self) -> Result<()> {
        self.luma()?;
        self.delta()
    }

    /// One camera frame. Compare a layout-specific kernel with Luma, and
    /// measure the same operation including host transfers separately.
    fn luma(&self) -> Result<()> {
        const WIDTH: u32 = 1920;
        const HEIGHT: u32 = 1080;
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
        let times = Self::alternate::<3, { Self::ROUNDS }>(Self::WARMING, |mode| {
            let has_transfers = mode == 2;
            if has_transfers {
                input.write(&frame)?;
            }
            let plan = if mode == 0 { &custom } else { &fused };
            plan.submit()?.wait()?;
            if has_transfers {
                output.read_into(&mut host)?;
            }
            Ok(())
        })?;
        assert!(host == expected);
        println!("  1080p BGRA over white to luma, {} frames", Self::ROUNDS);
        for (name, times) in ["handwritten", "Luma", "Luma with upload and readback"].into_iter().zip(times) {
            Self::report_latency(name, &times);
        }
        Ok(())
    }

    /// A lossless screen update. A rectangle changes in a 1080p frame.
    /// The stream contains the runs of the difference from the previous
    /// frame. Only the decoder has to know how many runs were produced.
    fn delta(&self) -> Result<()> {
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

#[kernel]
fn difference(a: &[u32], b: &[u32], out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = a[i] ^ b[i];
}
