//! Many small pieces of work: what the library itself costs.

use super::Benchmark;
use super::basics::axpy;
use mibri::prelude::*;
use mibri::{DeviceKind, Result};
use std::time::Instant;

impl Benchmark {
    /// Many small pieces of work: what the library itself costs.
    pub(super) fn many(&self) -> Result<()> {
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

        self.many_draws()?;
        self.host_copies()
    }

    fn many_draws(&self) -> Result<()> {
        let count = if self.device.info().kind == DeviceKind::CPU { 1_000 } else { 10_000u32 };
        let mut best = [f64::INFINITY; 2];
        for _ in 0..if self.is_rehearsal { 1 } else { 4 } {
            let times = self.small_draws(count)?;
            best = std::array::from_fn(|i| best[i].min(times[i]));
        }
        let best = if self.is_rehearsal { [f64::INFINITY; 2] } else { best };
        Self::report("small draws", count as f64 * 1e-6, "M/s   ", best[1]);
        Self::report("  of it recording", count as f64 * 1e-6, "M/s   ", best[0]);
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

    /// Copies between the host and the device.
    fn host_copies(&self) -> Result<()> {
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
