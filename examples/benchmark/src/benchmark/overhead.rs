//! Many small pieces of work: what the library itself costs.

use super::Benchmark;
use super::basics::axpy;
use mibri::prelude::*;
use mibri::{DeviceKind, Result};
use std::time::Instant;

impl Benchmark {
    pub(super) fn overhead(&self) -> Result<()> {
        let values = self.device.buffer_from(&[1.0f32; 64])?;
        self.measure("one small dispatch", 1e-3, "k/s", |commands| {
            commands.dispatch(axpy(0.5, &values, &values), 64).map(|_| ())
        })?;
        // (As many in a rehearsal: many draws together have kernels of their own.)
        let draws = if self.device.info().kind == DeviceKind::CPU { 1_000 } else { 10_000 };
        if self.is_rehearsal {
            return self.small_draws(draws).map(|_| ());
        }
        self.many_dispatches("10 k dispatches, in order", 1)?;
        self.many_dispatches("10 k dispatches, apart", 15)?;
        self.report_recorded("small draws", draws, || self.small_draws(draws))?;
        self.host_copies()
    }

    /// Many dispatches of the same kernel, which write to so many buffers in turn.
    fn many_dispatches(&self, name: &str, targets: usize) -> Result<()> {
        const COUNT: u32 = 10_000;
        let from = self.device.buffer_from(&[1.0f32; 64])?;
        let to: Vec<_> = (0..targets).map(|_| self.device.buffer_from(&[1.0f32; 64])).collect::<Result<_>>()?;
        self.report_recorded(name, COUNT, || {
            let start = Instant::now();
            let mut commands = self.device.commands();
            for i in 0..COUNT as usize {
                commands.dispatch(axpy(0.5, &from, &to[i % targets]), 64)?;
            }
            let fence = commands.submit()?;
            let recorded = start.elapsed().as_secs_f64();
            fence.wait()?;
            Ok([recorded, start.elapsed().as_secs_f64()])
        })
    }

    /// Reports the best of some runs, each of which gives the seconds until `count` things
    /// were recorded, and until they were done.
    fn report_recorded(&self, name: &str, count: u32, run: impl Fn() -> Result<[f64; 2]>) -> Result<()> {
        let mut best = [f64::INFINITY; 2];
        for _ in 0..4 {
            let times = run()?;
            best = std::array::from_fn(|i| best[i].min(times[i]));
        }
        let [recorded, done] = best;
        Self::report(name, count as f64 * 1e-6, "M/s", done);
        Self::report("  of it recording", count as f64 * 1e-6, "M/s", recorded);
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
        Self::report("upload, 64 MiB", data.len() as f64 * 1e-9, "GB/s", best[0]);
        Self::report("download, 64 MiB", data.len() as f64 * 1e-9, "GB/s", best[1]);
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
