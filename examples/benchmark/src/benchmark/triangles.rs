//! Triangles all over a target.

use super::Benchmark;
use mibri::Result;
use mibri::prelude::*;

impl Benchmark {
    pub(super) fn triangles(&self) -> Result<()> {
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
