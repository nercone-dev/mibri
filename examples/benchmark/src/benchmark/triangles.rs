//! Triangles all over a target.

use super::Benchmark;
use mibri::Result;
use mibri::prelude::*;

impl Benchmark {
    pub(super) fn triangles(&self) -> Result<()> {
        const TRIANGLES: u32 = 200_000;
        let target = |format| self.device.texture(TextureDescriptor::new(format, 1920, 1080).target());
        let (color, depth) = (target(TextureFormat::RGBA8Unorm)?, target(TextureFormat::Depth32Float)?);
        self.measure("200 k triangles, 1080p", TRIANGLES as f64 * 1e-6, "M/s", |commands| {
            let targets = Targets::new(&color, Load::Clear([0.0; 4])).depth(&depth, Load::Clear(1.0));
            let state = DrawState::default().depth();
            commands.render(&targets, |pass| pass.draw(scattered(), shaded(), state, 0..TRIANGLES * 3, 0..1))?;
            Ok(())
        })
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
