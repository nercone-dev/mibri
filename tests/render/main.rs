//! Triangles become pixels as the rasterization chapter of the Vulkan
//! specification says.

mod blending;
#[path = "../common/mod.rs"]
mod common;
mod coverage;
mod depth;
mod draws;
mod passes;
mod shaders;

use common::{Devices, Random};
use mibri::ir::TextureModel;
use mibri::prelude::*;
use mibri::{Access, AddressMode, Device, Error, Filter, Result, bytemuck};

/// A picture as numbers.
struct Picture {
    width: u32,
    pixels: Vec<Float4>,
}

impl Picture {
    const FORMAT: TextureFormat = TextureFormat::RGBA32Float;

    fn target(device: &Device, width: u32, height: u32) -> Texture {
        device.texture(TextureDescriptor::new(Self::FORMAT, width, height).target()).unwrap()
    }

    /// A depth for each pixel of such a target.
    fn depth(device: &Device, width: u32, height: u32) -> Texture {
        device.texture(TextureDescriptor::new(TextureFormat::Depth32Float, width, height).target()).unwrap()
    }

    fn read(texture: &Texture) -> Self {
        let bytes = texture.read(0).unwrap();
        let pixels = Picture::numbers(&bytes);
        Self { width: texture.descriptor().width, pixels }
    }

    /// The bytes of texels or depths as the numbers that they are.
    fn numbers<T: Element>(bytes: &[u8]) -> Vec<T> {
        bytes.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect()
    }

    fn at(&self, x: u32, y: u32) -> [f32; 4] {
        self.pixels[(y * self.width + x) as usize].0
    }

    #[track_caller]
    fn expect(&self, expected: impl Fn(u32, u32) -> [f32; 4], tolerance: f32) {
        for (i, found) in (0u32..).zip(&self.pixels) {
            let (x, y) = (i % self.width, i / self.width);
            let expected = expected(x, y);
            let near = found.0.iter().zip(expected).all(|(a, b)| (a - b).abs() <= tolerance);
            assert!(near, "pixel {x}, {y}: {:?}, not {expected:?}", found.0);
        }
    }
}

const BLACK: Load<[f32; 4]> = Load::Clear([0.0; 4]);

#[vertex]
fn plain(corners: &[Float4]) -> Float4 {
    corners[Vertex::index()]
}

#[fragment]
fn fill(color: Float4) -> Float4 {
    color
}

/// Clip-space corners of places in pixels.
fn corners(size: [u32; 2], places: &[[f32; 2]], z: f32, w: f32) -> Vec<Float4> {
    let clip = |v: f32, size: u32| v / size as f32 * 2.0 - 1.0;
    places.iter().map(|[x, y]| Vector([clip(*x, size[0]) * w, -clip(*y, size[1]) * w, z * w, w])).collect()
}

/// A triangle that covers all of a target.
fn whole(size: [u32; 2]) -> Vec<Float4> {
    let [width, height] = size.map(|length| length as f32 * 2.0);
    corners(size, &[[0.0, 0.0], [width, 0.0], [0.0, height]], 0.5, 1.0)
}

/// Draws one pass, and submits it.
fn render(device: &Device, targets: &Targets<'_>, record: impl FnOnce(&mut Pass<'_>) -> Result<()>) {
    let mut commands = device.commands();
    commands.render(targets, record).unwrap();
    commands.submit().unwrap();
}

fn draw(device: &Device, target: &Texture, corners: &[Float4], color: [f32; 4], state: DrawState) {
    let buffer = device.buffer_from(corners).unwrap();
    render(device, &Targets::new(target, Load::Keep), |pass| {
        pass.draw(plain(&buffer), fill(Vector(color)), state, 0..corners.len() as u32, 0..1)
    });
}

fn clear(device: &Device, target: &Texture, color: [f32; 4]) {
    render(device, &Targets::new(target, Load::Clear(color)), |_| Ok(()));
}

#[vertex]
fn numbered(corners: &[Float4]) -> (Float4, u32) {
    let i = Vertex::index();
    (corners[i], i / 3)
}

#[fragment]
fn show_number(#[input] number: u32) -> Float4 {
    float4(number as f32, 0.0, 0.0, 1.0)
}
