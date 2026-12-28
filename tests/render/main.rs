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

use common::Devices;
use mibri::prelude::*;
use mibri::{AddressMode, Device, Filter};

/// A picture as numbers.
struct Picture {
    width: u32,
    pixels: Vec<Float4>,
}

impl Picture {
    fn numbers<T: Element>(bytes: &[u8]) -> Vec<T> {
        bytes.chunks_exact(size_of::<T>()).map(mibri::bytemuck::pod_read_unaligned).collect()
    }

    const FORMAT: TextureFormat = TextureFormat::RGBA32Float;

    fn target(device: &Device, width: u32, height: u32) -> Texture {
        device.texture(TextureDescriptor::new(Self::FORMAT, width, height).target()).unwrap()
    }

    fn read(texture: &Texture) -> Self {
        let bytes = texture.read(0).unwrap();
        let pixels = Picture::numbers(&bytes);
        Self { width: texture.descriptor().width, pixels }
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

fn draw(device: &Device, target: &Texture, corners: &[Float4], color: [f32; 4], state: DrawState) {
    let buffer = device.buffer_from(corners).unwrap();
    let mut commands = device.commands();
    commands
        .render(&Targets::new(target, Load::Keep), |pass| {
            pass.draw(plain(&buffer), fill(Vector(color)), state, 0..corners.len() as u32, 0..1)
        })
        .unwrap();
    commands.submit().unwrap();
}

fn clear(device: &Device, target: &Texture, color: [f32; 4]) {
    let mut commands = device.commands();
    commands.render(&Targets::new(target, Load::Clear(color)), |_| Ok(())).unwrap();
    commands.submit().unwrap();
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

#[repr(C)]
#[derive(Clone, Copy, KernelType)]
struct Passed {
    color: Float3,
    place: Float2,
    number: u32,
    sign: i32,
}

#[fragment]
fn show_passed(#[input] passed: Passed) -> (Float4, Float4, Float4) {
    let place = FragmentInput::position();
    (passed.color.extend(1.0), float4(passed.place.x, passed.place.y, passed.number as f32, passed.sign as f32), place)
}

#[fragment]
fn level(#[input] _number: u32) -> Float4 {
    let at = FragmentInput::position();
    let half = (at.x as f16) * (0.1 as f16);
    float4(Shader::ddx(at.y * 0.1), Shader::ddy(at.x * 0.1), Shader::ddy(half) as f32, 1.0)
}

#[fragment]
fn nothing() {}

#[fragment]
fn together() -> Float4 {
    float4(Subgroup::add(FragmentInput::position().x), 0.0, 0.0, 1.0)
}

#[vertex]
fn moved(corners: &[Float4], shift: Float2) -> (Float4, u32) {
    let corner = corners[Vertex::index()];
    let shift = shift * Vertex::instance() as f32;
    (float4(corner.x + shift.x, corner.y + shift.y, corner.z, corner.w), Vertex::instance())
}
