//! Texels are decoded and filtered as the texture chapter of the Vulkan
//! specification says.

#[path = "../common/mod.rs"]
mod common;
mod copies;
mod formats;
mod mistakes;
mod reference;
mod sampling;
mod shapes;

use common::Devices;
use mibri::bytemuck;
use mibri::ir::TextureModel;
use mibri::prelude::*;
use mibri::{Access, AddressMode, Device, DeviceKind, Filter, QueueKind, TextureKind};
use reference::{Reference, near};

#[kernel]
fn load_all(texture: Texture2D, level: u32, out: &mut [Float4]) {
    let id = Global::id();
    let size = texture.size() >> level;
    out[id.y * Global::size().x + id.x] = texture.load(id.xy, level);
    if id.x == 0 && id.y == 0 {
        out[out.len() - 1] = float4(size.x as f32, size.y as f32, texture.levels() as f32, 0.0);
    }
}

#[function]
fn sample_with(texture: Texture2D, sampler: Sampler, at: Float2, level: f32) -> Float4 {
    texture.sample_level(sampler, at, level)
}

#[kernel]
fn sample_at(texture: Texture2D, sampler: Sampler, places: &[Float3], out: &mut [Float4]) {
    let i = Global::id().x;
    let place = places[i];
    out[i] = sample_with(texture, sampler, place.xy, place.z);
}

fn sample(device: &Device, texture: &Texture, sampler: SamplerDescriptor, places: &[Float3]) -> Vec<Float4> {
    let sampler = device.sampler(sampler).unwrap();
    let from = device.buffer_from(places).unwrap();
    let out = device.buffer::<Float4>(places.len()).unwrap();
    device.run(sample_at(texture, &sampler, &from, &out), places.len() as u32).unwrap();
    out.read().unwrap()
}

#[kernel(workgroup = [8, 8])]
fn paint(texture: StorageTexture2D) {
    let id = Global::id();
    texture.store(id.xy, float4(id.x as f32 / 16.0, id.y as f32 / 16.0, 0.25, 1.0));
}
