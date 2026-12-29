//! What the specification says, computed on the host.

use super::*;

pub struct Reference;

impl Reference {
    fn address(mode: AddressMode, i: i64, size: i64) -> i64 {
        match mode {
            AddressMode::Clamp => i.clamp(0, size - 1),
            AddressMode::Repeat => i.rem_euclid(size),
            AddressMode::Mirror => {
                let i = i.rem_euclid(2 * size);
                if i < size { i } else { 2 * size - 1 - i }
            }
            _ => unimplemented!("{mode:?}"),
        }
    }

    /// One channel of a level, sampled at normalized coordinates.
    pub fn sample(texels: &[f32], [w, h]: [i64; 2], filter: Filter, mode: AddressMode, [s, t]: [f32; 2]) -> f32 {
        let texel = |i, j| texels[(Self::address(mode, j, h) * w + Self::address(mode, i, w)) as usize];
        let (u, v) = (s * w as f32, t * h as f32);
        if filter == Filter::Nearest {
            return texel(u.floor() as i64, v.floor() as i64);
        }
        let (u, v) = (u - 0.5, v - 0.5);
        let (i, j, a, b) = (u.floor() as i64, v.floor() as i64, u - u.floor(), v - v.floor());
        let top = texel(i, j) * (1.0 - a) + texel(i + 1, j) * a;
        let bottom = texel(i, j + 1) * (1.0 - a) + texel(i + 1, j + 1) * a;
        top * (1.0 - b) + bottom * b
    }

    fn linear(srgb: f32) -> f32 {
        if srgb <= 0.04045 { srgb / 12.92 } else { ((srgb + 0.055) / 1.055).powf(2.4) }
    }

    pub fn decode(format: TextureFormat, bytes: &[u8]) -> [f32; 4] {
        let unorm = |i: usize| bytes[i] as f32 / 255.0;
        let half = |i: usize| f16::from_ne_bytes([bytes[2 * i], bytes[2 * i + 1]]).to_f32();
        let float = |i: usize| f32::from_ne_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        let srgb = |i: usize| Self::linear(unorm(i));
        match format {
            TextureFormat::R8Unorm => [unorm(0), 0.0, 0.0, 1.0],
            TextureFormat::RG8Unorm => [unorm(0), unorm(1), 0.0, 1.0],
            TextureFormat::RGBA8Unorm => [unorm(0), unorm(1), unorm(2), unorm(3)],
            TextureFormat::RGBA8UnormSRGB => [srgb(0), srgb(1), srgb(2), unorm(3)],
            TextureFormat::BGRA8Unorm => [unorm(2), unorm(1), unorm(0), unorm(3)],
            TextureFormat::BGRA8UnormSRGB => [srgb(2), srgb(1), srgb(0), unorm(3)],
            TextureFormat::R16Float => [half(0), 0.0, 0.0, 1.0],
            TextureFormat::RG16Float => [half(0), half(1), 0.0, 1.0],
            TextureFormat::RGBA16Float => [half(0), half(1), half(2), half(3)],
            TextureFormat::R32Float => [float(0), 0.0, 0.0, 1.0],
            TextureFormat::RG32Float => [float(0), float(1), 0.0, 1.0],
            TextureFormat::RGBA32Float => [float(0), float(1), float(2), float(3)],
            TextureFormat::Depth32Float => [float(0), 0.0, 0.0, 1.0],
            _ => unimplemented!("{format:?}"),
        }
    }

    /// Bytes that are fine numbers from 0 to 1 in every format.
    pub fn bytes(format: TextureFormat, count: usize) -> Vec<u8> {
        let number = |i: usize| (i * 37 % 101) as f32 / 101.0;
        let texels = count * format.size() as usize;
        match format {
            TextureFormat::R16Float | TextureFormat::RG16Float | TextureFormat::RGBA16Float => {
                (0..texels / 2).flat_map(|i| f16::from_f32(number(i)).to_ne_bytes()).collect()
            }
            TextureFormat::R32Float
            | TextureFormat::RG32Float
            | TextureFormat::RGBA32Float
            | TextureFormat::Depth32Float => (0..texels / 4).flat_map(|i| number(i).to_ne_bytes()).collect(),
            _ => (0..texels).map(|i| (i * 37 % 256) as u8).collect(),
        }
    }
}

pub fn near(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
}
