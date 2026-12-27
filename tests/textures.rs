//! Texels are decoded and filtered as the texture chapter of the Vulkan
//! specification says.

mod common;

use common::Devices;
use mibri::bytemuck;
use mibri::kernel::{SamplerValue, Texture2DValue};
use mibri::prelude::*;
use mibri::{Access, AddressMode, Device, Filter, Sampler as DeviceSampler, TextureKind};

struct Reference;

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
    fn sample(texels: &[f32], [w, h]: [i64; 2], filter: Filter, mode: AddressMode, [s, t]: [f32; 2]) -> f32 {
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

    fn decode(format: TextureFormat, bytes: &[u8]) -> [f32; 4] {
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
    fn bytes(format: TextureFormat, count: usize) -> Vec<u8> {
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

fn near(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
}

#[kernel]
fn load_all(texture: Texture2D, level: u32, out: &mut [Float4]) {
    let id = Global::id();
    let size = texture.size() >> level;
    out[id.y * Global::size().x + id.x] = texture.load(id.xy, level);
    if id.x == 0 && id.y == 0 {
        out[out.len() - 1] = float4(size.x as f32, size.y as f32, texture.levels() as f32, 0.0);
    }
}

#[test]
fn every_format_is_decoded() {
    Devices::each(|device| {
        for format in TextureFormat::ALL {
            let (w, h) = (17u32, 5u32);
            let texture = device.texture(TextureDescriptor::new(format, w, h)).unwrap();
            let bytes = Reference::bytes(format, (w * h) as usize);
            texture.write(0, &bytes).unwrap();
            assert_eq!(texture.read(0).unwrap(), bytes, "{format:?}");
            // One column and row more, which are outside.
            let out = device.buffer::<Float4>(((w + 1) * (h + 1) + 1) as usize).unwrap();
            device.run(load_all(&texture, 0, &out), [w + 1, h + 1]).unwrap();
            let out = out.read().unwrap();
            for y in 0..=h {
                for x in 0..=w {
                    let at = (y * w + x) as usize * format.size() as usize;
                    let inside = x < w && y < h;
                    let expected = if inside { Reference::decode(format, &bytes[at..]) } else { [0.0; 4] };
                    let found = out[(y * (w + 1) + x) as usize].0;
                    // The specification allows sRGB half a step of error.
                    let tolerance = if format.is_srgb() { 0.0025 } else { 1e-6 };
                    assert!(near(&found, &expected, tolerance), "{format:?} {x} {y}: {found:?}, not {expected:?}");
                }
            }
            assert_eq!(out[out.len() - 1].0, [w as f32, h as f32, 1.0, 0.0]);
        }
    });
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

fn sample(device: &Device, texture: &mibri::Texture, sampler: SamplerDescriptor, places: &[Float3]) -> Vec<Float4> {
    let sampler: DeviceSampler = device.sampler(sampler).unwrap();
    let from = device.buffer_from(places).unwrap();
    let out = device.buffer::<Float4>(places.len()).unwrap();
    device.run(sample_at(texture, &sampler, &from, &out), places.len() as u32).unwrap();
    out.read().unwrap()
}

#[test]
fn filters_and_address_modes() {
    Devices::each(|device| {
        let (w, h) = (7i64, 4i64);
        let texture = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 7, 4)).unwrap();
        let bytes = Reference::bytes(TextureFormat::RGBA8Unorm, (w * h) as usize);
        texture.write(0, &bytes).unwrap();
        let places: Vec<Float3> = (0..500)
            .map(|i| {
                Vector([(i * 71 % 499) as f32 / 499.0 * 5.0 - 2.0, (i * 113 % 499) as f32 / 499.0 * 5.0 - 2.0, 0.0])
            })
            .collect();
        for filter in [SamplerDescriptor::NEAREST, SamplerDescriptor::LINEAR] {
            for mode in [AddressMode::Clamp, AddressMode::Repeat, AddressMode::Mirror] {
                let found = sample(device, &texture, filter.address(mode), &places);
                for (place, found) in places.iter().zip(found) {
                    let at = [place.x(), place.y()];
                    // Too close to where the nearest texel changes.
                    let edge = |v: f32| (v - v.round()).abs() < 0.01;
                    if filter.magnify == Filter::Nearest && (edge(at[0] * w as f32) || edge(at[1] * h as f32)) {
                        continue;
                    }
                    let expected: Vec<f32> = (0..4)
                        .map(|c| {
                            let channel: Vec<f32> =
                                bytes.iter().skip(c).step_by(4).map(|b| *b as f32 / 255.0).collect();
                            Reference::sample(&channel, [w, h], filter.magnify, mode, at)
                        })
                        .collect();
                    // Hardware places are multiples of 1/256 of a texel.
                    assert!(near(&found.0, &expected, 0.01), "{mode:?} {at:?}: {found:?}, not {expected:?}");
                }
            }
        }
    });
}

#[test]
fn levels_are_chosen_and_mixed() {
    Devices::each(|device| {
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA16Float, 16, 6).all_levels();
        assert_eq!(descriptor.levels, 5);
        let texture = device.texture(descriptor).unwrap();
        for level in 0..5 {
            let texel = [level as f32, 0.0, 0.0, 1.0].map(f16::from_f32);
            let [w, h, _] = descriptor.extent(level);
            let texels = vec![texel; (w * h) as usize];
            texture.write(level, bytemuck_bytes(&texels)).unwrap();
        }
        let places: Vec<Float3> = (0..20).map(|i| Vector([0.3, 0.6, i as f32 / 4.0])).collect();
        for (place, found) in places.iter().zip(sample(device, &texture, SamplerDescriptor::LINEAR, &places)) {
            assert!((found.x() - place.z().min(4.0)).abs() < 0.01, "{place:?} {found:?}");
        }
        let narrow = SamplerDescriptor { levels: (1.0, 2.5), ..SamplerDescriptor::LINEAR };
        for (place, found) in places.iter().zip(sample(device, &texture, narrow, &places)) {
            assert!((found.x() - place.z().clamp(1.0, 2.5)).abs() < 0.01, "{place:?} {found:?}");
        }
        let out = device.buffer::<Float4>(9).unwrap();
        device.run(load_all(&texture, 2, &out), [4, 2]).unwrap();
        let out = out.read().unwrap();
        assert!(out[..4].iter().all(|v| v.0 == [2.0, 0.0, 0.0, 1.0]) && out[4..8].iter().all(|v| v.0 == [0.0; 4]));
        assert_eq!(out[8].0, [4.0, 1.0, 5.0, 0.0]);
    });
}

fn bytemuck_bytes(texels: &[[f16; 4]]) -> &[u8] {
    mibri::bytemuck::cast_slice(texels)
}

#[kernel]
fn sample_shapes(
    layers: Texture2DArray,
    volume: Texture3D,
    cube: TextureCube,
    sampler: Sampler,
    toward: &[Float3],
    out: &mut [Float4],
) {
    let i = Global::id().x;
    let direction = toward[i];
    let layer = layers.sample_level(sampler, float2(0.5, 0.5), i, 0.0);
    let inside = volume.sample_level(sampler, float3(0.5, 0.5, (i as f32 + 0.5) / 6.0), 0.0);
    let face = cube.sample_level(sampler, direction, 0.0);
    let loaded = layers.load(uint2(1, 1), i, 0) - volume.load(uint3(1, 1, i), 0);
    out[i] = float4(layer.x, inside.x, face.x, loaded.x);
}

#[test]
fn arrays_volumes_and_cubes() {
    Devices::each(|device| {
        let flat = TextureDescriptor::new(TextureFormat::R16Float, 2, 2);
        let texels: Vec<f16> = (0..24).map(|i| f16::from_f32((i / 4) as f32)).collect();
        let bytes: &[u8] = mibri::bytemuck::cast_slice(&texels);
        let [layers, volume, cube] =
            [flat.array(6), flat.volume(6), flat.cube()].map(|descriptor| device.texture(descriptor).unwrap());
        for texture in [&layers, &volume, &cube] {
            texture.write(0, bytes).unwrap();
            assert_eq!(texture.read(0).unwrap(), bytes);
        }
        let toward =
            [[2.0, 0.1, 0.2], [-1.0, 0.3, -0.2], [0.1, 0.5, 0.2], [0.1, -5.0, 0.2], [0.1, 0.5, 1.2], [0.1, 0.5, -1.2]]
                .map(Vector);
        let toward = device.buffer_from(&toward).unwrap();
        let out = device.buffer::<Float4>(6).unwrap();
        let sampler = device.sampler(SamplerDescriptor::NEAREST).unwrap();
        device.run(sample_shapes(&layers, &volume, &cube, &sampler, &toward, &out), 6).unwrap();
        for (i, found) in out.read().unwrap().into_iter().enumerate() {
            let i = i as f32;
            assert_eq!(found.0, [i, i, i, 0.0]);
        }
    });
}

#[kernel]
fn sample_cube(cube: TextureCube, sampler: Sampler, toward: &[Float3], out: &mut [Float4]) {
    let i = Global::id().x;
    out[i] = cube.sample_level(sampler, toward[i], 0.0);
}

#[test]
fn faces_of_a_cube_are_oriented_like_the_specification_says() {
    Devices::each(|device| {
        // Texels tell s and t.
        let size = 64u32;
        let texels: Vec<[f16; 4]> = (0..6 * size * size)
            .map(|i| {
                let place = |i: u32| (i as f32 + 0.5) / size as f32;
                [place(i % size), place(i / size % size), (i / size / size) as f32, 1.0].map(f16::from_f32)
            })
            .collect();
        let cube = device.texture(TextureDescriptor::new(TextureFormat::RGBA16Float, size, size).cube()).unwrap();
        cube.write(0, bytemuck_bytes(&texels)).unwrap();
        let (a, b) = (0.25f32, -0.5f32);
        // Major axis, then the direction for sc = a and tc = b.
        let toward =
            [[1.0, -b, -a], [-1.0, -b, a], [a, 1.0, b], [a, -1.0, -b], [a, -b, 1.0], [-a, -b, -1.0]].map(Vector);
        let toward = device.buffer_from(&toward).unwrap();
        let out = device.buffer::<Float4>(6).unwrap();
        let sampler = device.sampler(SamplerDescriptor::LINEAR).unwrap();
        device.run(sample_cube(&cube, &sampler, &toward, &out), 6).unwrap();
        for (face, found) in out.read().unwrap().into_iter().enumerate() {
            let expected = [(a + 1.0) / 2.0, (b + 1.0) / 2.0, face as f32, 1.0];
            assert!(near(&found.0, &expected, 0.01), "{found:?}, not {expected:?}");
        }
    });
}

#[kernel(workgroup = [8, 8])]
fn paint(texture: StorageTexture2D) {
    let id = Global::id();
    texture.store(id.xy, float4(id.x as f32 / 16.0, id.y as f32 / 16.0, 0.25, 1.0));
}

#[kernel(workgroup = [8, 8])]
fn halve(texture: StorageTexture2D) {
    let id = Global::id();
    texture.store(id.xy, texture.load(id.xy) * 0.5);
}

#[test]
fn kernels_write_textures() {
    Devices::each(|device| {
        for format in TextureFormat::ALL.into_iter().filter(|f| f.is_storage()) {
            let texture = device.texture(TextureDescriptor::new(format, 16, 8).storage()).unwrap();
            let mut commands = device.commands();
            // More than the texture has: what is outside does nothing.
            commands.dispatch(paint(&texture), [20, 10]).unwrap();
            // Metal reads all of these formats only on newer devices.
            let halved = format != TextureFormat::RGBA8Unorm;
            if halved {
                commands.dispatch(halve(&texture), [16, 8]).unwrap();
            }
            commands.submit().unwrap();
            let bytes = texture.read(0).unwrap();
            for y in 0..8usize {
                for x in 0..16usize {
                    let found = Reference::decode(format, &bytes[(y * 16 + x) * format.size() as usize..]);
                    let scale = if halved { 0.5 } else { 1.0 };
                    let color = [x as f32 / 16.0, y as f32 / 16.0, 0.25, 1.0].map(|v| v * scale);
                    let expected = match format {
                        TextureFormat::R16Float | TextureFormat::R32Float => [color[0], 0.0, 0.0, 1.0],
                        _ => color,
                    };
                    assert!(near(&found, &expected, 0.002), "{format:?} {x} {y}: {found:?}, not {expected:?}");
                }
            }
        }
    });
}

#[repr(C)]
#[derive(Clone, Copy, KernelType)]
struct Material {
    texture: Handle<Texture2D>,
    sampler: Handle<Sampler>,
}

#[kernel]
fn look_up(materials: &[Material], out: &mut [Float4]) {
    let i = Global::id().x;
    let material = materials[i % 3];
    // SAFETY: the kernel is told about the textures and the sampler.
    let (texture, sampler) = unsafe { (material.texture.open(), material.sampler.open()) };
    out[i] = texture.sample_level(sampler, float2(0.5, 0.5), 0.0);
}

#[test]
fn handles_in_memory() {
    Devices::each(|device| {
        let sampler = device.sampler(SamplerDescriptor::NEAREST).unwrap();
        let textures: Vec<_> = (0..3u8)
            .map(|i| {
                let texture = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1, 1)).unwrap();
                texture.write(0, &[i * 100, 0, 0, 255]).unwrap();
                texture
            })
            .collect();
        let materials: Vec<_> =
            textures.iter().map(|t| Material { texture: t.handle().unwrap(), sampler: sampler.handle() }).collect();
        let materials = device.buffer_from(&materials).unwrap();
        let out = device.buffer::<Float4>(100).unwrap();
        let mut kernel = look_up(&materials, &out);
        for texture in &textures {
            kernel.uses_texture(texture, Access::Read);
        }
        kernel.uses_sampler(&sampler);
        device.run(kernel, 100).unwrap();
        for (i, found) in out.read().unwrap().into_iter().enumerate() {
            assert!(near(&found.0, &[(i % 3 * 100) as f32 / 255.0, 0.0, 0.0, 1.0], 1e-6), "{i}: {found:?}");
        }
    });
}

#[kernel]
fn sample_without_level(texture: Texture2D, sampler: Sampler, out: &mut [Float4]) {
    out[Global::id().x] = texture.sample(sampler, float2(0.5, 0.5));
}

#[test]
fn mistakes_are_errors() {
    Devices::each(|device| {
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA8Unorm, 4, 4);
        let texture = device.texture(descriptor).unwrap();
        let sampler = device.sampler(SamplerDescriptor::NEAREST).unwrap();
        let out = device.buffer::<Float4>(1).unwrap();
        assert!(device.run(sample_without_level(&texture, &sampler, &out), 1).is_err());
        assert!(texture.write(0, &[0; 5]).is_err());
        assert!(texture.write(1, &[0; 16]).is_err());
        assert!(device.run(paint(&texture), 1).is_err());
        assert!(device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 0, 4)).is_err());
        assert!(device.texture(descriptor.levels(4)).is_err());
        assert!(device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 4, 5).cube()).is_err());
        assert!(device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 4, 4).storage()).is_err());
        for levels in [(3.0, 1.0), (f32::NAN, 1.0), (0.0, f32::NAN)] {
            assert!(device.sampler(SamplerDescriptor { levels, ..SamplerDescriptor::LINEAR }).is_err());
        }
    });
}

/// Values of handles can be passed around like others.
#[allow(dead_code)]
fn is_a_value(texture: Texture2DValue, sampler: SamplerValue) -> (Texture2DValue, SamplerValue) {
    (texture, sampler)
}

#[kernel]
fn toward(cube: TextureCube, sampler: Sampler, directions: &[Float3], out: &mut [Float4]) {
    let i = Global::id().x;
    out[i] = cube.sample_level(sampler, directions[i], 0.0);
}

/// Filtering across the edges of a cube takes texels of both faces, so that a
/// smooth function of the direction stays smooth.
#[test]
fn cubes_have_no_seams() {
    Devices::each(|device| {
        const SIZE: u32 = 8;
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA32Float, SIZE, SIZE).cube();
        let cube = device.texture(descriptor).unwrap();
        // Each texel holds its own direction, as the specifications lay out
        // the faces.
        let mut texels = Vec::new();
        for face in 0..6 {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let s = (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
                    let t = (y as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
                    let v = [[1., -t, -s], [-1., -t, s], [s, 1., t], [s, -1., -t], [s, -t, 1.], [-s, -t, -1.]][face];
                    texels.extend([v[0], v[1], v[2], 1.0f32]);
                }
            }
        }
        cube.write(0, mibri::bytemuck::cast_slice(&texels)).unwrap();
        // Along the edges, far enough from the corners, where three faces meet.
        let mut directions = Vec::new();
        for along in [-0.7f32, -0.3, 0.1, 0.6] {
            for (a, b) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                for nudge in [0.999f32, 1.001] {
                    directions.push(Vector([a, b * nudge, along]));
                    directions.push(Vector([a, along, b * nudge]));
                    directions.push(Vector([along, a, b * nudge]));
                }
            }
        }
        let from = device.buffer_from(&directions).unwrap();
        let out = device.buffer::<Float4>(directions.len()).unwrap();
        let sampler = device.sampler(SamplerDescriptor::LINEAR).unwrap();
        device.run(toward(&cube, &sampler, &from, &out), directions.len() as u32).unwrap();
        for (direction, found) in directions.iter().zip(out.read().unwrap()) {
            // Halfway between the texels of two faces, half a texel from each.
            for axis in 0..3 {
                let difference = (found.0[axis] - direction.0[axis]).abs();
                assert!(difference < 1.0 / SIZE as f32 + 0.01, "{direction:?}: {found:?}");
            }
        }
    });
}

#[kernel]
fn load_volume(volume: Texture3D, #[constant] level: u32, out: &mut [Float4]) {
    let id = Global::id();
    let size = Global::size();
    out[(id.z * size.y + id.y) * size.x + id.x] = volume.load(id, level);
}

#[test]
fn levels_of_volumes_have_less_depth() {
    Devices::each(|device| {
        let descriptor = TextureDescriptor::new(TextureFormat::R8Unorm, 4, 4).volume(4).all_levels();
        let volume = device.texture(descriptor).unwrap();
        volume.write(0, &[51; 64]).unwrap();
        volume.write(1, &[102; 8]).unwrap();
        volume.write(2, &[255; 1]).unwrap();
        for (level, value) in [(0, 0.2), (1, 0.4), (2, 1.0)] {
            let out = device.buffer::<Float4>(125).unwrap();
            device.run(load_volume(&volume, level, &out), [5, 5, 5]).unwrap();
            let size = 4 >> level;
            for (i, found) in (0u32..).zip(out.read().unwrap()) {
                let inside = [i % 5, i / 5 % 5, i / 25].iter().all(|v| *v < size);
                let expected = if inside { [value, 0.0, 0.0, 1.0] } else { [0.0; 4] };
                assert!(near(&found.0, &expected, 1e-6), "level {level}, {i}: {found:?}");
            }
        }
    });
}

#[test]
fn no_device_takes_impossible_textures() {
    Devices::each(|device| {
        let volume = |format, width, height, depth| TextureDescriptor::new(format, width, height).volume(depth);
        assert!(device.texture(volume(TextureFormat::R8Unorm, 4096, 1, 1)).is_err());
        assert!(device.texture(volume(TextureFormat::Depth32Float, 4, 4, 4)).is_err());
        let samples = TextureDescriptor::new(TextureFormat::RGBA8Unorm, 4, 4).samples(4).target();
        assert!(device.texture(samples).unwrap().handle::<Texture2D>().is_err());
    });
}

/// Queues can fill different levels of a new texture in any order.
#[test]
fn queues_share_a_new_texture() {
    Devices::each(|device| {
        for round in 0..20u8 {
            let descriptor = TextureDescriptor::new(TextureFormat::RGBA8Unorm, 64, 64).levels(2);
            let texture = device.texture(descriptor).unwrap();
            let queues = [(); 2].map(|()| device.queue(mibri::QueueKind::Compute).unwrap());
            let contents = [vec![round; 64 * 64 * 4], vec![round + 100; 32 * 32 * 4]];
            let fences: Vec<_> = (0u32..)
                .zip(queues.iter().zip(&contents))
                .map(|(level, (queue, texels))| {
                    let mut commands = queue.commands();
                    commands.write_texture(&texture, level, texels).unwrap();
                    commands.submit().unwrap()
                })
                .collect();
            fences.iter().for_each(|fence| fence.wait().unwrap());
            for (level, texels) in (0u32..).zip(&contents) {
                assert!(texture.read(level).unwrap() == *texels, "level {level}");
            }
            // One that nobody uses can go at once.
            drop(device.texture(descriptor).unwrap());
        }
    });
}

/// The bytes of a region in a packed level, and the same region alone.
fn each_row(descriptor: &TextureDescriptor, region: &TextureRegion, mut row: impl FnMut(usize, usize, usize)) {
    let texel = descriptor.format.size() as usize;
    let [width, height, _] = descriptor.extent(region.level).map(|size| size as usize);
    let ([x, y, z], [w, h, d]) = (region.origin.map(|n| n as usize), region.size.map(|n| n as usize));
    for (k, j) in (0..d).flat_map(|k| (0..h).map(move |j| (k, j))) {
        row((((z + k) * height + y + j) * width + x) * texel, (k * h + j) * w * texel, w * texel);
    }
}

#[test]
fn parts_of_levels_are_copied() {
    Devices::each(|device| {
        let cube = TextureFormat::RGBA8Unorm;
        let shapes = TextureFormat::ALL.map(|format| TextureDescriptor::new(format, 37, 21).levels(2));
        let shapes = shapes.into_iter().chain([
            TextureDescriptor::new(TextureFormat::R8Unorm, 13, 9).array(5),
            TextureDescriptor::new(TextureFormat::RG16Float, 13, 9).volume(6).levels(2),
            TextureDescriptor::new(cube, 16, 16).cube(),
        ]);
        for shape in shapes {
            let texture = device.texture(shape).unwrap();
            for level in 0..shape.levels {
                let [width, height, depth] = shape.extent(level);
                let mut expected = Reference::bytes(shape.format, (width * height * depth) as usize);
                texture.write(level, &expected).unwrap();
                let last = depth - 1;
                let regions = [
                    TextureRegion::new(width / 3, height / 4, width / 2, height / 2),
                    TextureRegion::new(width - 1, height - 1, 1, 1).layers(last, 1),
                    TextureRegion::new(0, 1, width, height - 1).layers(last / 2, depth - last / 2),
                    TextureRegion::new(1, 0, width - 1, height).layers(0, depth),
                    TextureRegion::new(0, 0, width, height).layers(last, 1),
                ];
                for region in regions.map(|region| region.level(level)) {
                    let texels: u32 = region.size.iter().product();
                    // Other texels than those that are there.
                    let mut new = Reference::bytes(shape.format, texels as usize + 7);
                    new.drain(..7 * shape.format.size() as usize);
                    texture.write_region(region, &new).unwrap();
                    each_row(&shape, &region, |to, from, size| {
                        expected[to..to + size].copy_from_slice(&new[from..from + size]);
                    });
                    assert_eq!(texture.read_region(region).unwrap(), new, "{shape:?} {region:?}");
                    assert_eq!(texture.read(level).unwrap(), expected, "{shape:?} {region:?}");
                }
            }
        }
    });
}

#[test]
fn regions_are_copied_in_order_with_other_commands() {
    Devices::each(|device| {
        let shape = TextureDescriptor::new(TextureFormat::R8Unorm, 64, 64);
        let texture = device.texture(shape).unwrap();
        let from = device.buffer_from(&[[1u8; 64], [2; 64], [3; 64]].concat()).unwrap();
        let to = device.buffer_from(&[9u8; 96]).unwrap();
        let mut commands = device.commands();
        commands
            .copy_buffer_to_region(&from.slice(..64), &texture, TextureRegion::new(8, 8, 8, 8))
            .unwrap()
            .copy_buffer_to_region(&from.slice(64..128), &texture, TextureRegion::new(12, 12, 8, 8))
            .unwrap()
            .copy_region_to_buffer(&texture, TextureRegion::new(8, 8, 8, 8), &to.slice(16..80))
            .unwrap()
            .copy_buffer_to_region(&from.slice(128..), &texture, TextureRegion::new(8, 8, 8, 8))
            .unwrap();
        commands.submit().unwrap();
        let found = to.read().unwrap();
        for (i, texel) in found.into_iter().enumerate() {
            let inside = (16..80).contains(&i).then(|| i - 16);
            let expected = inside.map_or(9, |i| if i % 8 >= 4 && i / 8 >= 4 { 2 } else { 1 });
            assert_eq!(texel, expected, "{i}");
        }
        assert_eq!(texture.read_region(TextureRegion::new(15, 15, 2, 2)).unwrap(), [3, 2, 2, 2]);
    });
}

#[test]
fn regions_outside_of_a_texture_are_errors() {
    Devices::each(|device| {
        let shape = TextureDescriptor::new(TextureFormat::R8Unorm, 8, 8).array(2).levels(2);
        let texture = device.texture(shape).unwrap();
        assert_eq!(texture.descriptor().kind, TextureKind::D2Array);
        let wrong = [
            TextureRegion::new(4, 0, 5, 1),
            TextureRegion::new(0, 8, 1, 1),
            TextureRegion::new(u32::MAX, 0, 1, 1),
            TextureRegion::new(1, 1, u32::MAX, u32::MAX),
            TextureRegion::new(0, 0, 0, 1),
            TextureRegion::new(0, 0, 1, 1).layers(1, 2),
            TextureRegion::new(4, 0, 1, 1).level(1),
            TextureRegion::new(0, 0, 1, 1).level(2),
        ];
        for region in wrong {
            assert!(texture.write_region(region, &[0]).is_err(), "{region:?}");
            assert!(texture.read_region(region).is_err(), "{region:?}");
        }
        // The right place, with too few and too many texels.
        assert!(texture.write_region(TextureRegion::new(0, 0, 2, 2), &[0; 3]).is_err());
        assert!(texture.write_region(TextureRegion::new(0, 0, 2, 2), &[0; 5]).is_err());
    });
}

/// What another texture left in the memory stays unseen.
#[test]
fn new_textures_hold_zeros() {
    Devices::each(|device| {
        for format in [TextureFormat::RGBA8Unorm, TextureFormat::Depth32Float, TextureFormat::RGBA8UnormSRGB] {
            for shape in [TextureDescriptor::new(format, 256, 256), TextureDescriptor::new(format, 256, 256).target()] {
                let full = vec![0x3Fu8; shape.level_size(0) as usize];
                let old = device.texture(shape).unwrap();
                old.write(0, &full).unwrap();
                device.wait().unwrap();
                drop(old);
                let new = device.texture(shape.levels(3)).unwrap();
                for level in 0..3 {
                    assert!(new.read(level).unwrap().iter().all(|byte| *byte == 0), "{shape:?} {level}");
                }
            }
        }
    });
}

/// Zero times infinity is no colour. (The specification of Vulkan does not
/// exclude it, and Mesa's software rasterizer does it.)
#[test]
fn texels_without_weight_do_not_count() {
    Devices::each(|device| {
        if !device.info().float32_filter || device.info().kind == mibri::DeviceKind::Software {
            return;
        }
        let texture = device.texture(TextureDescriptor::new(TextureFormat::R32Float, 4, 1)).unwrap();
        texture.write(0, bytemuck::cast_slice(&[1.0f32, 2.0, f32::INFINITY, 3.0])).unwrap();
        // The centres of the second and the last texel.
        let places = [Float3::new(0.375, 0.5, 0.0), Float3::new(0.875, 0.5, 0.0)];
        let found = sample(device, &texture, SamplerDescriptor::LINEAR, &places);
        assert_eq!(found[0].0[0], 2.0);
        assert_eq!(found[1].0[0], 3.0);
    });
}

/// Where three faces meet, there are three texels: their mean takes the place of a fourth
/// (Vulkan 1.4, "Cube Map Edge Handling").
#[test]
fn corners_of_a_cube_are_the_mean_of_three_faces() {
    Devices::each(|device| {
        // Hardware may choose something else.
        if device.backend().target().textures == mibri::ir::TextureModel::Hardware {
            return;
        }
        let cube = device.texture(TextureDescriptor::new(TextureFormat::R32Float, 1, 1).cube()).unwrap();
        // +x, -x, +y, -y, +z, -z
        cube.write(0, mibri::bytemuck::cast_slice(&[1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0])).unwrap();
        let signs = [[1.0f32, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]];
        let directions = device.buffer_from(&signs.map(Vector)).unwrap();
        let out = device.buffer::<Float4>(4).unwrap();
        let sampler = device.sampler(SamplerDescriptor::LINEAR).unwrap();
        device.run(sample_cube(&cube, &sampler, &directions, &out), 4).unwrap();
        for (found, expected) in out.read().unwrap().into_iter().zip([21.0f32, 22.0, 41.0, 42.0]) {
            assert!((found.0[0] - expected / 3.0).abs() < 1e-3, "{found:?}, not {expected} / 3");
        }
    });
}

/// The formats say that depths lie from 0 to 1, which Vulkan demands of copies.
#[test]
fn depths_lie_between_their_limits() {
    Devices::each(|device| {
        let depth = device.texture(TextureDescriptor::new(TextureFormat::Depth32Float, 2, 1)).unwrap();
        depth.write(0, mibri::bytemuck::cast_slice(&[0.0f32, 1.0])).unwrap();
        for wrong in [-0.5f32, 1.5, f32::NAN, f32::INFINITY] {
            assert!(depth.write(0, mibri::bytemuck::cast_slice(&[0.5, wrong])).is_err(), "{wrong}");
        }
        assert_eq!(depth.read(0).unwrap(), mibri::bytemuck::cast_slice::<f32, u8>(&[0.0, 1.0]));
    });
}

#[kernel]
fn nearest_levels(texture: Texture2D, sampler: Sampler, levels: &[f32], out: &mut [f32]) {
    let i = Global::id().x;
    out[i] = texture.sample_level(sampler, float2(0.5, 0.5), levels[i]).x;
}

/// Between two levels the nearer one counts, and in the middle that with the lower number, which
/// Vulkan recommends. Devices with samplers of their own may take the other there.
#[test]
fn the_nearest_level_is_sampled() {
    Devices::each(|device| {
        let texture = device.texture(TextureDescriptor::new(TextureFormat::R32Float, 8, 8).levels(4)).unwrap();
        for level in 0..4 {
            let texels = vec![level as f32; 64 >> (2 * level)];
            texture.write(level, mibri::bytemuck::cast_slice(&texels)).unwrap();
        }
        let sampler = SamplerDescriptor { mipmap: mibri::Filter::Nearest, ..SamplerDescriptor::NEAREST };
        let sampler = device.sampler(sampler).unwrap();
        let hardware = device.backend().target().textures == mibri::ir::TextureModel::Hardware;
        let levels = [0.0f32, 0.25, 0.75, 1.0, 1.25, 1.75, 2.75, 3.0, 9.0, 0.5, 1.5, 2.5];
        let expected = [0.0f32, 0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 0.0, 1.0, 2.0];
        let (at, out) = (device.buffer_from(&levels).unwrap(), device.buffer::<f32>(levels.len()).unwrap());
        device.run(nearest_levels(&texture, &sampler, &at, &out), levels.len() as u32).unwrap();
        let clear = if hardware { 9 } else { levels.len() };
        assert_eq!(out.read().unwrap()[..clear], expected[..clear]);
    });
}
