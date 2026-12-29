//! Filters, address modes, levels, and samplers that kernels find in memory.

use super::*;
use mibri::kernel::{SamplerValue, Texture2DValue};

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
            texture.write(level, bytemuck::cast_slice(&texels)).unwrap();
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
            texture.write(level, bytemuck::cast_slice(&texels)).unwrap();
        }
        let sampler = SamplerDescriptor { mipmap: Filter::Nearest, ..SamplerDescriptor::NEAREST };
        let sampler = device.sampler(sampler).unwrap();
        let hardware = device.backend().target().textures == TextureModel::Hardware;
        let levels = [0.0f32, 0.25, 0.75, 1.0, 1.25, 1.75, 2.75, 3.0, 9.0, 0.5, 1.5, 2.5];
        let expected = [0.0f32, 0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 0.0, 1.0, 2.0];
        let (at, out) = (device.buffer_from(&levels).unwrap(), device.buffer::<f32>(levels.len()).unwrap());
        device.run(nearest_levels(&texture, &sampler, &at, &out), levels.len() as u32).unwrap();
        let clear = if hardware { 9 } else { levels.len() };
        assert_eq!(out.read().unwrap()[..clear], expected[..clear]);
    });
}

/// Zero times infinity is no colour. (The specification of Vulkan does not
/// exclude it, and Mesa's software rasterizer does it.)
#[test]
fn texels_without_weight_do_not_count() {
    Devices::each(|device| {
        if !device.info().float32_filter || device.info().kind == DeviceKind::Software {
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

/// Values of handles can be passed around like others.
#[allow(dead_code)]
fn is_a_value(texture: Texture2DValue, sampler: SamplerValue) -> (Texture2DValue, SamplerValue) {
    (texture, sampler)
}
