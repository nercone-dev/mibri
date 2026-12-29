//! Textures, samplers and copies that are refused.

use super::*;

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
            assert!(texture.write(region, &[0]).is_err(), "{region:?}");
            assert!(texture.read(region).is_err(), "{region:?}");
        }
        // The right place, with too few and too many texels.
        assert!(texture.write(TextureRegion::new(0, 0, 2, 2), &[0; 3]).is_err());
        assert!(texture.write(TextureRegion::new(0, 0, 2, 2), &[0; 5]).is_err());
    });
}
