//! Texels of every format, as kernels read and write them.

use super::*;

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

/// The formats say that depths lie from 0 to 1, which Vulkan demands of copies.
#[test]
fn depths_lie_between_their_limits() {
    Devices::each(|device| {
        let depth = device.texture(TextureDescriptor::new(TextureFormat::Depth32Float, 2, 1)).unwrap();
        depth.write(0, bytemuck::cast_slice(&[0.0f32, 1.0])).unwrap();
        for wrong in [-0.5f32, 1.5, f32::NAN, f32::INFINITY] {
            assert!(depth.write(0, bytemuck::cast_slice(&[0.5, wrong])).is_err(), "{wrong}");
        }
        assert_eq!(depth.read(0).unwrap(), bytemuck::cast_slice::<f32, u8>(&[0.0, 1.0]));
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
