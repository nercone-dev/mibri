//! What passes draw to, and what they refuse.

use super::*;

#[test]
fn passes_clear_their_targets() {
    Devices::each(|device| {
        let color = [0.5, -2.0, 1.0e6, 0.25];
        let target = Picture::target(device, 37, 11);
        clear(device, &target, color);
        Picture::read(&target).expect(|_, _| color, 0.0);
    });
}

#[test]
fn samples_are_averaged() {
    Devices::each(|device| {
        let format = TextureFormat::RGBA16Float;
        let samples = device.texture(TextureDescriptor::new(format, 20, 20).target().samples(4)).unwrap();
        let resolved = device.texture(TextureDescriptor::new(format, 20, 20).target()).unwrap();
        let depth = TextureDescriptor::new(TextureFormat::Depth32Float, 20, 20).target().samples(4);
        let depth = device.texture(depth).unwrap();
        // The left edge covers samples right of x = 5.25: those at .375,
        // .625 and .875, but not .125.
        let places = [[5.25f32, 0.0], [20.0, 0.0], [5.25, 20.0], [20.0, 20.0]];
        let clip = device.buffer_from(&corners([20, 20], &places, 0.5, 1.0)).unwrap();
        let state = DrawState::default().topology(Topology::TriangleStrip).depth();
        let mut commands = device.commands();
        let targets = Targets::new(&samples, BLACK).resolve(&resolved).depth(&depth, Load::Clear(1.0));
        commands.render(&targets, |pass| pass.draw(plain(&clip), fill(Float4::splat(1.0)), state, 0..4, 0..1)).unwrap();
        commands.submit().unwrap();
        let halves: Vec<Vector<f16, 4>> = Picture::numbers(&resolved.read(0).unwrap());
        for (i, found) in halves.iter().enumerate() {
            let expected = match i % 20 {
                0..5 => 0.0,
                5 => 0.75,
                _ => 1.0,
            };
            assert_eq!(found.map(f16::to_f32).0, [expected; 4], "{i}");
        }
    });
}

/// What a pass throws away afterwards still counts while it draws, and the texture can be
/// used again.
#[test]
fn discarded_targets_serve_their_pass() {
    Devices::each(|device| {
        let format = TextureFormat::RGBA16Float;
        let samples = device.texture(TextureDescriptor::new(format, 16, 16).target().samples(4)).unwrap();
        let depth = TextureDescriptor::new(TextureFormat::Depth32Float, 16, 16).target().samples(4);
        let depth = device.texture(depth).unwrap();
        let resolved = device.texture(TextureDescriptor::new(format, 16, 16).target()).unwrap();
        let place = |left: f32, z: f32| {
            let places = [[left, 0.0], [16.0, 0.0], [left, 16.0], [16.0, 16.0]];
            device.buffer_from(&corners([16, 16], &places, z, 1.0)).unwrap()
        };
        let (near, far) = (place(8.0, 0.25), place(0.0, 0.75));
        let state = DrawState::default().topology(Topology::TriangleStrip).depth();
        for (red, green) in [(1.0f32, 0.5f32), (0.25, 0.75)] {
            let target = ColorTarget::new(&samples, BLACK).resolve(&resolved).discard();
            let targets = Targets::default().color(target).depth(&depth, Load::Clear(1.0)).discard_depth();
            let mut commands = device.commands();
            commands
                .render(&targets, |pass| {
                    pass.draw(plain(&near), fill(Vector([red, 0.0, 0.0, 1.0])), state, 0..4, 0..1)?;
                    pass.draw(plain(&far), fill(Vector([0.0, green, 0.0, 1.0])), state, 0..4, 0..1)
                })
                .unwrap();
            commands.submit().unwrap();
            let halves: Vec<Vector<f16, 4>> = Picture::numbers(&resolved.read(0).unwrap());
            for (i, found) in halves.iter().enumerate() {
                let expected = if i % 16 < 8 { [0.0, green, 0.0, 1.0] } else { [red, 0.0, 0.0, 1.0] };
                assert_eq!(found.map(f16::to_f32).0, expected, "{i}");
            }
        }
    });
}

#[test]
fn passes_draw_to_levels_layers_and_formats() {
    Devices::each(|device| {
        let clip = corners([8, 8], &[[0.0, 0.0], [4.0, 0.0], [0.0, 8.0], [4.0, 8.0]], 0.0, 1.0);
        let clip = device.buffer_from(&clip).unwrap();
        let state = DrawState::default().topology(Topology::TriangleStrip);
        for format in [TextureFormat::RGBA8Unorm, TextureFormat::BGRA8UnormSRGB, TextureFormat::RG16Float] {
            let descriptor = TextureDescriptor::new(format, 16, 16).array(3).levels(2).target();
            let texture = device.texture(descriptor).unwrap();
            let mut commands = device.commands();
            for layer in 0..3 {
                for level in 0..2 {
                    let target = ColorTarget::new(&texture, BLACK).level(level).layer(layer);
                    commands
                        .render(&Targets::default().color(target), |pass| {
                            let color = Vector([(layer + 1) as f32 / 5.0, 1.0, level as f32, 1.0]);
                            pass.draw(plain(&clip), fill(color), state, 0..4, 0..1)
                        })
                        .unwrap();
                }
            }
            commands.submit().unwrap();
            for level in 0..2u32 {
                let bytes = texture.read(level).unwrap();
                let size = 16usize >> level;
                for (i, texel) in bytes.chunks_exact(format.size() as usize).enumerate() {
                    let (x, layer) = (i % size, i / size / size);
                    let red = (layer + 1) as f32 / 5.0;
                    let covered = x < size / 2;
                    let near = |a: u8, b: f32| (a as f32 - b * 255.0).abs() <= 1.0;
                    let good = match format {
                        _ if !covered => texel.iter().all(|b| *b == 0),
                        TextureFormat::RGBA8Unorm => near(texel[0], red) && texel[1..] == [255, level as u8 * 255, 255],
                        TextureFormat::BGRA8UnormSRGB => {
                            let red = 1.055 * red.powf(1.0 / 2.4) - 0.055;
                            near(texel[2], red) && [texel[0], texel[1], texel[3]] == [level as u8 * 255, 255, 255]
                        }
                        _ => {
                            let half = |i| f16::from_ne_bytes([texel[i], texel[i + 1]]).to_f32();
                            (half(0) - red).abs() < 1e-3 && half(2) == 1.0
                        }
                    };
                    assert!(good, "{format:?} level {level} texel {i}: {texel:?}");
                }
            }
        }
    });
}

#[test]
fn passes_and_kernels_take_turns() {
    #[kernel]
    fn brighten(texture: StorageTexture2D) {
        let at = Global::id().xy;
        texture.store(at, texture.load(at) + 1.0);
    }
    Devices::each(|device| {
        let descriptor = TextureDescriptor::new(Picture::FORMAT, 16, 16).target().storage();
        let texture = device.texture(descriptor).unwrap();
        let clip = corners([16, 16], &[[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]], 0.0, 1.0);
        let clip = device.buffer_from(&clip).unwrap();
        let add = DrawState::default().blend(Blend::Add);
        let mut commands = device.commands();
        for turn in 0..4 {
            let load = if turn == 0 { BLACK } else { Load::Keep };
            commands
                .render(&Targets::new(&texture, load), |pass| {
                    pass.draw(plain(&clip), fill(Float4::splat(10.0)), add, 0..3, 0..1)
                })
                .unwrap();
            commands.dispatch(brighten(&texture), [16, 16]).unwrap();
        }
        commands.submit().unwrap();
        Picture::read(&texture).expect(|_, _| [44.0; 4], 0.0);
    });
}

#[test]
fn mistakes_are_errors() {
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        let clip = device.buffer_from(&corners([8, 8], &[[0.0, 0.0]; 3], 0.0, 1.0)).unwrap();
        let state = DrawState::default();
        let refused = |targets: &Targets<'_>, state, fragment: fn() -> mibri::Invocation| {
            let mut commands = device.commands();
            commands.render(targets, |pass| pass.draw(plain(&clip), fragment(), state, 0..3, 0..1)).is_err()
        };
        let white = || fill(Float4::splat(1.0));
        assert!(!refused(&Targets::new(&target, BLACK), state, white));
        assert!(refused(&Targets::default(), state, white));
        assert!(refused(&Targets::new(&target, BLACK), state.depth(), white));
        assert!(refused(&Targets::new(&target, BLACK), state, show_passed));
        assert!(refused(&Targets::new(&target, BLACK), state, show_number));
        let plain_texture = device.texture(TextureDescriptor::new(Picture::FORMAT, 8, 8)).unwrap();
        assert!(refused(&Targets::new(&plain_texture, BLACK), state, white));
    });
}

#[fragment]
fn with_depth() -> Float4 {
    Shader::set_depth(0.5f32.constant());
    float4(1.0, 1.0, 1.0, 1.0)
}

#[test]
fn passes_refuse_what_no_device_can_do() {
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        let depth = TextureDescriptor::new(TextureFormat::Depth32Float, 8, 8).target();
        let depth = device.texture(depth).unwrap();
        let fails = |targets: Targets| device.commands().render(&targets, |_| Ok(())).is_err();
        assert!(!fails(Targets::new(&target, BLACK)));
        let twice = Targets::new(&target, BLACK);
        assert!(fails(twice.color(ColorTarget::new(&target, BLACK))));
        assert!(fails(Targets::default().resolve(&target).depth(&depth, Load::Clear(1.0))));
        for value in [2.0, -0.5, f32::NAN] {
            assert!(fails(Targets::new(&target, BLACK).depth(&depth, Load::Clear(value))), "{value}");
        }
        let whole = device.buffer_from(&corners([8, 8], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0)).unwrap();
        let mut commands = device.commands();
        let result = commands.render(&Targets::new(&target, BLACK), |pass| {
            pass.draw(plain(&whole), with_depth(), DrawState::default(), 0..3, 0..1)
        });
        assert!(result.is_err());
    });
}

#[fragment]
fn sampling(texture: Texture2D, sampler: Sampler) -> Float4 {
    texture.sample_level(sampler, float2(0.5, 0.5), 0.0)
}

#[test]
fn a_pass_cannot_sample_its_targets() {
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        let sampler = device.sampler(SamplerDescriptor::NEAREST).unwrap();
        let whole = device.buffer_from(&corners([8, 8], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0)).unwrap();
        let mut commands = device.commands();
        let result = commands.render(&Targets::new(&target, BLACK), |pass| {
            pass.draw(plain(&whole), sampling(&target, &sampler), DrawState::default(), 0..3, 0..1)
        });
        assert!(result.is_err());
    });
}

/// A pass that fails leaves nothing behind, and the list can still be used.
#[test]
fn failed_passes_are_not_recorded() {
    Devices::each(|device| {
        let target = Picture::target(device, 4, 4);
        clear(device, &target, [0.25; 4]);
        let buffer = device.buffer_from(&[Vector([0.0f32; 4]); 3]).unwrap();
        let mut commands = device.commands();
        let two_colors = Targets::new(&target, Load::Clear([1.0; 4]));
        let result = commands.render(&two_colors, |pass| {
            pass.draw(plain(&buffer), fill(Vector([1.0; 4])), DrawState::default(), 0..3, 0..1)?;
            pass.draw(plain(&buffer), needs_input(), DrawState::default(), 0..3, 0..1)
        });
        assert!(result.is_err());
        assert!(commands.is_empty());
        commands.submit().unwrap();
        Picture::read(&target).expect(|_, _| [0.25; 4], 0.0);
    });
}

#[fragment]
fn needs_input(#[input] color: Float4) -> Float4 {
    color
}
