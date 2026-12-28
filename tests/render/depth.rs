//! Which triangle is in front.

use super::*;

#[fragment]
fn replace_depth(color: Float4, depth: f32) -> Float4 {
    Shader::set_depth(depth + 0.0);
    color
}

#[test]
fn nearer_pixels_hide_others() {
    Devices::each(|device| {
        let size = [24u32, 24];
        let target = Picture::target(device, 24, 24);
        let descriptor = TextureDescriptor::new(TextureFormat::Depth32Float, 24, 24).target();
        let depth = device.texture(descriptor).unwrap();
        // One rises from left to right, the other from right to left.
        let places = [[0.0f32, 0.0], [24.0, 0.0], [0.0, 24.0], [24.0, 24.0]];
        let slope = |left: f32, right: f32| -> Vec<Float4> {
            let z = [left, right, left, right];
            (0..4).flat_map(|i| corners(size, &places[i..=i], z[i], 1.0)).collect()
        };
        let a = device.buffer_from(&slope(0.0, 1.0)).unwrap();
        let b = device.buffer_from(&slope(1.0, 0.0)).unwrap();
        let state = DrawState::default().topology(Topology::TriangleStrip).depth();
        let (red, green) = (Vector([1.0, 0.0, 0.0, 1.0]), Vector([0.0, 1.0, 0.0, 1.0]));
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK).depth(&depth, Load::Clear(1.0)), |pass| {
                pass.draw(plain(&a), fill(red), state, 0..4, 0..1)?;
                pass.draw(plain(&b), fill(green), state, 0..4, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
        Picture::read(&target).expect(|x, _| if x < 12 { red.0 } else { green.0 }, 0.0);
        let depths: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
        for (i, found) in (0u32..).zip(depths) {
            let left = (i % 24) as f32 + 0.5;
            assert!((found - left.min(24.0 - left) / 24.0).abs() < 1e-4, "{i}: {found}");
        }
        // Every comparison, with what the shader says instead.
        for (compare, passes) in [
            (DepthCompare::Always, [true, true, true]),
            (DepthCompare::Less, [true, false, false]),
            (DepthCompare::LessOrEqual, [true, true, false]),
            (DepthCompare::Equal, [false, true, false]),
            (DepthCompare::GreaterOrEqual, [false, true, true]),
            (DepthCompare::Greater, [false, false, true]),
        ] {
            for (new, passes) in [0.25f32, 0.5, 0.75].into_iter().zip(passes) {
                let state = DrawState { depth: Some(DepthTest { compare, write: false }), ..state };
                let mut commands = device.commands();
                commands
                    .render(&Targets::new(&target, BLACK).depth(&depth, Load::Clear(0.5)), |pass| {
                        pass.draw(plain(&a), replace_depth(red, new), state, 0..4, 0..1)
                    })
                    .unwrap();
                commands.submit().unwrap();
                let expected = if passes { red.0 } else { [0.0; 4] };
                Picture::read(&target).expect(|_, _| expected, 0.0);
                let depths: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
                assert!(depths.iter().all(|v| *v == 0.5));
            }
        }
    });
}

#[fragment]
fn sometimes_deep() -> Float4 {
    if FragmentInput::position().x < 4.0 {
        Shader::set_depth(0.25f32.constant());
    }
    float4(1.0, 1.0, 1.0, 1.0)
}

#[test]
fn pixels_keep_the_depth_that_is_not_replaced() {
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        let depth = device.texture(TextureDescriptor::new(TextureFormat::Depth32Float, 8, 8).target()).unwrap();
        let whole = device.buffer_from(&corners([8, 8], &[[0.0, 0.0], [16.0, 0.0], [0.0, 16.0]], 0.5, 1.0)).unwrap();
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK).depth(&depth, Load::Clear(1.0)), |pass| {
                pass.draw(plain(&whole), sometimes_deep(), DrawState::default().depth(), 0..3, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
        let found: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
        for (i, found) in found.into_iter().enumerate() {
            assert_eq!(found, if i % 8 < 4 { 0.25 } else { 0.5 }, "pixel {i}");
        }
    });
}

#[fragment]
fn half_nothing() {
    if FragmentInput::position().x < 4.0 {
        Shader::discard();
    }
    Shader::set_depth(0.25f32.constant());
}

/// A pass for shadows has no colours, and neither have its shaders.
#[test]
fn passes_can_have_only_a_depth() {
    Devices::each(|device| {
        let whole = device.buffer_from(&corners([8, 8], &[[0.0, 0.0], [16.0, 0.0], [0.0, 16.0]], 0.5, 1.0)).unwrap();
        for (shader, left, right) in [(nothing as fn() -> Invocation, 0.5, 0.5), (half_nothing, 1.0, 0.25)] {
            let depth = TextureDescriptor::new(TextureFormat::Depth32Float, 8, 8).target();
            let depth = device.texture(depth).unwrap();
            let mut commands = device.commands();
            commands
                .render(&Targets::default().depth(&depth, Load::Clear(1.0)), |pass| {
                    pass.draw(plain(&whole), shader(), DrawState::default().depth(), 0..3, 0..1)
                })
                .unwrap();
            commands.submit().unwrap();
            let found: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
            for (i, found) in found.into_iter().enumerate() {
                assert_eq!(found, if i % 8 < 4 { left } else { right }, "pixel {i}");
            }
        }
    });
}

/// Layers of a page, and passes of a game, are drawn over what has the same
/// depth.
#[test]
fn flat_triangles_have_one_depth() {
    Devices::each(|device| {
        let size = [128u32, 128];
        let target = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, size[0], size[1]).target());
        let target = target.unwrap();
        let depth = TextureDescriptor::new(TextureFormat::Depth32Float, size[0], size[1]).target();
        let depth = device.texture(depth).unwrap();
        for (i, compare) in
            [DepthCompare::LessOrEqual, DepthCompare::Equal, DepthCompare::GreaterOrEqual].into_iter().enumerate()
        {
            for z in [0.1f32, 0.3, 0.7123, 0.9] {
                // The same plane, of triangles that have nothing else in common.
                let first = corners(size, &[[-9.0, -5.0], [400.0, 3.0], [-20.0, 390.0]], z, 1.0);
                let second = corners(size, &[[131.0, 140.0], [-300.0, 129.0], [129.0, -333.0]], z, 1.0);
                let (first, second) = (device.buffer_from(&first).unwrap(), device.buffer_from(&second).unwrap());
                let state = |compare| DrawState {
                    depth: Some(mibri::render::DepthTest { compare, write: true }),
                    ..DrawState::default()
                };
                let mut commands = device.commands();
                let targets = Targets::new(&target, BLACK).depth(&depth, Load::Clear(0.5));
                commands
                    .render(&targets, |pass| {
                        let red = Vector([1.0, 0.0, 0.0, 1.0]);
                        pass.draw(plain(&first), fill(red), state(DepthCompare::Always), 0..3, 0..1)?;
                        let green = Vector([0.0, 1.0, 0.0, 1.0]);
                        pass.draw(plain(&second), fill(green), state(compare), 0..3, 0..1)
                    })
                    .unwrap();
                commands.submit().unwrap();
                let texels = target.read(0).unwrap();
                let depths = depth.read(0).unwrap();
                // Inside of both, away from their edges.
                for y in 100..128usize {
                    for x in 100..128usize {
                        let at = (y * 128 + x) * 4;
                        assert_eq!(texels[at..at + 2], [0, 255], "{i} {z} {x} {y}");
                    }
                }
                let depths: &[f32] = mibri::bytemuck::cast_slice(&depths);
                assert!((depths[127 * 128 + 127] - z).abs() < 1e-6);
            }
        }
    });
}

/// A depth is held to its limits, and what is no number is no depth.
#[test]
fn depths_of_shaders_have_limits() {
    Devices::each(|device| {
        let target = Picture::target(device, 4, 4);
        let depth = device.texture(TextureDescriptor::new(TextureFormat::Depth32Float, 4, 4).target()).unwrap();
        let whole = corners([4, 4], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0);
        let buffer = device.buffer_from(&whole).unwrap();
        for (given, expected) in [(2.0f32, 1.0f32), (-1.0, 0.0), (0.25, 0.25), (f32::NAN, 0.75)] {
            let state = DrawState { depth: Some(DepthTest::new(DepthCompare::Always, true)), ..DrawState::default() };
            let mut commands = device.commands();
            let targets = Targets::new(&target, BLACK).depth(&depth, Load::Clear(0.75));
            commands
                .render(&targets, |pass| {
                    pass.draw(plain(&buffer), replace_depth(Vector([1.0; 4]), given), state, 0..3, 0..1)
                })
                .unwrap();
            commands.submit().unwrap();
            let found: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
            assert!(found.iter().all(|found| *found == expected), "{given}: {found:?}");
            let is_drawn = Picture::read(&target).at(1, 1)[0] == 1.0;
            assert_eq!(is_drawn, !given.is_nan(), "{given}");
        }
    });
}
