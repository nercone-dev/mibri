//! What shaders get, give and may do.

use super::*;

#[fragment]
fn with_size() -> Float4 {
    let size = Global::size();
    float4(size.x as f32, size.y as f32, size.z as f32, 1.0)
}

#[test]
fn shaders_know_the_size_of_their_targets() {
    Devices::each(|device| {
        let target = Picture::target(device, 16, 9);
        let list = device.buffer_from(&whole([16, 9])).unwrap();
        for draws in [1, 2] {
            render(device, &Targets::new(&target, BLACK), |pass| {
                (0..draws).try_for_each(|_| pass.draw(plain(&list), with_size(), DrawState::default(), 0..3, 0..1))
            });
            Picture::read(&target).expect(|_, _| [16.0, 9.0, 1.0, 1.0], 0.0);
        }
    });
}

#[repr(C)]
#[derive(Clone, Copy, KernelType)]
pub struct Passed {
    color: Float3,
    place: Float2,
    number: u32,
    sign: i32,
}

#[fragment]
pub fn show_passed(#[input] passed: Passed) -> (Float4, Float4, Float4) {
    let place = FragmentInput::position();
    (passed.color.extend(1.0), float4(passed.place.x, passed.place.y, passed.number as f32, passed.sign as f32), place)
}

#[vertex]
fn passing(corners: &[Float4], colors: &[Float4]) -> (Float4, Passed) {
    let i = Vertex::index();
    let position = corners[i];
    let passed = Passed {
        color: colors[i].xyz,
        place: position.xy / position.w,
        number: Vertex::instance() + 7,
        sign: -(Vertex::instance() as i32) - 3,
    };
    (position, passed)
}

#[test]
fn values_are_interpolated_with_perspective() {
    Devices::each(|device| {
        let size = [50u32, 40];
        // Each corner at another distance.
        let ws = [1.0f32, 4.0, 2.0];
        let zs = [0.1f32, 0.9, 0.4];
        let places = [[-10.0f32, -5.0], [120.0, 0.0], [0.0, 90.0]];
        let clip: Vec<_> = (0..3).flat_map(|i| corners(size, &places[i..=i], zs[i], ws[i])).collect();
        let colors = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]].map(Vector);
        let (clip, colors) = (device.buffer_from(&clip).unwrap(), device.buffer_from(&colors).unwrap());
        let targets = [(); 3].map(|()| Picture::target(device, size[0], size[1]));
        let mut all = Targets::default();
        for texture in &targets {
            all = all.color(ColorTarget::new(texture, BLACK));
        }
        render(device, &all, |pass| {
            pass.draw(passing(&clip, &colors), show_passed(), DrawState::default(), 0..3, 2..3)
        });
        let cross =
            |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let weights = |x: u32, y: u32| {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let area = cross(places[0], places[1], places[2]);
            [cross(places[1], places[2], p), cross(places[2], places[0], p), cross(places[0], places[1], p)]
                .map(|v| v / area)
        };
        Picture::read(&targets[0]).expect(
            |x, y| {
                let by_w: Vec<f32> = weights(x, y).iter().zip(ws).map(|(b, w)| b / w).collect();
                let sum: f32 = by_w.iter().sum();
                [by_w[0] / sum, by_w[1] / sum, by_w[2] / sum, 1.0]
            },
            2e-3,
        );
        Picture::read(&targets[1]).expect(
            |x, y| {
                let by_w: Vec<f32> = weights(x, y).iter().zip(ws).map(|(b, w)| b / w).collect();
                let sum: f32 = by_w.iter().sum();
                let mix = |values: [f32; 3]| (0..3).map(|i| by_w[i] * values[i]).sum::<f32>() / sum;
                let clip = |axis: usize| [0, 1, 2].map(|i| places[i][axis] / size[axis] as f32 * 2.0 - 1.0);
                [mix(clip(0)), -mix(clip(1)), 9.0, -5.0]
            },
            5e-3,
        );
        Picture::read(&targets[2]).expect(
            |x, y| {
                let b = weights(x, y);
                let z = (0..3).map(|i| b[i] * zs[i]).sum();
                let w = (0..3).map(|i| b[i] / ws[i]).sum();
                [x as f32 + 0.5, y as f32 + 0.5, z, w]
            },
            2e-3,
        );
    });
}

#[fragment]
fn holes(#[input] _number: u32) -> Float4 {
    let at = FragmentInput::position();
    let slope = Shader::ddx(at.x * at.x);
    let down = Shader::ddy(at.y * 3.0);
    if (at.x as u32 / 3 + at.y as u32 / 3) % 2 == 1 {
        Shader::discard();
    }
    let side = if FragmentInput::is_front() { 1.0 } else { 0.0 };
    float4(slope, down, side, 1.0)
}

#[test]
fn discarding_and_derivatives() {
    Devices::each(|device| {
        let size = [30u32, 30];
        let places = [[0.0, 0.0], [90.0, 0.0], [0.0, 90.0]];
        for front in [false, true] {
            let mut clip = corners(size, &places, 0.0, 1.0);
            if front {
                clip.swap(1, 2);
            }
            let clip = device.buffer_from(&clip).unwrap();
            let target = Picture::target(device, 30, 30);
            render(device, &Targets::new(&target, BLACK), |pass| {
                pass.draw(numbered(&clip), holes(), DrawState::default(), 0..3, 0..1)
            });
            Picture::read(&target).expect(
                |x, y| {
                    if (x / 3 + y / 3) % 2 == 1 {
                        return [0.0; 4];
                    }
                    // The difference inside of a square of four pixels.
                    let left = (x & !1) as f32 + 0.5;
                    let slope = (left + 1.0) * (left + 1.0) - left * left;
                    [slope, 3.0, if front { 1.0 } else { 0.0 }, 1.0]
                },
                1e-3,
            );
        }
    });
}

#[fragment]
fn level(#[input] _number: u32) -> Float4 {
    let at = FragmentInput::position();
    let half = (at.x as f16) * (0.1 as f16);
    float4(Shader::ddx(at.y * 0.1), Shader::ddy(at.x * 0.1), Shader::ddy(half) as f32, 1.0)
}

/// Pixels that have the same value have a derivative of zero, also if it is a product.
#[test]
fn what_does_not_change_has_no_derivative() {
    Devices::each(|device| {
        let clip = corners([64, 64], &[[0.0, 0.0], [200.0, 0.0], [0.0, 200.0]], 0.0, 1.0);
        let clip = device.buffer_from(&clip).unwrap();
        let target = Picture::target(device, 64, 64);
        render(device, &Targets::new(&target, BLACK), |pass| {
            pass.draw(numbered(&clip), level(), DrawState::default(), 0..3, 0..1)
        });
        Picture::read(&target).expect(|_, _| [0.0, 0.0, 0.0, 1.0], 0.0);
    });
}

#[fragment]
fn textured(texture: Texture2D, sampler: Sampler, scale: f32) -> Float4 {
    let at = FragmentInput::position();
    texture.sample(sampler, at.xy * scale)
}

#[test]
fn levels_follow_from_the_size_of_a_pixel() {
    Devices::each(|device| {
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA16Float, 64, 64).all_levels();
        let texture = device.texture(descriptor).unwrap();
        for level in 0..descriptor.levels {
            let texel = [level as f32, 0.0, 0.0, 1.0].map(f16::from_f32);
            let texels = vec![texel; (descriptor.level_size(level) / 8) as usize];
            texture.write(level, bytemuck::cast_slice(&texels)).unwrap();
        }
        let smooth = SamplerDescriptor { mipmap: Filter::Linear, ..SamplerDescriptor::LINEAR };
        let sampler = device.sampler(smooth.address(AddressMode::Repeat)).unwrap();
        let clip = corners([16, 16], &[[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]], 0.0, 1.0);
        let clip = device.buffer_from(&clip).unwrap();
        for (texels_per_pixel, level) in [(0.5f32, 0.0f32), (1.0, 0.0), (2.0, 1.0), (2.8284, 1.5), (8.0, 3.0)] {
            let target = Picture::target(device, 16, 16);
            render(device, &Targets::new(&target, BLACK), |pass| {
                let shader = textured(&texture, &sampler, texels_per_pixel / 64.0);
                pass.draw(plain(&clip), shader, DrawState::default(), 0..3, 0..1)
            });
            Picture::read(&target).expect(|_, _| [level, 0.0, 0.0, 1.0], 0.02);
        }
    });
}

#[vertex]
fn by_triangle(corners: &[Float4]) -> (Float4, u32) {
    (corners[Vertex::index()], Vertex::index() / 3)
}

#[fragment]
fn only_the_first(#[input] triangle: u32) -> Float4 {
    if triangle > 0 {
        Flow::return_kernel();
    }
    float4(1.0, 1.0, 1.0, 1.0)
}

/// What a shader gives has nothing to do with the triangle before.
#[test]
fn shaders_that_are_left_give_zeros() {
    Devices::each(|device| {
        let whole = whole([8, 8]);
        let whole = device.buffer_from(&[whole.clone(), whole].concat()).unwrap();
        for (blend, expected) in [(None, 0.0), (Some(Blend::Add), 1.5)] {
            let target = Picture::target(device, 8, 8);
            let mut commands = device.commands();
            let state = DrawState { blend: blend.unwrap_or_default(), ..DrawState::default() };
            commands
                .render(&Targets::new(&target, Load::Clear([0.5; 4])), |pass| {
                    pass.draw(by_triangle(&whole), only_the_first(), state, 0..6, 0..1)
                })
                .unwrap();
            commands.submit().unwrap();
            let colors: Vec<f32> = Picture::numbers(&target.read(0).unwrap());
            assert!(colors.iter().all(|color| *color == expected), "{blend:?}: {:?}", &colors[..4]);
        }
    });
}

#[fragment]
fn leaves_early() -> Float4 {
    if FragmentInput::position().x < 4.0 {
        Shader::set_depth(0.25f32.constant());
        Flow::return_kernel();
    }
    Shader::set_depth(0.75f32.constant());
    float4(1.0, 1.0, 1.0, 1.0)
}

/// A shader that is left early gives zeros, on every device.
#[test]
fn shaders_can_be_left() {
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        let depth = Picture::depth(device, 8, 8);
        let whole = device.buffer_from(&whole([8, 8])).unwrap();
        render(device, &Targets::new(&target, BLACK).depth(&depth, Load::Clear(1.0)), |pass| {
            pass.draw(plain(&whole), leaves_early(), DrawState::default().depth(), 0..3, 0..1)
        });
        let found: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
        let colors: Vec<f32> = Picture::numbers(&target.read(0).unwrap());
        for (i, (found, color)) in found.into_iter().zip(colors.chunks(4)).enumerate() {
            let (deep, bright) = if i % 8 < 4 { (0.25, [0.0; 4]) } else { (0.75, [1.0; 4]) };
            assert_eq!((found, color), (deep, &bright[..]), "pixel {i}");
        }
    });
}

#[fragment]
fn together() -> Float4 {
    float4(Subgroup::add(FragmentInput::position().x), 0.0, 0.0, 1.0)
}

#[fragment]
fn wrong_stage() -> Float4 {
    float4(Global::id().x as f32, 0.0, 0.0, 1.0)
}

#[kernel]
fn derivative(out: &mut [f32]) {
    let i = Global::id().x;
    out[i] = Shader::ddx(i as f32);
}

#[test]
fn each_stage_has_its_own_operations() {
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        let whole = device.buffer_from(&corners([8, 8], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0)).unwrap();
        for fragment in [wrong_stage(), together()] {
            let mut commands = device.commands();
            let result = commands.render(&Targets::new(&target, BLACK), |pass| {
                pass.draw(plain(&whole), fragment, DrawState::default(), 0..3, 0..1)
            });
            assert!(matches!(result, Err(Error::Kernel(_))));
        }
        let out = device.buffer::<f32>(64).unwrap();
        assert!(matches!(device.run(derivative(&out), 64), Err(Error::Kernel(_))));
    });
}

#[vertex]
fn with_number(corners: &[Float4]) -> (Float4, f32) {
    (corners[Vertex::index()], 7.0f32.constant())
}

#[fragment]
fn is_seven(#[input] number: f32) -> Float4 {
    if number == 7.0 { float4(1.0, 1.0, 1.0, 1.0) } else { float4(0.0, 0.0, 0.0, 1.0) }
}

/// An index of a material that is passed on as a float is still that index.
#[test]
fn what_all_corners_agree_on_is_not_changed() {
    Devices::each(|device| {
        if matches!(device.info().backend, BackendKind::Vulkan) {
            // The specification lets hardware be wrong in the last digits.
            return;
        }
        let size = [97u32, 61];
        let target = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, size[0], size[1]).target());
        let target = target.unwrap();
        let mut places = corners(size, &[[-50.0, -40.0], [300.0, 10.0], [7.0, 400.0]], 0.5, 1.0);
        // With perspective.
        places[1] = Vector(places[1].0.map(|c| c * 3.7));
        let places = device.buffer_from(&places).unwrap();
        render(device, &Targets::new(&target, BLACK), |pass| {
            pass.draw(with_number(&places), is_seven(), DrawState::default(), 0..3, 0..1)
        });
        let texels = target.read(0).unwrap();
        let covered = texels.chunks(4).filter(|texel| texel[3] == 255 && texel[0] == 0).count();
        assert_eq!(covered, 0);
    });
}

#[vertex]
fn stretched(corners: &[Float4]) -> (Float4, f32) {
    let corner = corners[Vertex::index()];
    (corner, corner.z / corner.w * 2.0)
}

#[fragment]
fn counted(#[input] value: f32) -> Float4 {
    let mut n = 0u32;
    while (n as f32) < value && n < u32::MAX {
        n += 1;
    }
    float4(n as f32, value, 0.0, 1.0)
}

/// Pixels beside a triangle do not get values far beyond those of its corners: a loop up
/// to one might not end.
#[test]
fn shaders_see_no_values_far_from_the_triangle() {
    Devices::each(|device| {
        // Hardware decides by itself what it runs.
        if device.info().indirect_draws || device.backend().target().textures == TextureModel::Hardware {
            return;
        }
        let target = Picture::target(device, 40, 40);
        let place = |x: f32| x / 40.0 * 2.0 - 1.0;
        for step in 0..100u32 {
            let w = f32::from_bits(69.0f32.to_bits() - 50 + step);
            let far = |y: f32| Vector([place(34.0) * w, y * w, 0.5 * w, w]);
            let corners = [Vector([place(0.0), 0.0, 0.0, 1.0]), far(1.0), far(-1.0)];
            let buffer = device.buffer_from(&corners).unwrap();
            let mut commands = device.commands();
            commands
                .render(&Targets::new(&target, BLACK), |pass| {
                    pass.draw(stretched(&buffer), counted(), DrawState::default(), 0..3, 0..1)
                })
                .unwrap();
            let work = commands.submit().unwrap();
            assert_eq!(work.wait_timeout(std::time::Duration::from_secs(60)), Ok(()), "w = {w}");
        }
    });
}

#[fragment]
fn is_beyond(margin: f32) -> Float4 {
    let z = FragmentInput::position().z;
    if z > 1.0 + margin || z < -margin { float4(1.0, 0.0, 0.0, 1.0) } else { float4(0.0, 1.0, 0.0, 1.0) }
}

/// Also where the triangle has an edge on the near or far plane, and rounding leads beyond it.
/// (Hardware may round what it interpolates. Mibri's own rasterizer keeps to the planes.)
#[test]
fn drawn_pixels_have_depths_between_the_planes() {
    const SIZE: u32 = 64;
    Devices::each(|device| {
        let is_hardware = device.backend().target().textures == TextureModel::Hardware;
        let margin = if is_hardware { 1e-6 } else { 0.0f32 };
        let target = Picture::target(device, SIZE, SIZE);
        for (plane, step) in [0.0f32, 1.0].into_iter().flat_map(|plane| (0..40).map(move |step| (plane, step))) {
            let (other, w) = (0.013 + step as f32 * 0.0237, 1.0 + (step % 5) as f32 * 0.7);
            let clip = [
                corners([SIZE; 2], &[[200.5, 0.0]], other, 1.0),
                corners([SIZE; 2], &[[0.5, 200.0]], plane, w),
                corners([SIZE; 2], &[[0.5, -100.0]], plane, w * 1.3),
            ]
            .concat();
            let buffer = device.buffer_from(&clip).unwrap();
            render(device, &Targets::new(&target, BLACK), |pass| {
                pass.draw(plain(&buffer), is_beyond(margin), DrawState::default(), 0..3, 0..1)
            });
            let picture = Picture::read(&target);
            assert!(picture.pixels.iter().all(|pixel| pixel.0[0] == 0.0), "a depth beyond {plane}, {step}");
        }
    });
}
