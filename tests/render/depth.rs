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
        let depth = Picture::depth(device, 24, 24);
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
        render(device, &Targets::new(&target, BLACK).depth(&depth, Load::Clear(1.0)), |pass| {
            pass.draw(plain(&a), fill(red), state, 0..4, 0..1)?;
            pass.draw(plain(&b), fill(green), state, 0..4, 0..1)
        });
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
                render(device, &Targets::new(&target, BLACK).depth(&depth, Load::Clear(0.5)), |pass| {
                    pass.draw(plain(&a), replace_depth(red, new), state, 0..4, 0..1)
                });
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
        let depth = Picture::depth(device, 8, 8);
        let whole = device.buffer_from(&whole([8, 8])).unwrap();
        render(device, &Targets::new(&target, BLACK).depth(&depth, Load::Clear(1.0)), |pass| {
            pass.draw(plain(&whole), sometimes_deep(), DrawState::default().depth(), 0..3, 0..1)
        });
        let found: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
        for (i, found) in found.into_iter().enumerate() {
            assert_eq!(found, if i % 8 < 4 { 0.25 } else { 0.5 }, "pixel {i}");
        }
    });
}

#[fragment]
fn nothing() {}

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
        let whole = device.buffer_from(&whole([8, 8])).unwrap();
        for (shader, left, right) in [(nothing as fn() -> Invocation, 0.5, 0.5), (half_nothing, 1.0, 0.25)] {
            let depth = Picture::depth(device, 8, 8);
            render(device, &Targets::default().depth(&depth, Load::Clear(1.0)), |pass| {
                pass.draw(plain(&whole), shader(), DrawState::default().depth(), 0..3, 0..1)
            });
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
        let depth = Picture::depth(device, size[0], size[1]);
        for (i, compare) in
            [DepthCompare::LessOrEqual, DepthCompare::Equal, DepthCompare::GreaterOrEqual].into_iter().enumerate()
        {
            for z in [0.1f32, 0.3, 0.7123, 0.9] {
                // The same plane, of triangles that have nothing else in common.
                let first = corners(size, &[[-9.0, -5.0], [400.0, 3.0], [-20.0, 390.0]], z, 1.0);
                let second = corners(size, &[[131.0, 140.0], [-300.0, 129.0], [129.0, -333.0]], z, 1.0);
                let (first, second) = (device.buffer_from(&first).unwrap(), device.buffer_from(&second).unwrap());
                let state =
                    |compare| DrawState { depth: Some(DepthTest { compare, write: true }), ..DrawState::default() };
                let targets = Targets::new(&target, BLACK).depth(&depth, Load::Clear(0.5));
                render(device, &targets, |pass| {
                    let red = Vector([1.0, 0.0, 0.0, 1.0]);
                    pass.draw(plain(&first), fill(red), state(DepthCompare::Always), 0..3, 0..1)?;
                    let green = Vector([0.0, 1.0, 0.0, 1.0]);
                    pass.draw(plain(&second), fill(green), state(compare), 0..3, 0..1)
                });
                let texels = target.read(0).unwrap();
                let depths = depth.read(0).unwrap();
                // Inside of both, away from their edges.
                for y in 100..128usize {
                    for x in 100..128usize {
                        let at = (y * 128 + x) * 4;
                        assert_eq!(texels[at..at + 2], [0, 255], "{i} {z} {x} {y}");
                    }
                }
                let depths: &[f32] = bytemuck::cast_slice(&depths);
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
        let depth = Picture::depth(device, 4, 4);
        let whole = whole([4, 4]);
        let buffer = device.buffer_from(&whole).unwrap();
        for (given, expected) in [(2.0f32, 1.0f32), (-1.0, 0.0), (0.25, 0.25), (f32::NAN, 0.75)] {
            let state = DrawState { depth: Some(DepthTest::new(DepthCompare::Always, true)), ..DrawState::default() };
            let targets = Targets::new(&target, BLACK).depth(&depth, Load::Clear(0.75));
            render(device, &targets, |pass| {
                pass.draw(plain(&buffer), replace_depth(Vector([1.0; 4]), given), state, 0..3, 0..1)
            });
            let found: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
            assert!(found.iter().all(|found| *found == expected), "{given}: {found:?}");
            let is_drawn = Picture::read(&target).at(1, 1)[0] == 1.0;
            assert_eq!(is_drawn, !given.is_nan(), "{given}");
        }
    });
}

/// A floor whose first corner lies beside the viewer, just in front of the eye or behind it.
#[test]
fn depths_stay_precise_where_a_corner_is_at_the_eye() {
    const SIZE: u32 = 100;
    const NEAR: f32 = 0.1;
    Devices::each(|device| {
        let target = Picture::target(device, SIZE, SIZE);
        let depth = Picture::depth(device, SIZE, SIZE);
        for first in [-1.0f32, 1.0, 1e-2, 1e-4, 1e-6] {
            let corner = |x: f32, z: f32| Float4::new(x, z * 0.5 - 1.7, z - NEAR, z);
            let corners = [corner(0.3, first), corner(-5000.0, 5000.0), corner(5000.0, 5000.0)];
            let buffer = device.buffer_from(&corners).unwrap();
            let test = DepthTest { compare: DepthCompare::Always, write: true };
            let state = DrawState { depth: Some(test), ..DrawState::default() };
            render(device, &Targets::new(&target, BLACK).depth(&depth, Load::Clear(0.5)), |pass| {
                pass.draw(plain(&buffer), fill(Float4::splat(1.0)), state, 0..3, 0..1)
            });
            let picture = Picture::read(&target);
            let depths: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
            // The sides of the edges at a place on the target, whose sum is one over w there.
            let [a, b, c] = corners.map(|corner| corner.0.map(f64::from));
            let cross = |a: [f64; 4], b: [f64; 4]| {
                [a[1] * b[3] - a[3] * b[1], a[3] * b[0] - a[0] * b[3], a[0] * b[1] - a[1] * b[0]]
            };
            let edges = [cross(b, c), cross(c, a), cross(a, b)];
            let whole = a[0] * edges[0][0] + a[1] * edges[0][1] + a[3] * edges[0][2];
            let mut seen = 0;
            for (y, x) in (0..SIZE).flat_map(|y| (0..SIZE).map(move |x| (y, x))) {
                let place = |v: u32| (v as f64 + 0.5) / SIZE as f64 * 2.0 - 1.0;
                let sides = edges.map(|edge| (edge[0] * place(x) - edge[1] * place(y) + edge[2]) / whole);
                let inverse: f64 = sides.iter().sum();
                // (Not at its edges and at the near plane, where rounding decides.)
                if sides.iter().any(|side| *side <= inverse.abs() * 1e-3) || inverse * NEAR as f64 > 0.99 {
                    continue;
                }
                seen += 1;
                let expected = 1.0 - NEAR as f64 * inverse;
                let found = depths[(y * SIZE + x) as usize] as f64;
                assert_eq!(picture.at(x, y)[0], 1.0, "{x} {y} is lost with {first:e}");
                assert!((found - expected).abs() < 4e-6, "{x} {y}: {found}, not {expected} with {first:e}");
            }
            assert!(seen > 300, "{seen}");
        }
    });
}

/// What lies on the near or the far plane is not beyond it.
#[test]
fn an_edge_on_a_plane_is_drawn() {
    const SIZE: u32 = 64;
    Devices::each(|device| {
        let target = Picture::target(device, SIZE, SIZE);
        for (plane, step) in [0.0f32, 1.0].into_iter().flat_map(|plane| (0..20).map(move |step| (plane, step))) {
            // The edge goes through the centres of the pixels in the middle, so that both sides
            // together draw all of them.
            let (other, w) = (0.013 + step as f32 * 0.0437, [1.0f32, 2.0, 0.5][step % 3]);
            let edge =
                [corners([SIZE; 2], &[[32.0, -100.0]], plane, w), corners([SIZE; 2], &[[32.0, 200.0]], plane, w * 4.0)];
            let sides = [-200.0f32, 264.0].map(|x| corners([SIZE; 2], &[[x, 0.0]], other, 1.0));
            clear(device, &target, [0.0; 4]);
            for side in sides {
                let clip = [&side[..], &edge[0], &edge[1]].concat();
                draw(device, &target, &clip, [1.0; 4], DrawState::default().blend(Blend::Add));
            }
            Picture::read(&target).expect(|_, _| [1.0; 4], 0.0);
        }
    });
}

/// Triangles that lie beyond one plane as a whole, with corners on both sides of the eye.
#[test]
fn triangles_beyond_a_plane_are_not_drawn() {
    Devices::each(|device| {
        let target = Picture::target(device, 32, 32);
        let mut random = Random::new(5);
        let mut next = move |low: f32, high: f32| low + (random.fraction() * (high - low));
        for round in 0..60 {
            let (axis, is_beyond) = (round % 6, round % 2 == 0);
            let clip: Vec<Float4> = (0..3)
                .map(|corner| {
                    let w = if corner == 0 { next(-2.0, -0.5) } else { next(0.5, 4.0) };
                    let mut place = [next(-9.0, 9.0), next(-9.0, 9.0), next(-1.0, 3.0), w];
                    let gap = next(0.01, 3.0);
                    match axis {
                        0 | 1 => place[0] = if is_beyond { w + gap } else { -w - gap },
                        2 | 3 => place[1] = if is_beyond { w + gap } else { -w - gap },
                        _ => place[2] = if is_beyond { w + gap } else { -gap },
                    }
                    Vector(place)
                })
                .collect();
            clear(device, &target, [0.0; 4]);
            draw(device, &target, &clip, [1.0; 4], DrawState::default());
            Picture::read(&target).expect(|_, _| [0.0; 4], 0.0);
        }
    });
}
