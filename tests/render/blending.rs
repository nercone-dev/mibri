//! New colours and those that are there.

use super::*;

/// Every pair of factors, on every channel, as the Vulkan specification defines
/// them.
#[test]
fn factors_say_what_blending_takes() {
    use BlendFactor::*;
    const ALL: [BlendFactor; 10] = [
        Zero,
        One,
        SourceColor,
        OneMinusSourceColor,
        SourceAlpha,
        OneMinusSourceAlpha,
        TargetColor,
        OneMinusTargetColor,
        TargetAlpha,
        OneMinusTargetAlpha,
    ];
    let (new, old) = ([0.25f32, 0.5, 0.125, 0.75], [0.5f32, 0.25, 1.0, 0.375]);
    let factor = |factor: BlendFactor, i: usize| match factor {
        Zero => 0.0,
        One => 1.0,
        SourceColor => new[i],
        OneMinusSourceColor => 1.0 - new[i],
        SourceAlpha => new[3],
        OneMinusSourceAlpha => 1.0 - new[3],
        TargetColor => old[i],
        OneMinusTargetColor => 1.0 - old[i],
        TargetAlpha => old[3],
        OneMinusTargetAlpha => 1.0 - old[3],
        _ => unreachable!("not in the list"),
    };
    Devices::each(|device| {
        let whole = corners([4, 4], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0);
        // Those next to each other in the list, and each with itself: every
        // factor on both sides.
        for (i, source) in ALL.into_iter().enumerate() {
            for target in [source, ALL[(i + 1) % ALL.len()], ALL[(i + 5) % ALL.len()]] {
                let picture = Picture::target(device, 4, 4);
                clear(device, &picture, old);
                draw(device, &picture, &whole, new, DrawState::default().blend(Blend::Factors { source, target }));
                let expected = std::array::from_fn(|i| new[i] * factor(source, i) + old[i] * factor(target, i));
                Picture::read(&picture).expect(|_, _| expected, 1.0e-6);
            }
        }
    });
}

/// What a format does not have is zero, and alpha one, also for the second of
/// two triangles in one draw.
#[test]
fn blending_reads_the_alpha_that_is_missing() {
    Devices::each(|device| {
        for (format, size) in [(TextureFormat::R32Float, 1), (TextureFormat::RG32Float, 2)] {
            let descriptor = TextureDescriptor::new(format, 4, 4).target();
            let target = device.texture(descriptor).unwrap();
            let whole = corners([4, 4], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0);
            let state = DrawState::default()
                .blend(Blend::Factors { source: BlendFactor::TargetAlpha, target: BlendFactor::SourceColor });
            clear(device, &target, [0.0; 4]);
            draw(device, &target, &[whole.clone(), whole].concat(), [0.5, 0.25, 0.0, 0.125], state);
            let found: Vec<f32> = Picture::numbers(&target.read(0).unwrap());
            // 0.5 * 1 + 0 * 0.5, then 0.5 * 1 + 0.5 * 0.5.
            assert_eq!(found[..size], [0.75, 0.3125][..size], "{format:?}");
        }
    });
}

#[test]
fn colours_are_blended_in_order() {
    Devices::each(|device| {
        let size = [20u32, 20];
        let target = Picture::target(device, 20, 20);
        let clip = corners(size, &[[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]], 0.0, 1.0);
        let old = [0.5f32, 0.25, 1.0, 1.0];
        let new = [0.25f32, 0.5, 0.0, 0.5];
        for blend in [Blend::Replace, Blend::Over, Blend::Add, Blend::Multiply] {
            clear(device, &target, old);
            draw(device, &target, &clip, new, DrawState::default().blend(blend));
            let expected = [0, 1, 2, 3].map(|i| match blend {
                Blend::Replace => new[i],
                Blend::Over => new[i] + old[i] * (1.0 - new[3]),
                Blend::Add => new[i] + old[i],
                Blend::Multiply => new[i] * old[i],
                _ => unreachable!("not in the list"),
            });
            Picture::read(&target).expect(|_, _| expected, 1e-6);
        }
        // Many triangles over each other: the last one is seen.
        clear(device, &target, [0.0; 4]);
        let many = device.buffer_from(&(0..5000 * 3).map(|i| clip[i % 3]).collect::<Vec<_>>()).unwrap();
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK), |pass| {
                pass.draw(numbered(&many), show_number(), DrawState::default(), 0..15000, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
        Picture::read(&target).expect(|_, _| [4999.0, 0.0, 0.0, 1.0], 0.0);
    });
}

#[test]
fn unorm_targets_limit_colours_before_blending() {
    Devices::each(|device| {
        let target = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 4, 4).target()).unwrap();
        let whole = corners([4, 4], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0);
        let cases = [
            (Blend::Over, [-1.0f32, 0.0, 0.0, 0.9], 0.1f32),
            (Blend::Over, [3.0, 0.0, 0.0, 1.0], 1.0),
            (Blend::Add, [-1.0, 0.0, 0.0, 0.0], 1.0),
            (Blend::Multiply, [2.0, 0.0, 0.0, 0.0], 1.0),
            (Blend::Multiply, [-2.0, 0.0, 0.0, 0.0], 0.0),
        ];
        for (blend, color, expected) in cases {
            clear(device, &target, [1.0; 4]);
            draw(device, &target, &whole, color, DrawState { blend, ..DrawState::default() });
            for found in target.read(0).unwrap() {
                let expected = expected * 255.0;
                assert!((found as f32 - expected).abs() <= 1.0, "{blend:?} {color:?}: {found}, not {expected}");
            }
        }
    });
}

/// Blending uses what the target holds, which has the precision of its format,
/// whether the triangles belong to one draw or to several.
#[test]
fn blending_has_the_precision_of_the_target() {
    Devices::each(|device| {
        let whole: Vec<Float4> = [[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]]
            .iter()
            .cycle()
            .take(300)
            .map(|[x, y]| Vector([*x, *y, 0.5, 1.0]))
            .collect();
        for format in [TextureFormat::RGBA8Unorm, TextureFormat::BGRA8Unorm] {
            let target = device.texture(TextureDescriptor::new(format, 4, 4).target()).unwrap();
            // Less than half of a step of 1/255 is lost each time, more counts
            // as a whole one.
            for (value, expected) in [(0.4 / 255.0, 0u8), (0.6 / 255.0, 100)] {
                clear(device, &target, [0.0; 4]);
                draw(device, &target, &whole, [value; 4], DrawState::default().blend(Blend::Add));
                assert_eq!(target.read(0).unwrap(), [expected; 64], "{format:?} {value}");
            }
        }
    });
}

/// The codes of sRGB survive blending that changes nothing, all of them.
#[test]
fn blending_keeps_every_code() {
    Devices::each(|device| {
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA8UnormSRGB, 256, 1).target();
        let target = device.texture(descriptor).unwrap();
        let codes: Vec<u8> = (0..=255).flat_map(|code| [code, 255 - code, code, code]).collect();
        target.write(0, &codes).unwrap();
        let whole = [[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]].iter().cycle().take(30);
        let whole: Vec<Float4> = whole.map(|[x, y]| Vector([*x, *y, 0.5, 1.0])).collect();
        draw(device, &target, &whole, [0.0; 4], DrawState::default().blend(Blend::Over));
        assert_eq!(target.read(0).unwrap(), codes);
    });
}

/// Adding small numbers to halves gives the same in one pass and in many.
#[test]
fn small_halves_blend_alike_in_any_number_of_passes() {
    Devices::each(|device| {
        let whole = corners([4, 4], &[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], 0.5, 1.0);
        let buffer = device.buffer_from(&whole).unwrap();
        for amount in [2e-8f32, 4e-8, 1e-7, 3e-5, -4e-8] {
            let sum = |passes: u32, draws: u32| {
                let target = TextureDescriptor::new(TextureFormat::R16Float, 4, 4).target();
                let target = device.texture(target).unwrap();
                for _ in 0..passes {
                    let mut commands = device.commands();
                    let state = DrawState::default().blend(Blend::Add);
                    let color = fill(Vector([amount; 4]));
                    commands
                        .render(&Targets::new(&target, Load::Keep), |pass| {
                            (0..draws).try_for_each(|_| pass.draw(plain(&buffer), color.clone(), state, 0..3, 0..1))
                        })
                        .unwrap();
                    commands.submit().unwrap();
                }
                Picture::numbers::<half::f16>(&target.read(0).unwrap())
            };
            assert_eq!(sum(1, 40), sum(40, 1), "{amount}");
        }
    });
}
