//! Triangles become pixels as the rasterization chapter of the Vulkan
//! specification says.

mod common;

use common::Devices;
use mibri::prelude::*;
use mibri::{AddressMode, Device, Filter};

/// A picture as numbers.
struct Picture {
    width: u32,
    pixels: Vec<Float4>,
}

impl Picture {
    fn numbers<T: Element>(bytes: &[u8]) -> Vec<T> {
        bytes.chunks_exact(size_of::<T>()).map(mibri::bytemuck::pod_read_unaligned).collect()
    }

    const FORMAT: TextureFormat = TextureFormat::RGBA32Float;

    fn target(device: &Device, width: u32, height: u32) -> Texture {
        device.texture(TextureDescriptor::new(Self::FORMAT, width, height).target()).unwrap()
    }

    fn read(texture: &Texture) -> Self {
        let bytes = texture.read(0).unwrap();
        let pixels = Picture::numbers(&bytes);
        Self { width: texture.descriptor().width, pixels }
    }

    fn at(&self, x: u32, y: u32) -> [f32; 4] {
        self.pixels[(y * self.width + x) as usize].0
    }

    #[track_caller]
    fn expect(&self, expected: impl Fn(u32, u32) -> [f32; 4], tolerance: f32) {
        for (i, found) in (0u32..).zip(&self.pixels) {
            let (x, y) = (i % self.width, i / self.width);
            let expected = expected(x, y);
            let near = found.0.iter().zip(expected).all(|(a, b)| (a - b).abs() <= tolerance);
            assert!(near, "pixel {x}, {y}: {:?}, not {expected:?}", found.0);
        }
    }
}

const BLACK: Load<[f32; 4]> = Load::Clear([0.0; 4]);

#[vertex]
fn plain(corners: &[Float4]) -> Float4 {
    corners[Vertex::index()]
}

#[fragment]
fn fill(color: Float4) -> Float4 {
    color
}

/// Clip-space corners of places in pixels.
fn corners(size: [u32; 2], places: &[[f32; 2]], z: f32, w: f32) -> Vec<Float4> {
    let clip = |v: f32, size: u32| v / size as f32 * 2.0 - 1.0;
    places.iter().map(|[x, y]| Vector([clip(*x, size[0]) * w, -clip(*y, size[1]) * w, z * w, w])).collect()
}

fn draw(device: &Device, target: &Texture, corners: &[Float4], color: [f32; 4], state: DrawState) {
    let buffer = device.buffer_from(corners).unwrap();
    let mut commands = device.commands();
    commands
        .render(&Targets::new(target, Load::Keep), |pass| {
            pass.draw(plain(&buffer), fill(Vector(color)), state, 0..corners.len() as u32, 0..1)
        })
        .unwrap();
    commands.submit().unwrap();
}

fn clear(device: &Device, target: &Texture, color: [f32; 4]) {
    let mut commands = device.commands();
    commands.render(&Targets::new(target, Load::Clear(color)), |_| Ok(())).unwrap();
    commands.submit().unwrap();
}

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
fn a_triangle_covers_the_centres_inside_of_it() {
    Devices::each(|device| {
        let (w, h) = (70u32, 45u32);
        let places = [[3.3f32, 2.1], [60.7, 13.4], [21.2, 41.9]];
        let target = Picture::target(device, w, h);
        for w_clip in [1.0, 3.0] {
            for order in [[0, 1, 2], [2, 1, 0]] {
                clear(device, &target, [0.0; 4]);
                let turned = order.map(|i| places[i]);
                let clip = corners([w, h], &turned, 0.5, w_clip);
                draw(device, &target, &clip, [1.0; 4], DrawState::default());
                let side =
                    |a: [f32; 2], b: [f32; 2], x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
                let picture = Picture::read(&target);
                for y in 0..h {
                    for x in 0..w {
                        let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                        let sides = [0, 1, 2].map(|i| side(places[i], places[(i + 1) % 3], cx, cy));
                        // Hardware places corners at multiples of 1/16 or
                        // finer.
                        if sides.iter().any(|s| s.abs() < 8.0) {
                            continue;
                        }
                        let inside = sides.iter().all(|s| *s > 0.0);
                        assert_eq!(picture.at(x, y)[0] == 1.0, inside, "{x} {y}");
                    }
                }
            }
        }
    });
}

#[test]
fn shared_edges_belong_to_one_triangle() {
    Devices::each(|device| {
        let size = [64u32, 48];
        let target = Picture::target(device, size[0], size[1]);
        clear(device, &target, [0.0; 4]);
        // A fan around centres of pixels and around other places, whose edges
        // go through many centres.
        for middle in [[20.5f32, 20.5], [31.0, 23.0], [40.3, 11.7]] {
            let around: Vec<[f32; 2]> =
                vec![[0., 0.], [32., 0.], [64., 0.], [64., 48.], [30.5, 48.], [0., 48.], [0., 20.5]];
            let mut places = Vec::new();
            for (i, from) in around.iter().enumerate() {
                let mut triangle = [middle, *from, around[(i + 1) % around.len()]];
                if i % 2 == 0 {
                    triangle.swap(1, 2);
                }
                places.extend(triangle);
            }
            let clip = corners(size, &places, 0.5, 1.0);
            draw(device, &target, &clip, [1.0; 4], DrawState::default().blend(Blend::Add));
        }
        Picture::read(&target).expect(|_, _| [3.0; 4], 0.0);
    });
}

#[test]
fn rectangles_on_pixel_edges_are_exact() {
    Devices::each(|device| {
        let size = [33u32, 17];
        let target = Picture::target(device, size[0], size[1]);
        clear(device, &target, [0.0; 4]);
        let [l, t, r, b] = [3.0f32, 2.0, 30.0, 11.0];
        let clip = corners(size, &[[l, t], [r, t], [l, b], [r, b]], 0.0, 1.0);
        let state = DrawState::default().topology(Topology::TriangleStrip).blend(Blend::Add);
        draw(device, &target, &clip, [1.0, 2.0, 3.0, 4.0], state);
        let inside = |x: u32, y: u32| (3..30).contains(&x) && (2..11).contains(&y);
        let expected = |x, y| if inside(x, y) { [1.0, 2.0, 3.0, 4.0] } else { [0.0; 4] };
        Picture::read(&target).expect(expected, 0.0);
    });
}

#[test]
fn centres_on_edges_belong_to_the_lower_right() {
    Devices::each(|device| {
        // Edges through centres: top and left ones belong to the triangle.
        let size = [16u32, 16];
        let target = Picture::target(device, 16, 16);
        clear(device, &target, [0.0; 4]);
        let clip = corners(size, &[[2.5, 3.5], [9.5, 3.5], [2.5, 12.5], [9.5, 12.5]], 0.0, 1.0);
        draw(device, &target, &clip, [1.0; 4], DrawState::default().topology(Topology::TriangleStrip));
        let inside = |x: u32, y: u32| (2..9).contains(&x) && (3..12).contains(&y);
        Picture::read(&target).expect(|x, y| if inside(x, y) { [1.0; 4] } else { [0.0; 4] }, 0.0);
    });
}

#[test]
fn culling_follows_the_order_on_the_target() {
    Devices::each(|device| {
        let size = [16u32, 16];
        let clockwise = [[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]];
        let other = [clockwise[0], clockwise[2], clockwise[1]];
        let target = Picture::target(device, 16, 16);
        for (places, is_clockwise) in [(clockwise, true), (other, false)] {
            for cull in [Cull::None, Cull::Clockwise, Cull::CounterClockwise] {
                clear(device, &target, [0.0; 4]);
                let clip = corners(size, &places, 0.0, 1.0);
                draw(device, &target, &clip, [1.0; 4], DrawState::default().cull(cull));
                let left_out = match cull {
                    Cull::None => false,
                    Cull::Clockwise => is_clockwise,
                    Cull::CounterClockwise => !is_clockwise,
                };
                let expected = if left_out { 0.0 } else { 1.0 };
                Picture::read(&target).expect(|_, _| [expected; 4], 0.0);
            }
        }
    });
}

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

/// `Raw` has the layout of a buffer among the arguments.
#[repr(C)]
#[derive(Clone, Copy, Debug, KernelType)]
struct Raw {
    address: u64,
    length: u32,
    padding: u32,
}

/// A body that takes other parameters than an earlier one with the same name is
/// refused, however many draws there are: it would take numbers for addresses.
#[test]
fn draws_cannot_take_numbers_for_buffers() {
    fn number() {
        let value = Shader::argument::<Raw>().length.cast::<f32>();
        mibri::kernel::Colors::finish(float4(value, value, value, value));
    }
    fn buffer() {
        let value = View::<f32>::parameter(mibri::Access::Read).at(0u32.constant()).get();
        mibri::kernel::Colors::finish(float4(value, value, value, value));
    }
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        let list = device.buffer_from(&corners([8, 8], &[[0.0, 0.0], [16.0, 0.0], [0.0, 16.0]], 0.5, 1.0)).unwrap();
        let shader = |body: fn()| {
            let mut shader = Invocation::new(mibri::ir::Stage::Fragment, "raw", "tests/render.rs::raw");
            shader.data(&Raw { address: 16, length: 1, padding: 0 });
            shader.body(body);
            shader
        };
        for (body, draws) in [(number as fn(), 1), (buffer as fn(), 3)] {
            let mut commands = device.commands();
            let result = commands.render(&Targets::new(&target, BLACK), |pass| {
                (0..draws).try_for_each(|_| pass.draw(plain(&list), shader(body), DrawState::default(), 0..3, 0..1))
            });
            // The program that is known already may run, but nothing else.
            if result.is_ok() {
                commands.submit().unwrap();
                Picture::read(&target).expect(|_, _| [1.0; 4], 0.0);
            }
        }
    });
}

#[fragment]
fn with_size() -> Float4 {
    let size = Global::size();
    float4(size.x as f32, size.y as f32, size.z as f32, 1.0)
}

#[test]
fn shaders_know_the_size_of_their_targets() {
    Devices::each(|device| {
        let target = Picture::target(device, 16, 9);
        let list = device.buffer_from(&corners([16, 9], &[[0.0, 0.0], [32.0, 0.0], [0.0, 18.0]], 0.5, 1.0)).unwrap();
        for draws in [1, 2] {
            let mut commands = device.commands();
            commands
                .render(&Targets::new(&target, BLACK), |pass| {
                    (0..draws).try_for_each(|_| pass.draw(plain(&list), with_size(), DrawState::default(), 0..3, 0..1))
                })
                .unwrap();
            commands.submit().unwrap();
            Picture::read(&target).expect(|_, _| [16.0, 9.0, 1.0, 1.0], 0.0);
        }
    });
}

#[kernel]
fn choose(shown: &[u32], draws: &mut [DrawArguments], indexed: &mut [IndexedDrawArguments]) {
    let i = Global::id().x;
    draws[i].vertices = 3;
    draws[i].instances = shown[i];
    draws[i].first_vertex = i * 3;
    draws[i].first_instance = i;
    indexed[i].indices = 3;
    indexed[i].instances = shown[i];
    indexed[i].first_index = i * 3;
    indexed[i].vertex_offset = 1;
    indexed[i].first_instance = i;
}

#[vertex]
fn placed(corners: &[Float4]) -> (Float4, u32) {
    (corners[Vertex::index()], Vertex::instance())
}

/// A kernel chooses what is drawn, and draws beyond the indices do nothing.
#[test]
fn buffers_say_what_is_drawn() {
    const COUNT: u32 = 12;
    Devices::each(|device| {
        let size = [COUNT * 4, 4];
        let target = Picture::target(device, size[0], size[1]);
        // A triangle for each column of 4 x 4 pixels that covers most of it.
        let places = |i: u32| {
            let left = (i * 4) as f32;
            [[left, 0.0], [left + 4.0, 0.0], [left, 4.0]]
        };
        let list: Vec<_> = (0..COUNT).flat_map(|i| corners(size, &places(i), 0.5, 1.0)).collect();
        let shifted = [vec![Vector([f32::NAN; 4])], list.clone()].concat();
        let shown: Vec<u32> = (0..COUNT).map(|i| (i % 3 != 1) as u32).collect();
        let (corners, shifted) = (device.buffer_from(&list).unwrap(), device.buffer_from(&shifted).unwrap());
        let indices = device.buffer_from(&(0..COUNT * 3).collect::<Vec<_>>()).unwrap();
        let draws = device.buffer::<DrawArguments>(COUNT as usize).unwrap();
        let indexed = device.buffer::<IndexedDrawArguments>(COUNT as usize).unwrap();
        let shown_buffer = device.buffer_from(&shown).unwrap();
        // The last two draws ask for indices that do not exist.
        let few = indices.slice(..(COUNT as usize - 2) * 3);
        let state = DrawState::default();
        for is_indexed in [false, true] {
            let mut commands = device.commands();
            commands.dispatch(choose(&shown_buffer, &draws, &indexed), COUNT).unwrap();
            let result = commands.render(&Targets::new(&target, BLACK), |pass| {
                if is_indexed {
                    pass.draw_indexed_indirect(placed(&shifted), show_number(), state, &few, &indexed)
                } else {
                    pass.draw_indirect(placed(&corners), show_number(), state, &draws)
                }
            });
            if !device.info().indirect_draws {
                assert!(matches!(result, Err(mibri::Error::Unavailable(_))));
                continue;
            }
            result.unwrap();
            commands.submit().unwrap();
            let picture = Picture::read(&target);
            for i in 0..COUNT {
                let is_drawn = shown[i as usize] == 1 && !(is_indexed && i >= COUNT - 2);
                let found = picture.at(i * 4, 0);
                assert_eq!(found != [0.0; 4], is_drawn, "draw {i}, indexed: {is_indexed}: {found:?}");
                if is_drawn {
                    assert_eq!(found, [i as f32, 0.0, 0.0, 1.0], "draw {i}, indexed: {is_indexed}");
                }
            }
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

#[vertex]
fn numbered(corners: &[Float4]) -> (Float4, u32) {
    let i = Vertex::index();
    (corners[i], i / 3)
}

#[fragment]
fn show_number(#[input] number: u32) -> Float4 {
    float4(number as f32, 0.0, 0.0, 1.0)
}

#[repr(C)]
#[derive(Clone, Copy, KernelType)]
struct Passed {
    color: Float3,
    place: Float2,
    number: u32,
    sign: i32,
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

#[fragment]
fn show_passed(#[input] passed: Passed) -> (Float4, Float4, Float4) {
    let place = FragmentInput::position();
    (passed.color.extend(1.0), float4(passed.place.x, passed.place.y, passed.number as f32, passed.sign as f32), place)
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
        let mut commands = device.commands();
        commands
            .render(&all, |pass| pass.draw(passing(&clip, &colors), show_passed(), DrawState::default(), 0..3, 2..3))
            .unwrap();
        commands.submit().unwrap();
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

#[test]
fn triangles_behind_the_viewer_are_cut() {
    Devices::each(|device| {
        // The plane y = -1 below the viewer, from behind it to far away.
        let (near, far) = (0.1f32, 1000.0f32);
        let project = |x: f32, z: f32| {
            let depth = far / (far - near) * (z - near);
            Vector([x, -1.0, depth, z])
        };
        let clip = [project(-900.0, -50.0), project(900.0, -50.0), project(0.0, 900.0)];
        let (w, h) = (64u32, 64u32);
        let target = Picture::target(device, w, h);
        clear(device, &target, [0.0; 4]);
        draw(device, &target, &clip, [1.0; 4], DrawState::default());
        let picture = Picture::read(&target);
        for y in 0..h {
            // The row looks down at the plane at the distance -1 / y.
            let clip_y = 1.0 - (y as f32 + 0.5) / 32.0;
            for x in 0..w {
                let covered = picture.at(x, y)[0] == 1.0;
                if clip_y > 0.0 {
                    assert!(!covered, "{x} {y}");
                    continue;
                }
                let z = -1.0 / clip_y;
                let plane_x = ((x as f32 + 0.5) / 32.0 - 1.0) * z;
                let half = 900.0 * (900.0 - z) / 950.0;
                if (plane_x.abs() - half).abs() > 5.0 {
                    assert_eq!(covered, z > near && plane_x.abs() < half, "{x} {y}");
                }
            }
        }
    });
}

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

#[vertex]
fn instanced(offsets: &[Float2]) -> (Float4, u32) {
    let i = Vertex::index();
    let corner = float2((i & 1) as f32, (i >> 1) as f32);
    let at = (offsets[Vertex::instance()] + corner) / 8.0 - 1.0;
    (float4(at.x, at.y, 0.0, 1.0), Vertex::instance())
}

#[test]
fn instances_and_indices() {
    Devices::each(|device| {
        let offsets: Vec<Float2> = (0..256).map(|i| Vector([(i % 16) as f32, (i / 16) as f32])).collect();
        let offsets = device.buffer_from(&offsets).unwrap();
        let indices = device.buffer_from(&[9u32, 0, 1, 2, 2, 1, 3]).unwrap();
        let target = Picture::target(device, 64, 64);
        let strip = DrawState::default().topology(Topology::TriangleStrip);
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK), |pass| {
                pass.draw(instanced(&offsets), show_number(), strip, 0..4, 16..32)?;
                let part = indices.slice(1..);
                pass.draw_indexed(instanced(&offsets), show_number(), DrawState::default(), &part, 64..256)
            })
            .unwrap();
        commands.submit().unwrap();
        Picture::read(&target).expect(
            |x, y| {
                let number = (15 - y / 4) * 16 + x / 4;
                let drawn = (16..32).contains(&number) || number >= 64;
                if drawn { [number as f32, 0.0, 0.0, 1.0] } else { [0.0; 4] }
            },
            0.0,
        );
    });
}

#[test]
fn scissors_keep_draws_inside() {
    Devices::each(|device| {
        let size = [40u32, 30];
        let clip = corners(size, &[[0.0, 0.0], [80.0, 0.0], [0.0, 80.0]], 0.0, 1.0);
        let clip = device.buffer_from(&clip).unwrap();
        let target = Picture::target(device, 40, 30);
        let add = DrawState::default().blend(Blend::Add);
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK), |pass| {
                assert_eq!(pass.size(), size);
                pass.scissor(5, 9, 11, 13);
                pass.draw(plain(&clip), fill(Float4::splat(1.0)), add, 0..3, 0..1)?;
                pass.scissor(17, 1, 1000, 1000);
                pass.draw(plain(&clip), fill(Float4::splat(2.0)), add, 0..3, 0..1)?;
                pass.scissor(50, 50, 1, 1);
                pass.draw(plain(&clip), fill(Float4::splat(4.0)), add, 0..3, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
        let expected = |x: u32, y: u32| {
            let first = (5..16).contains(&x) && (9..22).contains(&y);
            let second = x >= 17 && y >= 1;
            [if first { 1.0 } else { 0.0 } + if second { 2.0 } else { 0.0 }; 4]
        };
        Picture::read(&target).expect(expected, 0.0);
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
            let mut commands = device.commands();
            commands
                .render(&Targets::new(&target, BLACK), |pass| {
                    pass.draw(numbered(&clip), holes(), DrawState::default(), 0..3, 0..1)
                })
                .unwrap();
            commands.submit().unwrap();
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
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK), |pass| {
                pass.draw(numbered(&clip), level(), DrawState::default(), 0..3, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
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
            texture.write(level, mibri::bytemuck::cast_slice(&texels)).unwrap();
        }
        let smooth = SamplerDescriptor { mipmap: Filter::Linear, ..SamplerDescriptor::LINEAR };
        let sampler = device.sampler(smooth.address(AddressMode::Repeat)).unwrap();
        let clip = corners([16, 16], &[[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]], 0.0, 1.0);
        let clip = device.buffer_from(&clip).unwrap();
        for (texels_per_pixel, level) in [(0.5f32, 0.0f32), (1.0, 0.0), (2.0, 1.0), (2.8284, 1.5), (8.0, 3.0)] {
            let target = Picture::target(device, 16, 16);
            let mut commands = device.commands();
            commands
                .render(&Targets::new(&target, BLACK), |pass| {
                    let shader = textured(&texture, &sampler, texels_per_pixel / 64.0);
                    pass.draw(plain(&clip), shader, DrawState::default(), 0..3, 0..1)
                })
                .unwrap();
            commands.submit().unwrap();
            Picture::read(&target).expect(|_, _| [level, 0.0, 0.0, 1.0], 0.02);
        }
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

/// Whatever the size of triangles is, those that share their edges cover every
/// sample once.
#[test]
fn meshes_cover_each_sample_once() {
    /// A number from 0 to 1 that looks random (the finalizer of MurmurHash3).
    fn random(seed: u32) -> f32 {
        let mut x = seed.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
        x = (x ^ x >> 16).wrapping_mul(0x85eb_ca6b);
        x = (x ^ x >> 13).wrapping_mul(0xc2b2_ae35);
        (x ^ x >> 16) as f32 / u32::MAX as f32
    }
    Devices::each(|device| {
        let size = [200u32, 120];
        for (seed, cell, samples) in [(1u32, 2.5f32, 1), (2, 7.0, 1), (3, 24.0, 1), (4, 60.0, 1), (5, 9.0, 4)] {
            let [columns, rows] = size.map(|length| (length as f32 / cell).ceil() as u32);
            // The corners at the border stay there; the others move, but not
            // so far that a triangle turns around.
            let corner = |x: u32, y: u32| {
                let moved = |at: u32, end: u32, length: u32, salt: u32| {
                    let step = length as f32 / end as f32;
                    let shift = random(seed * 7919 + (y * 1009 + x) * 2 + salt) - 0.5;
                    if at == 0 || at == end { at as f32 * step } else { (at as f32 + shift * 0.45) * step }
                };
                [moved(x, columns, size[0], 0), moved(y, rows, size[1], 1)]
            };
            let mut places = Vec::new();
            for y in 0..rows {
                for x in 0..columns {
                    let [a, b, c, d] = [corner(x, y), corner(x + 1, y), corner(x, y + 1), corner(x + 1, y + 1)];
                    // Some seen from behind.
                    if (x + y) % 3 == 0 {
                        places.extend([a, c, b, b, c, d]);
                    } else {
                        places.extend([a, b, c, b, d, c]);
                    }
                }
            }
            let clip = device.buffer_from(&corners(size, &places, 0.5, 1.0)).unwrap();
            let format = TextureFormat::RGBA16Float;
            let one = TextureDescriptor::new(format, size[0], size[1]).target();
            let target = device.texture(one).unwrap();
            let mut commands = device.commands();
            let draw = |pass: &mut mibri::render::Pass<'_>| {
                let add = DrawState::default().blend(Blend::Add);
                pass.draw(plain(&clip), fill(Float4::splat(1.0)), add, 0..places.len() as u32, 0..1)
            };
            if samples == 4 {
                let many = device.texture(one.samples(4)).unwrap();
                commands.render(&Targets::new(&many, BLACK).resolve(&target), draw).unwrap();
            } else {
                commands.render(&Targets::new(&target, BLACK), draw).unwrap();
            }
            commands.submit().unwrap();
            let found = Picture::numbers::<mibri::half::f16>(&target.read(0).unwrap());
            for (i, found) in found.iter().enumerate() {
                let (x, y) = (i / 4 % size[0] as usize, i / 4 / size[0] as usize);
                assert_eq!(found.to_f32(), 1.0, "mesh {seed}: pixel {x}, {y}");
            }
        }
    });
}

/// More triangles over each other than are looked at together.
#[test]
fn thousands_of_layers_keep_their_order() {
    Devices::each(|device| {
        const LAYERS: u32 = 5000;
        let size = [24u32, 16];
        let places = [[0.0f32, 0.0], [48.0, 0.0], [0.0, 32.0]];
        let places: Vec<_> = (0..LAYERS).flat_map(|_| places).collect();
        let clip = device.buffer_from(&corners(size, &places, 0.5, 1.0)).unwrap();
        for (state, expected) in [
            (DrawState::default(), (LAYERS - 1) as f32),
            (DrawState::default().blend(Blend::Add), (LAYERS * (LAYERS - 1) / 2) as f32),
        ] {
            let target = Picture::target(device, size[0], size[1]);
            let mut commands = device.commands();
            commands
                .render(&Targets::new(&target, BLACK), |pass| {
                    pass.draw(numbered(&clip), show_number(), state, 0..places.len() as u32, 0..1)
                })
                .unwrap();
            commands.submit().unwrap();
            // Each layer is opaque, and adding adds that, too.
            let alpha = if state.blend == Blend::Add { LAYERS as f32 } else { 1.0 };
            Picture::read(&target).expect(|_, _| [expected, 0.0, 0.0, alpha], 0.0);
        }
    });
}

#[test]
fn many_small_triangles() {
    Devices::each(|device| {
        // Two triangles for every square of 2 x 2 pixels, more than a tile's
        // mask of a small batch holds.
        let size = [256u32, 256];
        let mut places = Vec::new();
        for y in 0..128 {
            for x in 0..128 {
                let [l, t, r, b] = [x * 2, y * 2, x * 2 + 2, y * 2 + 2].map(|v| v as f32);
                places.extend([[l, t], [r, t], [l, b], [l, b], [r, t], [r, b]]);
            }
        }
        let clip = device.buffer_from(&corners(size, &places, 0.0, 1.0)).unwrap();
        let target = Picture::target(device, 256, 256);
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK), |pass| {
                let add = DrawState::default().blend(Blend::Add);
                pass.draw(numbered(&clip), show_number(), add, 0..places.len() as u32, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
        Picture::read(&target).expect(
            |x, y| {
                // The diagonal goes through two centres, which belong to the
                // triangle on the right of it.
                let second = (x % 2 + y % 2) >= 1;
                [((y / 2 * 128 + x / 2) * 2 + second as u32) as f32, 0.0, 0.0, 1.0]
            },
            0.0,
        );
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
        let whole = corners([8, 8], &[[0.0, 0.0], [16.0, 0.0], [0.0, 16.0]], 0.5, 1.0);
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
        let depth = device.texture(TextureDescriptor::new(TextureFormat::Depth32Float, 8, 8).target()).unwrap();
        let whole = device.buffer_from(&corners([8, 8], &[[0.0, 0.0], [16.0, 0.0], [0.0, 16.0]], 0.5, 1.0)).unwrap();
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK).depth(&depth, Load::Clear(1.0)), |pass| {
                pass.draw(plain(&whole), leaves_early(), DrawState::default().depth(), 0..3, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
        let found: Vec<f32> = Picture::numbers(&depth.read(0).unwrap());
        let colors: Vec<f32> = Picture::numbers(&target.read(0).unwrap());
        for (i, (found, color)) in found.into_iter().zip(colors.chunks(4)).enumerate() {
            let (deep, bright) = if i % 8 < 4 { (0.25, [0.0; 4]) } else { (0.75, [1.0; 4]) };
            assert_eq!((found, color), (deep, &bright[..]), "pixel {i}");
        }
    });
}

#[fragment]
fn wrong_stage() -> Float4 {
    float4(Global::id().x as f32, 0.0, 0.0, 1.0)
}

#[fragment]
fn together() -> Float4 {
    float4(Subgroup::add(FragmentInput::position().x), 0.0, 0.0, 1.0)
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
            assert!(matches!(result, Err(mibri::Error::Kernel(_))));
        }
        let out = device.buffer::<f32>(64).unwrap();
        assert!(matches!(device.run(derivative(&out), 64), Err(mibri::Error::Kernel(_))));
    });
}

#[test]
fn edges_stay_in_place_when_corners_are_far_away() {
    Devices::each(|device| {
        let size = 256u32;
        let target = Picture::target(device, size, size);
        for far in [1.0e3f32, 1.0e4, 1.0e5] {
            // The diagonal from the lower left to the upper right, moved a bit.
            let corner = |x: f32, y: f32| Vector([x, y, 0.5, 1.0]);
            let corners = [corner(-far, -far + 0.3), corner(far, far + 0.3), corner(far, -far)];
            clear(device, &target, [0.0; 4]);
            draw(device, &target, &corners, [1.0; 4], DrawState::default());
            let [a, b] = [corners[0], corners[1]].map(|c| c.0.map(f64::from));
            let picture = Picture::read(&target);
            for y in 0..size {
                for x in 0..size {
                    let (px, py) = ((x as f64 + 0.5) / 128.0 - 1.0, 1.0 - (y as f64 + 0.5) / 128.0);
                    let side = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
                    let distance = side / (b[0] - a[0]).hypot(b[1] - a[1]) * 128.0;
                    if distance.abs() > 0.1 {
                        assert_eq!(picture.at(x, y)[0] == 1.0, distance < 0.0, "{far}: {x} {y}, {distance}");
                    }
                }
            }
        }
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

/// Where a triangle is depends on the ratios of its corners' numbers only.
#[test]
fn corners_can_be_scaled() {
    Devices::each(|device| {
        let target = Picture::target(device, 8, 8);
        for scale in [1.0e-30f32, 1.0e-16, 1.0e-6, 1.0, 1.0e6, 1.0e13, 1.0e30] {
            clear(device, &target, [0.0; 4]);
            let corners = [[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]];
            let corners = corners.map(|[x, y]| Vector([x * scale, y * scale, 0.5 * scale, scale]));
            draw(device, &target, &corners, [1.0; 4], DrawState::default());
            Picture::read(&target).expect(|_, _| [1.0; 4], 0.0);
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

/// A draw whose steps would fill the memory of the host is an error where
/// draws are divided into steps.
#[test]
fn endless_draws_are_refused() {
    Devices::each(|device| {
        if device.backend().target().textures == mibri::ir::TextureModel::Hardware {
            return;
        }
        let target = Picture::target(device, 4, 4);
        let buffer = device.buffer_from(&[Vector([0.0f32; 4]); 3]).unwrap();
        let mut commands = device.commands();
        let result = commands.render(&Targets::new(&target, BLACK), |pass| {
            let color = fill(Vector([1.0; 4]));
            pass.draw(plain(&buffer), color, DrawState::default(), 0..3_000_000, 0..u32::MAX)
        });
        assert!(result.is_err());
    });
}

/// What a page of text and boxes is made of: many small draws in one pass, on
/// top of each other, each with its own scissor.
#[test]
fn many_draws_each_touch_their_own_pixels() {
    Devices::each(|device| {
        let size = [203u32, 117];
        let target =
            device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, size[0], size[1]).target()).unwrap();
        let mut expected = vec![[0u8; 4]; (size[0] * size[1]) as usize];
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, Load::Clear([0.0; 4])), |pass| {
                for i in 0..60u32 {
                    let [x, y] = [i * 53 % size[0], i * 31 % size[1]];
                    let [w, h] = [1 + i * 7 % 40, 1 + i * 5 % 23];
                    let (right, bottom) = ((x + w).min(size[0]), (y + h).min(size[1]));
                    // Every third is cut, and some of these are gone.
                    let cut = if i % 3 == 0 { [x + 2, y + 1, 9, 9] } else { [0, 0, size[0], size[1]] };
                    let [l, t, r, b] = [x, y, right, bottom].map(|n| n as f32);
                    let places = [[l, t], [r, t], [l, b], [l, b], [r, t], [r, b]];
                    let corners = device.buffer_from(&corners(size, &places, 0.5, 1.0))?;
                    let color = [i as u8 + 1, 255 - i as u8, 7, 255];
                    pass.scissor(cut[0], cut[1], cut[2], cut[3]);
                    let tint = Vector(color.map(|c| c as f32 / 255.0));
                    pass.draw(plain(&corners), fill(tint), DrawState::default(), 0..6, 0..1)?;
                    for py in y.max(cut[1])..bottom.min(cut[1] + cut[3]) {
                        for px in x.max(cut[0])..right.min(cut[0] + cut[2]) {
                            expected[(py * size[0] + px) as usize] = color;
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
        commands.submit().unwrap();
        assert_eq!(target.read(0).unwrap(), expected.concat());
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
        let mut commands = device.commands();
        commands
            .render(&Targets::new(&target, BLACK), |pass| {
                pass.draw(with_number(&places), is_seven(), DrawState::default(), 0..3, 0..1)
            })
            .unwrap();
        commands.submit().unwrap();
        let texels = target.read(0).unwrap();
        let covered = texels.chunks(4).filter(|texel| texel[3] == 255 && texel[0] == 0).count();
        assert_eq!(covered, 0);
    });
}

#[vertex]
fn moved(corners: &[Float4], shift: Float2) -> (Float4, u32) {
    let corner = corners[Vertex::index()];
    let shift = shift * Vertex::instance() as f32;
    (float4(corner.x + shift.x, corner.y + shift.y, corner.z, corner.w), Vertex::instance())
}

#[fragment]
fn tinted(#[input] instance: u32, colors: &[Float4], paper: Texture2D) -> Float4 {
    colors[instance] * paper.load(uint2(0, 0), 0)
}

/// Draws that differ in all that draws with the same shaders can differ in,
/// each over the ones before.
#[test]
fn small_draws_keep_to_their_own_arguments() {
    const SIZE: [u32; 2] = [90, 70];
    Devices::each(|device| {
        let paper = |level: u8| {
            let texture = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1, 1)).unwrap();
            texture.write(0, &[level, 255, level, 255]).unwrap();
            texture
        };
        let papers = [paper(255), paper(0), paper(51)];
        let mut seed = 1u32;
        let mut random = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        for indexed in [false, true] {
            let target = Picture::target(device, SIZE[0], SIZE[1]);
            let mut expected = vec![[0.0f32; 4]; (SIZE[0] * SIZE[1]) as usize];
            let mut commands = device.commands();
            let record = |pass: &mut Pass<'_>| {
                for number in 0..300 {
                    let [x, y] = SIZE.map(|size| random(size - 10));
                    let [w, h] = [1 + random(30), 1 + random(30)];
                    let (left, top, right, bottom) = (x as f32, y as f32, (x + w) as f32, (y + h) as f32);
                    let places = [[left, top], [right, top], [left, bottom], [right, bottom]];
                    // Corners at a place of their own in a buffer of their own.
                    let first = random(5);
                    let mut list = vec![Vector([f32::NAN; 4]); first as usize];
                    list.extend(corners(SIZE, &places, 0.5, 1.0));
                    let list = device.buffer_from(&list)?;
                    let instances = random(3)..3;
                    let step = [random(20) as f32, random(9) as f32];
                    let shift = Float2::new(step[0] * 2.0 / SIZE[0] as f32, -step[1] * 2.0 / SIZE[1] as f32);
                    let colors: Vec<_> =
                        (0..3).map(|_| Vector([(); 4].map(|()| random(5) as f32 / 8.0))).collect::<Vec<Float4>>();
                    let paper = number % papers.len();
                    let scissor = [random(40), random(30), 20 + random(60), 20 + random(60)];
                    pass.scissor(scissor[0], scissor[1], scissor[2], scissor[3]);
                    let shaders = (moved(&list, shift), tinted(&device.buffer_from(&colors)?, &papers[paper]));
                    let state = DrawState::default().blend(Blend::Over);
                    if indexed {
                        let indices = [0, 1, 2, 2, 1, 3].map(|i| i + first);
                        let gap = random(4) as usize;
                        let all = device.buffer_from(&[vec![0; gap], indices.to_vec()].concat())?;
                        pass.draw_indexed(shaders.0, shaders.1, state, &all.slice(gap..), instances.clone())?;
                    } else {
                        let state = state.topology(Topology::TriangleStrip);
                        pass.draw(shaders.0, shaders.1, state, first..first + 4, instances.clone())?;
                    }
                    let level = [1.0, 0.0, 0.2][paper];
                    for instance in instances {
                        let new = colors[instance as usize].0;
                        let new = [new[0] * level, new[1], new[2] * level, new[3]];
                        let (dx, dy) = (step[0] as u32 * instance, step[1] as u32 * instance);
                        for py in (y + dy).max(scissor[1])..(y + dy + h).min(scissor[1] + scissor[3]).min(SIZE[1]) {
                            for px in (x + dx).max(scissor[0])..(x + dx + w).min(scissor[0] + scissor[2]).min(SIZE[0]) {
                                let old = &mut expected[(py * SIZE[0] + px) as usize];
                                *old = std::array::from_fn(|i| new[i] + old[i] * (1.0 - new[3]));
                            }
                        }
                    }
                }
                Ok(())
            };
            commands.render(&Targets::new(&target, BLACK), record).unwrap();
            commands.submit().unwrap();
            Picture::read(&target).expect(|x, y| expected[(y * SIZE[0] + x) as usize], 1.0e-4);
        }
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
        if device.info().indirect_draws || device.backend().target().textures == mibri::ir::TextureModel::Hardware {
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
