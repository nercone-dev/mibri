//! What a draw draws: vertices, instances, arguments in buffers.

use super::*;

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
