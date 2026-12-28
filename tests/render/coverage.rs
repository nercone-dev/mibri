//! Which pixels a triangle covers.

use super::*;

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
