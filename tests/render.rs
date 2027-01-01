//! Drawing triangles, against what `docs/rendering.md` says, computed in plain
//! Rust with integers and `f64`.

mod common;

use common::Devices;
use common::random::Random;
use mibri::prelude::*;
use mibri::render::{Blend, Corner, Cull, Heap, Pixel, Portable, Renderer, State, Target, Winding};
use mibri::{Error, Result, Uniform};

/// A vertex of the tests: its position in clip space, a colour that is mixed
/// between the vertices, and numbers that are not.
#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
struct Vertex {
    position: Float4,
    shade: Float4,
    mark: UInt4,
}

#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
struct Carried {
    shade: Float4,
    mark: UInt4,
}

#[function]
fn carry(vertex: Vertex, _bindings: ()) -> (Float4, Carried) {
    (vertex.position, Carried { shade: vertex.shade, mark: vertex.mark })
}

/// The colour that is mixed between the vertices.
#[function]
fn smooth(carried: Carried, _bindings: ()) -> Float4 {
    carried.shade
}

/// The numbers of the first vertex, in eighths: floats that are exact.
#[function]
fn flat(carried: Carried, _bindings: ()) -> Float4 {
    Vector4::of(carried.mark.x as f32, carried.mark.y as f32, carried.mark.z as f32, carried.mark.w as f32) * 0.125
}

type Smooth<P> = Renderer<Vertex, Carried, (), P>;

impl Vertex {
    /// A vertex at a place of a picture in pixels from its upper left corner, with
    /// a depth and a w.
    fn at(size: [u32; 2], x: f64, y: f64, depth: f64, w: f64) -> Self {
        let position = [(x / size[0] as f64 * 2.0 - 1.0) * w, (1.0 - y / size[1] as f64 * 2.0) * w, depth * w, w];
        let position = Float4::new(position[0] as f32, position[1] as f32, position[2] as f32, position[3] as f32);
        Self { position, shade: Float4::splat(0.0), mark: UInt4::splat(0) }
    }

    /// The vertex at the place of another one.
    fn moved(self, to: Vertex) -> Self {
        Self { position: Float4 { z: self.position.z, ..to.position }, ..self }
    }

    fn marked(self, mark: [u32; 4]) -> Self {
        Self { mark: UInt4::new(mark[0], mark[1], mark[2], mark[3]), ..self }
    }

    fn shaded(self, shade: [f32; 4]) -> Self {
        Self { shade: Float4::new(shade[0], shade[1], shade[2], shade[3]), ..self }
    }
}

/// A picture that plain Rust draws into, as the documentation says triangles are
/// drawn.
struct Canvas {
    size: [u32; 2],
    colors: Vec<[f32; 4]>,
    depths: Option<Vec<f32>>,
}

/// A pixel of a triangle: its weights in the plane of the screen and in
/// perspective, and its depth.
struct Fragment {
    flat: [f64; 3],
    weights: [f64; 3],
    depth: f64,
}

impl Canvas {
    fn new(size: [u32; 2], depths: bool) -> Self {
        let pixels = (size[0] * size[1]) as usize;
        Self { size, colors: vec![[0.0; 4]; pixels], depths: depths.then(|| vec![1.0; pixels]) }
    }

    /// The place of a vertex in steps of 1/256 of a pixel.
    fn place(&self, position: Float4) -> [i128; 2] {
        let [x, y, w] = [position.x as f64, position.y as f64, position.w as f64];
        let column = (x / w * 0.5 + 0.5) * self.size[0] as f64 * 256.0;
        let row = (0.5 - y / w * 0.5) * self.size[1] as f64 * 256.0;
        [column.round_ties_even() as i128, row.round_ties_even() as i128]
    }

    /// The fragment of a triangle at a pixel, if the triangle covers it: its
    /// middle lies inside, or on a left edge, or on a level edge at the top.
    fn fragment(&self, triangle: &[Vertex; 3], state: &State, x: u32, y: u32) -> Option<Fragment> {
        let mut corners = triangle.map(|vertex| self.place(vertex.position));
        let cross =
            |a: [i128; 2], b: [i128; 2], c: [i128; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let area = cross(corners[0], corners[1], corners[2]);
        // On a screen whose rows go down, a positive area is clockwise.
        let front = (area > 0) == (state.front == Winding::Clockwise);
        if area == 0 || (state.cull == Cull::Back && !front) || (state.cull == Cull::Front && front) {
            return None;
        }
        let mut order = [0, 1, 2];
        if area < 0 {
            corners.swap(1, 2);
            order.swap(1, 2);
        }
        let middle = [x as i128 * 256 + 128, y as i128 * 256 + 128];
        let mut flat = [0.0; 3];
        for edge in 0..3 {
            let (from, to) = (corners[(edge + 1) % 3], corners[(edge + 2) % 3]);
            let value = cross(from, to, middle);
            // Clockwise, a left edge goes up, and an edge at the top goes right.
            let owns = to[1] < from[1] || (to[1] == from[1] && to[0] > from[0]);
            if value < 0 || (value == 0 && !owns) {
                return None;
            }
            flat[order[edge]] = value as f64 / area.abs() as f64;
        }
        let over: Vec<f64> = (0..3).map(|corner| flat[corner] / triangle[corner].position.w as f64).collect();
        let sum: f64 = over.iter().sum();
        let depth = (0..3).map(|corner| over[corner] * triangle[corner].position.z as f64).sum::<f64>();
        (0.0..=1.0).contains(&depth).then(|| Fragment {
            flat,
            weights: [over[0] / sum, over[1] / sum, over[2] / sum],
            depth,
        })
    }

    /// Draws triangles in their order. `color` gives the colour of a fragment.
    fn draw(&mut self, triangles: &[[Vertex; 3]], state: &State, color: impl Fn(&[Vertex; 3], &Fragment) -> [f32; 4]) {
        for triangle in triangles {
            // No pixel beyond the corners is covered.
            let places = triangle.map(|vertex| self.place(vertex.position));
            let reach = |axis: usize| {
                let (low, high) = (
                    places.map(|place| place[axis]).into_iter().min(),
                    places.map(|place| place[axis]).into_iter().max(),
                );
                let (low, high) = (low.expect("three corners") / 256 - 1, high.expect("three corners") / 256 + 1);
                low.clamp(0, self.size[axis] as i128) as u32..high.clamp(0, self.size[axis] as i128) as u32
            };
            for y in reach(1) {
                for x in reach(0) {
                    let Some(fragment) = self.fragment(triangle, state, x, y) else { continue };
                    let pixel = (y * self.size[0] + x) as usize;
                    if let Some(depths) = &mut self.depths {
                        if state.depth_test && fragment.depth as f32 >= depths[pixel] {
                            continue;
                        }
                        if state.depth_write {
                            depths[pixel] = fragment.depth as f32;
                        }
                    }
                    let (over, under) = (color(triangle, &fragment), self.colors[pixel]);
                    self.colors[pixel] = match state.blend {
                        Blend::None => over,
                        Blend::Over => std::array::from_fn(|part| over[part] + under[part] * (1.0 - over[3])),
                        Blend::Add => std::array::from_fn(|part| over[part] + under[part]),
                    };
                }
            }
        }
    }

    /// The colour of the first vertex, as `flat` gives it.
    fn flat(triangle: &[Vertex; 3], _: &Fragment) -> [f32; 4] {
        triangle[0].mark.to_array().map(|part| part as f32 * 0.125)
    }

    /// The colours of the vertices, mixed in perspective.
    fn smooth(triangle: &[Vertex; 3], fragment: &Fragment) -> [f32; 4] {
        std::array::from_fn(|part| {
            let parts = (0..3).map(|corner| fragment.weights[corner] * triangle[corner].shade.to_array()[part] as f64);
            parts.sum::<f64>() as f32
        })
    }

    fn colors(&self) -> Vec<Float4> {
        self.colors.iter().map(|color| Float4::new(color[0], color[1], color[2], color[3])).collect()
    }
}

/// Draws triangles on a device, and gives the colours and the depths.
fn drawn<P: Pixel>(
    renderer: &mut Renderer<Vertex, Carried, (), P>,
    device: &Device,
    size: [u32; 2],
    triangles: &[[Vertex; 3]],
    state: &State,
    depths: bool,
) -> Result<(Vec<P>, Option<Vec<f32>>)> {
    let color = Image::<P>::new(device, size[0], size[1])?;
    let depth = Image::<f32>::new(device, size[0], size[1])?;
    let target = if depths { Target::with_depth(&color, &depth)? } else { Target::new(&color)? };
    depth.pixels().fill(1.0)?;
    let vertices = device.buffer_from(triangles.as_flattened())?;
    renderer.draw(&vertices, None, &(), &target, state)?;
    Ok((color.read()?, depths.then(|| depth.read()).transpose()?))
}

/// Compares pixels that have to be the same, and names the first that is not.
#[track_caller]
fn same<T: PartialEq + std::fmt::Debug>(drawn: &[T], expected: &[T], size: [u32; 2]) {
    assert_eq!(drawn.len(), expected.len());
    let differing: Vec<usize> = (0..drawn.len()).filter(|pixel| drawn[*pixel] != expected[*pixel]).collect();
    if let Some(pixel) = differing.first() {
        let (x, y, count) = (*pixel as u32 % size[0], *pixel as u32 / size[0], differing.len());
        panic!("{count} pixels differ; the one at {x}, {y} is {:?}, not {:?}", drawn[*pixel], expected[*pixel]);
    }
}

/// Compares colours that have to be the same but for the last digits.
#[track_caller]
fn close(drawn: &[Float4], expected: &[Float4], size: [u32; 2], tolerance: f32) {
    assert_eq!(drawn.len(), expected.len());
    for (pixel, (drawn, expected)) in drawn.iter().zip(expected).enumerate() {
        let (x, y) = (pixel as u32 % size[0], pixel as u32 / size[0]);
        let differs =
            drawn.to_array().iter().zip(expected.to_array()).any(|(a, b)| (a - b).abs() > tolerance || a.is_nan());
        assert!(!differs, "the pixel at {x}, {y} is {drawn:?}, not {expected:?}");
    }
}

/// A triangle with corners at places in pixels, of one flat colour.
fn triangle(size: [u32; 2], places: [[f64; 2]; 3], mark: [u32; 4]) -> [Vertex; 3] {
    places.map(|[x, y]| Vertex::at(size, x, y, 0.5, 1.0).marked(mark))
}

/// A place whose column and row are whole steps of 1/256 of a pixel, from
/// `-margin` to `size + margin`.
fn random_place(random: &mut Random, size: [u32; 2], margin: u32) -> [f64; 2] {
    let along = |random: &mut Random, size: u32| {
        random.below(((size + 2 * margin) * 256) as usize) as f64 / 256.0 - margin as f64
    };
    [along(random, size[0]), along(random, size[1])]
}

const ADD: State = State {
    cull: Cull::None,
    front: Winding::CounterClockwise,
    blend: Blend::Add,
    depth_test: false,
    depth_write: false,
};

#[test]
fn a_triangle_covers_the_pixels_whose_middle_lies_inside() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let mut random = Random::new(1);
    for size in [[64, 48], [61, 37], [5, 130]] {
        // Large and small ones, slivers, and some that share a corner or an edge
        // with the one before.
        let mut triangles: Vec<[Vertex; 3]> = Vec::new();
        let mut last = [[0.0; 2]; 3];
        for number in 0..300 {
            let mut places = [0; 3].map(|_| random_place(&mut random, size, 20));
            if number % 3 == 1 {
                let near = random_place(&mut random, size, 0);
                places = [0; 3].map(|_| {
                    [near[0] + random.below(1024) as f64 / 256.0, near[1] + random.below(1024) as f64 / 256.0]
                });
            }
            if number % 5 == 2 {
                places[0] = last[0];
                places[1] = last[random.below(3)];
            }
            last = places;
            triangles.push(triangle(size, places, [8, (number % 2) * 8, 0, 0]));
        }
        let (colors, _) = drawn(&mut renderer, &device, size, &triangles, &ADD, false)?;
        let mut canvas = Canvas::new(size, false);
        canvas.draw(&triangles, &ADD, Canvas::flat);
        same(&colors, &canvas.colors(), size);
    }
    Ok(())
}

#[test]
fn pixels_on_the_left_and_the_upper_edge_belong_to_a_triangle() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let size = [16, 12];
    // A rectangle whose edges go through the middles of pixels: the columns 3 to
    // 9 and the rows 2 to 6 lie inside, or on the left or the upper edge.
    let corners = [[3.5, 2.5], [10.5, 2.5], [10.5, 7.5], [3.5, 7.5]];
    let rectangle = |x: u32, y: u32| (3..10).contains(&x) && (2..7).contains(&y);
    // The same for a triangle with a level edge at the top and an upright one
    // on the left, and for one with those at the bottom and on the right.
    let upper = |x: u32, y: u32| rectangle(x, y) && (x - 3) * 5 + (y - 2) * 7 < 35;
    let lower = |x: u32, y: u32| rectangle(x, y) && (x - 3) * 5 + (y - 2) * 7 > 35;
    let both = [[corners[0], corners[1], corners[3]], [corners[1], corners[2], corners[3]]];
    for (places, inside) in
        [(&both[..], &rectangle as &dyn Fn(u32, u32) -> bool), (&both[..1], &upper), (&both[1..], &lower)]
    {
        for turned in [false, true] {
            let triangles: Vec<_> = places
                .iter()
                .map(|places| {
                    triangle(size, if turned { [places[2], places[1], places[0]] } else { *places }, [8, 0, 0, 0])
                })
                .collect();
            let expected: Vec<Float4> = (0..16 * 12)
                .map(|pixel| Float4::new(inside(pixel % 16, pixel / 16) as u32 as f32, 0.0, 0.0, 0.0))
                .collect();
            same(&drawn(&mut renderer, &device, size, &triangles, &ADD, false)?.0, &expected, size);
        }
    }
    Ok(())
}

/// The triangles of a net of `columns` by `rows` squares, each cut along one of
/// its diagonals, with corners at `place(column, row)`.
fn net(
    size: [u32; 2],
    columns: u32,
    rows: u32,
    place: impl Fn(u32, u32) -> [f64; 2],
    mark: [u32; 4],
) -> Vec<[Vertex; 3]> {
    let mut triangles = Vec::new();
    for row in 0..rows {
        for column in 0..columns {
            let corners =
                [place(column, row), place(column + 1, row), place(column + 1, row + 1), place(column, row + 1)];
            let halves = match (column + row) % 2 {
                0 => [[corners[0], corners[1], corners[2]], [corners[0], corners[2], corners[3]]],
                _ => [[corners[1], corners[2], corners[3]], [corners[1], corners[3], corners[0]]],
            };
            triangles.extend(halves.map(|places| triangle(size, places, mark)));
        }
    }
    triangles
}

#[test]
fn a_pixel_on_an_edge_that_two_triangles_share_is_drawn_once() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let mut random = Random::new(2);
    let once = vec![Float4::new(1.0, 0.0, 0.0, 0.0); 100 * 75];
    let size = [100, 75];

    // Corners on the corners of pixels: edges through the middles of pixels,
    // level, upright and at 45 degrees. The net reaches beyond the picture.
    let even = net(size, 30, 23, |column, row| [column as f64 * 4.0 - 8.0, row as f64 * 4.0 - 8.0], [8, 0, 0, 0]);
    same(&drawn(&mut renderer, &device, size, &even, &ADD, false)?.0, &once, size);

    // Corners on the middles of pixels.
    let middles = net(size, 30, 23, |column, row| [column as f64 * 5.0 - 9.5, row as f64 * 4.0 - 7.5], [8, 0, 0, 0]);
    same(&drawn(&mut renderer, &device, size, &middles, &ADD, false)?.0, &once, size);

    // Corners anywhere, in any order of the triangles, and of their corners.
    let mut offsets = Vec::new();
    // (Less than a third of the way to the next corner: no triangle turns over.)
    offsets.resize_with(41 * 31, || [random.below(320) as f64 / 256.0, random.below(320) as f64 / 256.0]);
    let place = |column: u32, row: u32| {
        let offset = offsets[(row * 41 + column) as usize];
        [column as f64 * 4.0 - 20.0 + offset[0], row as f64 * 4.0 - 20.0 + offset[1]]
    };
    let mut bent = net(size, 40, 30, place, [8, 0, 0, 0]);
    for at in 0..bent.len() {
        let other = random.below(bent.len());
        bent.swap(at, other);
        let turns = random.below(3);
        bent[at].rotate_left(turns);
        if random.chance(2) {
            bent[at].swap(0, 1);
        }
    }
    let mut canvas = Canvas::new(size, false);
    canvas.draw(&bent, &ADD, Canvas::flat);
    same(&canvas.colors(), &once, size);
    same(&drawn(&mut renderer, &device, size, &bent, &ADD, false)?.0, &once, size);

    // Many triangles around the middle of a pixel, whose other corners lie
    // outside of the picture.
    let around = |step: u32| {
        let angle = (step % 64) as f64 / 64.0 * std::f64::consts::TAU;
        [(37.5 + 300.0 * angle.cos()).round(), (20.5 + 300.0 * angle.sin()).round()]
    };
    let fan: Vec<_> =
        (0..64).map(|step| triangle(size, [[37.5, 20.5], around(step), around(step + 1)], [8, 0, 0, 0])).collect();
    same(&drawn(&mut renderer, &device, size, &fan, &ADD, false)?.0, &once, size);
    Ok(())
}

#[test]
fn later_triangles_are_drawn_over_earlier_ones() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let mut random = Random::new(3);
    let size = [48, 40];
    let over = State { blend: Blend::Over, ..State::default() };
    // Many triangles on the same pixels, half opaque: every other order gives
    // other colours.
    let triangles: Vec<_> = (0..2000)
        .map(|_| {
            let places = [0; 3].map(|_| random_place(&mut random, size, 10));
            triangle(size, places, [random.below(5) as u32, random.below(5) as u32, random.below(5) as u32, 4])
        })
        .collect();
    let (colors, _) = drawn(&mut renderer, &device, size, &triangles, &over, false)?;
    let mut canvas = Canvas::new(size, false);
    canvas.draw(&triangles, &over, Canvas::flat);
    same(&colors, &canvas.colors(), size);

    // Without blending the last one stays.
    let (colors, _) = drawn(&mut renderer, &device, size, &triangles, &State::default(), false)?;
    let mut canvas = Canvas::new(size, false);
    canvas.draw(&triangles, &State::default(), Canvas::flat);
    same(&colors, &canvas.colors(), size);
    Ok(())
}

#[test]
fn bytes_are_blended_as_colours_from_0_to_1() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Rgba8>::new(&device, carry, flat)?;
    let size = [8, 8];
    let whole = |mark| net(size, 1, 1, |column, row| [column as f64 * 8.0, row as f64 * 8.0], mark);
    let color = Image::<Rgba8>::new(&device, 8, 8)?;
    let target = Target::new(&color)?;
    target.clear(Rgba8::new(10, 20, 30, 255), 1.0)?;
    let draw = |renderer: &mut Smooth<Rgba8>, mark, blend| {
        let vertices = device.buffer_from(whole(mark).as_flattened())?;
        renderer.draw(&vertices, None, &(), &target, &State { blend, ..State::default() })
    };
    same(&color.read()?, &[Rgba8::new(10, 20, 30, 255); 64], size);
    // A quarter of red, half opaque, over what is there: 10 * 0.5 + 255 * 0.25.
    draw(&mut renderer, [2, 0, 0, 4], Blend::Over)?;
    same(&color.read()?, &[Rgba8::new(69, 10, 15, 255); 64], size);
    draw(&mut renderer, [1, 1, 8, 0], Blend::Add)?;
    same(&color.read()?, &[Rgba8::new(101, 42, 255, 255); 64], size);
    // What is beyond 0 and 1 becomes 0 and 255.
    draw(&mut renderer, [16, 0, 4, 8], Blend::None)?;
    same(&color.read()?, &[Rgba8::new(255, 0, 128, 255); 64], size);
    Ok(())
}

#[test]
fn nearer_triangles_hide_farther_ones_in_any_order() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let mut random = Random::new(4);
    let size = [40, 30];
    // Triangles that cut through each other: each corner has a depth of its own.
    let mut triangles: Vec<[Vertex; 3]> = (0..200)
        .map(|number| {
            let mark = [number % 7 + 1, number / 7 + 1, 1, 8];
            [0; 3].map(|_| {
                let [x, y] = random_place(&mut random, size, 10);
                Vertex::at(size, x, y, (random.below(900) + 50) as f64 / 1000.0, 1.0).marked(mark)
            })
        })
        .collect();
    let state = State::default();
    let (colors, depths) = drawn(&mut renderer, &device, size, &triangles, &state, true)?;
    let mut canvas = Canvas::new(size, true);
    canvas.draw(&triangles, &state, Canvas::flat);
    // Where two triangles cut through each other, a pixel on the cut may go
    // either way: there the depths agree to the last digits, and nowhere else.
    let expected = canvas.depths.clone().expect("it has depths");
    let depths = depths.expect("it has depths");
    let mut cuts = 0;
    for pixel in 0..colors.len() {
        assert!(
            (depths[pixel] - expected[pixel]).abs() < 1e-5,
            "the depth at {pixel} is {}, not {}",
            depths[pixel],
            expected[pixel]
        );
        cuts += (colors[pixel] != canvas.colors()[pixel]) as u32;
    }
    assert!(cuts < 8, "{cuts} pixels have the colour of another triangle");

    // The other way around, the same triangles win.
    triangles.reverse();
    let (reversed, _) = drawn(&mut renderer, &device, size, &triangles, &state, true)?;
    let differ = colors.iter().zip(&reversed).filter(|(a, b)| a != b).count();
    assert!(differ < 8, "{differ} pixels depend on the order");
    Ok(())
}

#[test]
fn depths_are_tested_and_written_as_the_state_says() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let size = [16, 16];
    let layer = |depth: f64, mark: [u32; 4]| -> Vec<[Vertex; 3]> {
        let whole = net(size, 1, 1, |column, row| [column as f64 * 16.0, row as f64 * 16.0], mark);
        whole
            .into_iter()
            .map(|triangle| triangle.map(|vertex| Vertex::at(size, 0.0, 0.0, depth, 1.0).marked(mark).moved(vertex)))
            .collect()
    };
    let color =
        |mark: [u32; 4]| vec![Float4::new(mark[0] as f32, mark[1] as f32, mark[2] as f32, mark[3] as f32) * 0.125; 256];
    let (red, green, blue) = ([8, 0, 0, 8], [0, 8, 0, 8], [0, 0, 8, 8]);
    let default = State::default();

    // Of two at the same depth, the one that was drawn first stays.
    let level = [layer(0.5, red), layer(0.5, green)].concat();
    let (colors, depths) = drawn(&mut renderer, &device, size, &level, &default, true)?;
    same(&colors, &color(red), size);
    same(&depths.expect("it has depths"), &[0.5; 256], size);

    // Nearer over farther, and farther not over nearer.
    let (colors, _) = drawn(
        &mut renderer,
        &device,
        size,
        &[layer(0.5, red), layer(0.25, green), layer(0.75, blue)].concat(),
        &default,
        true,
    )?;
    same(&colors, &color(green), size);

    // Without the test the last one is drawn, and its depth is written.
    let untested = State { depth_test: false, ..default };
    let (colors, depths) =
        drawn(&mut renderer, &device, size, &[layer(0.25, red), layer(0.75, blue)].concat(), &untested, true)?;
    same(&colors, &color(blue), size);
    same(&depths.expect("it has depths"), &[0.75; 256], size);

    // Without writing, the depths stay what they were.
    let unwritten = State { depth_write: false, ..default };
    let (colors, depths) =
        drawn(&mut renderer, &device, size, &[layer(0.5, red), layer(0.75, blue)].concat(), &unwritten, true)?;
    same(&colors, &color(blue), size);
    same(&depths.expect("it has depths"), &[1.0; 256], size);

    // Without depths nothing is tested.
    let (colors, _) =
        drawn(&mut renderer, &device, size, &[layer(0.25, red), layer(0.75, blue)].concat(), &default, false)?;
    same(&colors, &color(blue), size);
    Ok(())
}

#[test]
fn triangles_are_left_out_by_the_side_that_they_show() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let size = [16, 16];
    // The left one goes counter-clockwise on the screen, the right one clockwise.
    let left = triangle(size, [[1.0, 1.0], [1.0, 15.0], [7.0, 15.0]], [8, 0, 0, 0]);
    let right = triangle(size, [[9.0, 1.0], [15.0, 15.0], [9.0, 15.0]], [0, 8, 0, 0]);
    let both = [left, right];
    for cull in [Cull::None, Cull::Front, Cull::Back] {
        for front in [Winding::CounterClockwise, Winding::Clockwise] {
            let state = State { cull, front, ..ADD };
            let (colors, _) = drawn(&mut renderer, &device, size, &both, &state, false)?;
            let seen = [colors.iter().any(|color| color.x > 0.0), colors.iter().any(|color| color.y > 0.0)];
            let expected = match (cull, front) {
                (Cull::None, _) => [true, true],
                (Cull::Back, Winding::CounterClockwise) | (Cull::Front, Winding::Clockwise) => [true, false],
                _ => [false, true],
            };
            assert_eq!(seen, expected, "{cull:?}, front {front:?}");
            let mut canvas = Canvas::new(size, false);
            canvas.draw(&both, &state, Canvas::flat);
            same(&colors, &canvas.colors(), size);
        }
    }
    Ok(())
}

#[test]
fn floats_are_mixed_in_perspective_and_other_numbers_are_those_of_the_first_vertex() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(5);
    let size = [80, 60];
    // Each corner has a distance of its own, a colour, and numbers.
    let triangles: Vec<[Vertex; 3]> = (0..40)
        .map(|_| {
            [0; 3].map(|_| {
                let [x, y] = random_place(&mut random, size, 30);
                let shade = [0; 4].map(|_| random.below(1000) as f32 / 1000.0);
                let vertex = Vertex::at(size, x, y, 0.5, (random.below(4000) + 50) as f64 / 100.0);
                vertex.shaded(shade).marked([0; 4].map(|_| random.below(9) as u32))
            })
        })
        .collect();
    let mut canvas = Canvas::new(size, false);
    canvas.draw(&triangles, &State::default(), Canvas::smooth);
    let mut renderer = Smooth::<Float4>::new(&device, carry, smooth)?;
    let (colors, _) = drawn(&mut renderer, &device, size, &triangles, &State::default(), false)?;
    close(&colors, &canvas.colors(), size, 2e-5);

    // In the plane of the screen the colours would be others.
    let level = |triangle: &[Vertex; 3], fragment: &Fragment| -> [f32; 4] {
        std::array::from_fn(|part| {
            (0..3).map(|corner| fragment.flat[corner] * triangle[corner].shade.to_array()[part] as f64).sum::<f64>()
                as f32
        })
    };
    let mut wrong = Canvas::new(size, false);
    wrong.draw(&triangles, &State::default(), level);
    let far = wrong.colors.iter().zip(&canvas.colors).filter(|(a, b)| (a[0] - b[0]).abs() > 0.05).count();
    assert!(far > 500, "the test tells perspective from none at {far} pixels only");

    let mut canvas = Canvas::new(size, false);
    canvas.draw(&triangles, &State::default(), Canvas::flat);
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let (colors, _) = drawn(&mut renderer, &device, size, &triangles, &State::default(), false)?;
    same(&colors, &canvas.colors(), size);
    Ok(())
}

#[test]
fn what_lies_nearer_than_0_or_farther_than_1_is_cut_off() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let size = [16, 8];
    // The depth grows from the left to the right: 0 at 4.25 pixels, 1 at 12.25.
    let depth = |x: f64| (x - 4.25) / 8.0;
    let corners = [[0.0, 0.0], [16.0, 0.0], [16.0, 8.0], [0.0, 8.0]]
        .map(|[x, y]| Vertex::at(size, x, y, depth(x), 1.0).marked([8, 8, 8, 8]));
    let slope = [[corners[0], corners[1], corners[2]], [corners[0], corners[2], corners[3]]];
    for depths in [false, true] {
        let (colors, _) = drawn(&mut renderer, &device, size, &slope, &State::default(), depths)?;
        let expected: Vec<Float4> =
            (0..16 * 8).map(|pixel| Float4::splat(if (4..12).contains(&(pixel % 16)) { 1.0 } else { 0.0 })).collect();
        same(&colors, &expected, size);
    }
    Ok(())
}

/// A view from an eye: what lies `near` to `far` in front of it has the depths 0
/// to 1, and a point one unit in front that is one unit off to a side lies on the
/// edge of a square picture.
#[derive(Clone, Copy)]
struct Eye {
    size: [u32; 2],
    near: f64,
    far: f64,
}

impl Eye {
    /// A point to the right of, above and in front of the eye in clip space.
    fn clip(&self, [x, y, z]: [f64; 3]) -> [f64; 4] {
        [x, y * self.size[0] as f64 / self.size[1] as f64, (z - self.near) * self.far / (self.far - self.near), z]
    }

    fn vertex(&self, point: [f64; 3]) -> Vertex {
        let position = self.clip(point).map(|part| part as f32);
        Vertex {
            position: Float4::new(position[0], position[1], position[2], position[3]),
            shade: Float4::splat(0.0),
            mark: UInt4::splat(8),
        }
    }

    /// The depth of a triangle at the middle of a pixel that it covers, as far as
    /// that is sure: `None` where the middle lies within a 20th of a pixel of an
    /// edge, or where its depth is within a 1000th of 0 or 1.
    fn covers(&self, triangle: &[[f64; 3]; 3], x: u32, y: u32) -> Option<Option<f64>> {
        // The corners in homogeneous coordinates of pixels. One in front of the
        // eye lies on the grid of 1/256 of a pixel.
        let mut depths = [0.0; 3];
        let corners = [0, 1, 2].map(|corner| {
            let [x, y, z, w] = self.clip(triangle[corner]).map(|part| part as f32 as f64);
            let place = [(x * 0.5 + w * 0.5) * self.size[0] as f64, (w * 0.5 - y * 0.5) * self.size[1] as f64, w];
            depths[corner] = if w > 0.0 { z / w } else { z };
            match w > 0.0 {
                true => [
                    (place[0] / w * 256.0).round_ties_even() / 256.0,
                    (place[1] / w * 256.0).round_ties_even() / 256.0,
                    1.0,
                ],
                false => place,
            }
        });
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let lines = [cross(corners[1], corners[2]), cross(corners[2], corners[0]), cross(corners[0], corners[1])];
        let volume = (0..3).map(|part| corners[0][part] * lines[0][part]).sum::<f64>();
        let middle = [x as f64 + 0.5, y as f64 + 0.5, 1.0];
        // The weight of each corner over the distance of the point, and how far
        // the middle lies from each edge.
        let weights = lines.map(|line| (0..3).map(|part| line[part] * middle[part]).sum::<f64>() / volume);
        let distances = [0, 1, 2].map(|edge| weights[edge] * volume.abs() / lines[edge][0].hypot(lines[edge][1]));
        let depth = (0..3).map(|corner| weights[corner] * depths[corner]).sum::<f64>();
        let inside = distances.iter().all(|distance| *distance > 0.0);
        let sure =
            distances.iter().all(|distance| distance.abs() > 0.05) && depth.abs() > 1e-3 && (depth - 1.0).abs() > 1e-3;
        if !inside && distances.iter().any(|distance| *distance < -0.05) {
            return Some(None);
        }
        sure.then_some((inside && (0.0..=1.0).contains(&depth)).then_some(depth))
    }
}

#[test]
fn triangles_that_reach_behind_the_eye_are_drawn_where_they_are_in_front() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let mut random = Random::new(6);
    let eye = Eye { size: [72, 54], near: 0.5, far: 30.0 };
    let (mut behind, mut checked, mut covered, mut worst) = (0, 0, 0, 0.0f64);
    for _ in 0..150 {
        // Corners around the eye: in front of it, beside it and behind it.
        let triangle = [0; 3].map(|_| [0; 3].map(|_| (random.below(4000) as f64 - 2000.0) / 100.0));
        behind += triangle.iter().any(|point| point[2] <= 0.0) as u32;
        let vertices = [triangle.map(|point| eye.vertex(point))];
        let written = State { depth_write: true, ..ADD };
        let (colors, depths) = drawn(&mut renderer, &device, eye.size, &vertices, &written, true)?;
        let depths = depths.expect("it has depths");
        for (pixel, color) in colors.iter().enumerate() {
            let (x, y) = (pixel as u32 % eye.size[0], pixel as u32 / eye.size[0]);
            if let Some(expected) = eye.covers(&triangle, x, y) {
                assert_eq!(color.x, expected.is_some() as u32 as f32, "{triangle:?} at {x}, {y}");
                checked += 1;
                covered += expected.is_some() as u32;
                worst = worst.max(expected.map_or(0.0, |expected| (depths[pixel] as f64 - expected).abs()));
            }
        }
    }
    assert!(
        behind > 50 && checked > 500_000 && covered > 20_000,
        "{behind} triangles, {checked} pixels, {covered} covered"
    );
    assert!(worst < 1e-5, "depths are off by {worst}");
    Ok(())
}

#[test]
fn a_floor_under_the_eye_has_neither_gaps_nor_pixels_that_are_drawn_twice() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let eye = Eye { size: [96, 64], near: 0.25, far: 40.0 };
    // Squares of a floor, one unit below the eye, from far behind it to far in
    // front: some lie in front, some behind, and some reach from here to there.
    let (columns, rows, step) = (24, 32, 2.5);
    let corner = |column: u32, row: u32| [(column as f64 - 12.0) * step + 0.3, -1.0, (row as f64 - 12.0) * step + 0.7];
    let mut triangles = Vec::new();
    for row in 0..rows {
        for column in 0..columns {
            let corners =
                [corner(column, row), corner(column + 1, row), corner(column + 1, row + 1), corner(column, row + 1)];
            triangles.push([corners[0], corners[1], corners[2]].map(|point| eye.vertex(point)));
            triangles.push([corners[0], corners[2], corners[3]].map(|point| eye.vertex(point)));
        }
    }
    let (colors, _) = drawn(&mut renderer, &device, eye.size, &triangles, &ADD, false)?;
    let (mut floor, mut sky) = (0, 0);
    for (pixel, color) in colors.iter().enumerate() {
        let (x, y) = (pixel as u32 % eye.size[0], pixel as u32 / eye.size[0]);
        // Where the ray through the middle of the pixel meets the floor.
        let ray = [(x as f64 + 0.5) / 48.0 - 1.0, (1.0 - (y as f64 + 0.5) / 32.0) * 64.0 / 96.0];
        let distance = -1.0 / ray[1];
        let (across, ahead) = (ray[0] * distance, distance);
        let (last_across, last_ahead) = (corner(columns, 0)[0], corner(0, rows)[2]);
        let within = |value: f64, low: f64, high: f64, slack: f64| value > low + slack && value < high - slack;
        if ray[1] < 0.0
            && within(across, corner(0, 0)[0], last_across, 0.05)
            && within(ahead, eye.near, eye.far.min(last_ahead), 0.05)
        {
            assert_eq!(color.x, 1.0, "the floor at {x}, {y}");
            floor += 1;
        } else if ray[1] > 0.0 {
            assert_eq!(color.x, 0.0, "the sky at {x}, {y}");
            sky += 1;
        } else {
            assert!(color.x <= 1.0, "the pixel at {x}, {y} was drawn {} times", color.x);
        }
    }
    assert!(floor > 2000 && sky > 2000, "{floor} pixels of the floor, {sky} of the sky");
    Ok(())
}

/// Small triangles all over a picture, of colours that are half opaque.
fn crowd(random: &mut Random, size: [u32; 2], count: usize) -> Vec<[Vertex; 3]> {
    let triangles = (0..count).map(|_| {
        let [x, y] = random_place(random, size, 4);
        let places = [0; 3].map(|_| [x + random.below(2048) as f64 / 256.0, y + random.below(2048) as f64 / 256.0]);
        triangle(size, places, [random.below(5) as u32, random.below(5) as u32, random.below(5) as u32, 4])
    });
    triangles.collect()
}

const OVER: State = State { blend: Blend::Over, ..ADD };

#[test]
fn tens_of_thousands_of_triangles_are_drawn_in_their_order() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let mut random = Random::new(7);
    let size = [200, 150];
    let triangles = crowd(&mut random, size, 40_000);
    let mut canvas = Canvas::new(size, false);
    canvas.draw(&triangles, &OVER, Canvas::flat);
    same(&drawn(&mut renderer, &device, size, &triangles, &OVER, false)?.0, &canvas.colors(), size);

    // The same triangles by indices: the vertices lie in another order.
    let mut order: Vec<u32> = (0..triangles.len() as u32 * 3).collect();
    for at in 0..order.len() {
        let other = random.below(order.len());
        order.swap(at, other);
    }
    let mut vertices = vec![triangles[0][0]; order.len()];
    order.iter().zip(triangles.as_flattened()).for_each(|(place, vertex)| vertices[*place as usize] = *vertex);
    let color = Image::<Float4>::new(&device, size[0], size[1])?;
    renderer.draw(
        &device.buffer_from(&vertices)?,
        Some(&device.buffer_from(&order)?),
        &(),
        &Target::new(&color)?,
        &OVER,
    )?;
    same(&color.read()?, &canvas.colors(), size);
    Ok(())
}

#[test]
fn the_size_of_tiles_and_the_room_of_lists_change_nothing() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(8);
    let size = [90, 70];
    // Small triangles, and some that reach every tile.
    let mut triangles = crowd(&mut random, size, 3000);
    for at in (0..3000).step_by(100) {
        triangles[at] = triangle(size, [0; 3].map(|_| random_place(&mut random, size, 200)), [1, 2, 3, 4]);
    }
    let mut canvas = Canvas::new(size, false);
    canvas.draw(&triangles, &OVER, Canvas::flat);
    for (tile, limit) in
        [(16, 1 << 24), (1, 1 << 24), (7, 1 << 24), (64, 1 << 24), (1000, 1 << 24), (16, 5000), (16, 0), (3, 100)]
    {
        let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
        (renderer.tile, renderer.limit) = (tile, limit);
        same(&drawn(&mut renderer, &device, size, &triangles, &OVER, false)?.0, &canvas.colors(), size);
    }
    Ok(())
}

#[test]
fn triangles_of_any_size_and_shape_are_drawn_or_harmless() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let size = [33, 21];
    let every = vec![Float4::new(1.0, 0.0, 0.0, 0.0); 33 * 21];
    let none = vec![Float4::splat(0.0); 33 * 21];
    let red = [8, 0, 0, 0];

    // Corners far outside of the picture: where the grid still reaches, where
    // only floats do, and one triangle for the whole picture.
    for reach in [1e3, 1e5, 1.9e6, 1e7, 1e9, 1e12] {
        let huge = [triangle(size, [[-reach, -reach], [reach, -reach * 0.5], [10.0, reach]], red)];
        same(&drawn(&mut renderer, &device, size, &huge, &ADD, false)?.0, &every, size);
        // One that reaches as far, and passes the picture by.
        let beside = [triangle(size, [[-reach, -reach], [reach, -reach * 0.5], [34.0 + reach * 1e-3, -1.0]], red)];
        same(&drawn(&mut renderer, &device, size, &beside, &ADD, false)?.0, &none, size);
    }
    let whole = [triangle(size, [[0.0, 0.0], [66.0, 0.0], [0.0, 42.0]], red)];
    same(&drawn(&mut renderer, &device, size, &whole, &ADD, false)?.0, &every, size);

    // Smaller than a pixel: around the middle of one, and between middles.
    let mut one = none.clone();
    one[7 * 33 + 20] = Float4::new(1.0, 0.0, 0.0, 0.0);
    let around = [
        triangle(size, [[20.5, 7.25], [20.75, 7.75], [20.25, 7.75]], red),
        triangle(size, [[5.0, 5.0], [5.25, 5.0], [5.0, 5.25]], red),
    ];
    same(&drawn(&mut renderer, &device, size, &around, &ADD, false)?.0, &one, size);
    // The least triangle that there is, with its upper left corner on a middle.
    let least = [triangle(size, [[20.5, 7.5], [20.5 + 1.0 / 256.0, 7.5], [20.5, 7.5 + 1.0 / 256.0]], red)];
    same(&drawn(&mut renderer, &device, size, &least, &ADD, false)?.0, &one, size);

    // Without an area, and with corners that are no places: nothing is drawn, and
    // the triangle after them is.
    let nowhere = |x: f32, w: f32| {
        Vertex::at(size, 3.0, 3.0, 0.5, 1.0)
            .marked(red)
            .moved(Vertex { position: Float4::new(x, 0.3, 0.5, w), ..least[0][0] })
    };
    let mut odd = vec![
        triangle(size, [[1.0, 1.0], [9.0, 9.0], [17.0, 17.0]], red),
        triangle(size, [[4.0, 4.0], [4.0, 4.0], [20.0, 9.0]], red),
        triangle(size, [[4.0, 4.0], [4.0, 4.0], [4.0, 4.0]], red),
    ];
    for (x, w) in [
        (f32::NAN, 1.0),
        (0.5, f32::NAN),
        (f32::INFINITY, 1.0),
        (0.5, f32::INFINITY),
        (0.5, 0.0),
        (0.0, 0.0),
        (1e38, 1e-38),
        (-1e38, -1e-38),
    ] {
        odd.push([
            nowhere(x, w),
            Vertex::at(size, 30.0, 2.0, 0.5, 1.0).marked(red),
            Vertex::at(size, 2.0, 19.0, 0.5, 1.0).marked(red),
        ]);
        odd.push([nowhere(x, w), nowhere(x, w), Vertex::at(size, 2.0, 19.0, 0.5, 1.0).marked(red)]);
        odd.push([nowhere(x, w); 3]);
    }
    odd.push(around[0]);
    let colors = drawn(&mut renderer, &device, size, &odd, &ADD, false)?.0;
    // (A corner that is infinitely far away to one side is a direction, and the
    // triangle towards it may be drawn: only that it does no harm is asked.)
    assert_eq!(colors[7 * 33 + 20].x.max(1.0), colors[7 * 33 + 20].x, "the triangle after the odd ones is drawn");
    Ok(())
}

#[test]
fn pictures_of_one_pixel_and_of_many_are_drawn_into() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let red = Float4::new(1.0, 0.0, 0.0, 0.0);
    let one = [triangle([1, 1], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [8, 0, 0, 0])];
    same(&drawn(&mut renderer, &device, [1, 1], &one, &ADD, false)?.0, &[Float4::splat(0.0)], [1, 1]);
    let one = [triangle([1, 1], [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], [8, 0, 0, 0])];
    same(&drawn(&mut renderer, &device, [1, 1], &one, &ADD, false)?.0, &[red], [1, 1]);

    // Wider and higher than 2^12 pixels, and not a whole number of tiles.
    for size in [[5003, 37], [29, 4501], [1900, 1300]] {
        let (width, height) = (size[0] as f64, size[1] as f64);
        let triangles = [
            triangle(
                size,
                [[width * 0.1, height * 0.2], [width * 0.9, height * 0.4], [width * 0.3, height * 0.95]],
                [8, 0, 0, 0],
            ),
            triangle(
                size,
                [[width - 0.5, height - 0.5], [width + 7.0, height - 9.0], [width - 9.0, height + 7.0]],
                [8, 0, 0, 0],
            ),
            triangle(size, [[-3.0, -3.0], [width * 0.5, 2.0], [2.0, height * 0.5]], [8, 0, 0, 0]),
        ];
        let mut canvas = Canvas::new(size, false);
        canvas.draw(&triangles, &ADD, Canvas::flat);
        same(&drawn(&mut renderer, &device, size, &triangles, &ADD, false)?.0, &canvas.colors(), size);
    }
    Ok(())
}

#[test]
fn what_cannot_be_drawn_is_an_error_and_nothing_to_draw_is_none() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let size = [16, 16];
    let color = Image::<Float4>::new(&device, 16, 16)?;
    let target = Target::new(&color)?;
    let vertices = device.buffer_from(&triangle(size, [[0.0, 0.0], [32.0, 0.0], [0.0, 32.0]], [8, 0, 0, 0]))?;
    let invalid = |result: Result<()>| matches!(result, Err(Error::Invalid(_)));

    // Corners that are no whole triangles.
    assert!(invalid(renderer.draw(&vertices.slice(..2), None, &(), &target, &ADD)));
    assert!(invalid(renderer.draw(&vertices, Some(&device.buffer_from(&[0u32, 1, 2, 0])?), &(), &target, &ADD)));
    // Depths of another size than the colours, and pictures that are too large.
    assert!(matches!(Target::with_depth(&color, &Image::new(&device, 16, 15)?), Err(Error::Invalid(_))));
    assert!(matches!(Target::new(&Image::<Rgba8>::new(&device, (1 << 16) + 1, 1)?), Err(Error::Invalid(_))));
    // Tiles without pixels.
    renderer.tile = 0;
    assert!(invalid(renderer.draw(&vertices, None, &(), &target, &ADD)));
    renderer.tile = 16;
    // Vertices of another device.
    let other = Devices::reference();
    assert!(invalid(renderer.draw(
        &other.buffer_from(&[Vertex::at(size, 0.0, 0.0, 0.5, 1.0); 3])?,
        None,
        &(),
        &target,
        &ADD
    )));
    same(&color.read()?, &[Float4::splat(0.0); 256], size);

    // Nothing to draw, and nothing to draw into.
    renderer.draw(&device.buffer(0)?, None, &(), &target, &ADD)?;
    renderer.draw(&vertices, Some(&device.buffer(0)?), &(), &target, &ADD)?;
    renderer.draw(&device.buffer(0)?, Some(&device.buffer(0)?), &(), &target, &ADD)?;
    renderer.draw(&device.buffer(0)?, Some(&device.buffer_from(&[0u32, 1, 2])?), &(), &target, &ADD)?;
    same(&color.read()?, &[Float4::splat(0.0); 256], size);
    renderer.draw(&vertices, None, &(), &Target::new(&Image::new(&device, 0, 0)?)?, &ADD)?;
    renderer.draw(&vertices, None, &(), &Target::new(&Image::new(&device, 0, 7)?)?, &ADD)?;

    renderer.draw(&vertices, None, &(), &target, &ADD)?;
    same(&color.read()?, &[Float4::new(1.0, 0.0, 0.0, 0.0); 256], size);
    Ok(())
}

#[test]
fn indices_that_name_no_vertex_give_triangles_that_are_not_drawn() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let size = [24, 24];
    let color = Image::<Float4>::new(&device, 24, 24)?;
    let target = Target::new(&color)?;
    // More vertices than the draw that is tested has: what is left of them in
    // the renderer is no vertex of that draw.
    let many: Vec<Vertex> =
        (0..300).flat_map(|_| triangle(size, [[0.0, 0.0], [48.0, 0.0], [0.0, 48.0]], [1, 0, 0, 0])).collect();
    renderer.draw(&device.buffer_from(&many)?, None, &(), &target, &State::default())?;
    target.clear(Float4::splat(0.0), 1.0)?;

    let vertices = device.buffer_from(&triangle(size, [[0.0, 0.0], [48.0, 0.0], [0.0, 48.0]], [8, 0, 0, 0]))?;
    let indices = [0, 1, 3, 3, 4, 5, 0, 1, 2, 7, 1, 2, 0, u32::MAX, 2, 100, 200, 300, 0, 1, 1 << 31];
    renderer.draw(&vertices, Some(&device.buffer_from(&indices)?), &(), &target, &ADD)?;
    same(&color.read()?, &[Float4::new(1.0, 0.0, 0.0, 0.0); 24 * 24], size);
    Ok(())
}

/// What the shaders of the tests with bindings are given: how vertices are moved,
/// and a colour that every fragment is multiplied with.
#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
struct Camera {
    scale: Float2,
    offset: Float2,
    tint: Float4,
}

#[function]
fn project(vertex: Vertex, bindings: (Camera, Plane<Rgba8>)) -> (Float4, Carried) {
    let (camera, _) = bindings;
    let (x, y) =
        (vertex.position.x * camera.scale.x + camera.offset.x, vertex.position.y * camera.scale.y + camera.offset.y);
    (Vector4::of(x, y, vertex.position.z, vertex.position.w), Carried { shade: vertex.shade, mark: vertex.mark })
}

/// The pixel of the picture that the first two parts of the colour name, from 0
/// to 1 across it.
#[function]
fn texel(carried: Carried, bindings: (Camera, Plane<Rgba8>)) -> Float4 {
    let (camera, picture) = bindings;
    let (x, y) = (carried.shade.x * picture.width() as f32, carried.shade.y * picture.height() as f32);
    Color::to_float(picture.get(x as u32, y as u32)) * camera.tint
}

/// The same place of the picture, mixed from the pixels around it, under the
/// colour of the vertices.
#[function]
fn sampled(carried: Carried, bindings: (Camera, Plane<Rgba8>)) -> Float4 {
    let (camera, picture) = bindings;
    let place = Vector2::of(carried.shade.x * picture.width() as f32, carried.shade.y * picture.height() as f32);
    let under = picture.sample(place) * (1.0f32 / 255.0) * camera.tint;
    Color::over(Vector4::of(carried.shade.z, carried.shade.z * 0.5, 0.0, carried.shade.w) * carried.shade.w, under)
}

type Textured<P> = Renderer<Vertex, Carried, (Uniform<Camera>, Image<Rgba8>), P>;

/// A picture whose pixels are all different.
fn pattern(width: u32, height: u32) -> Vec<Rgba8> {
    (0..width * height)
        .map(|pixel| Rgba8::new((pixel % width * 7) as u8, (pixel / width * 11) as u8, (pixel * 31 % 251) as u8, 255))
        .collect()
}

#[test]
fn shaders_are_given_pictures_and_values() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Textured::<Rgba8>::new(&device, project, texel)?;
    let size = [24, 16];
    let pixels = pattern(24, 16);
    let picture = Image::from_pixels(&device, 24, 16, &pixels)?;
    // The whole picture: each corner names its own corner of the other one.
    let corners = [[0.0, 0.0], [24.0, 0.0], [24.0, 16.0], [0.0, 16.0]];
    let corners =
        corners.map(|[x, y]| Vertex::at(size, x, y, 0.5, 1.0).shaded([x as f32 / 24.0, y as f32 / 16.0, 0.0, 0.0]));
    let vertices = device.buffer_from(&corners)?;
    let indices = device.buffer_from(&[0u32, 1, 2, 0, 2, 3])?;
    let color = Image::<Rgba8>::new(&device, 24, 16)?;
    let target = Target::new(&color)?;
    let plain = Camera { scale: Float2::splat(1.0), offset: Float2::splat(0.0), tint: Float4::splat(1.0) };
    renderer.draw(&vertices, Some(&indices), &(Uniform(plain), picture.clone()), &target, &State::default())?;
    same(&color.read()?, &pixels, size);

    // Another colour, and 6 pixels to the right and 4 down: neither needs
    // another kernel.
    let moved = Camera { offset: Float2::new(0.5, -0.5), tint: Float4::new(0.5, 1.0, 0.0, 1.0), ..plain };
    target.clear(Rgba8::new(1, 2, 3, 4), 1.0)?;
    renderer.draw(&vertices, Some(&indices), &(Uniform(moved), picture.clone()), &target, &State::default())?;
    let half = |part: u8| (part as f32 * (1.0 / 255.0) * 0.5 * 255.0 + 0.5) as u8;
    let expected: Vec<Rgba8> = (0..24 * 16)
        .map(|pixel| match (pixel % 24, pixel / 24) {
            (x @ 6.., y @ 4..) => {
                let from = pixels[((y - 4) * 24 + x - 6) as usize];
                Rgba8::new(half(from.x), from.y, 0, 255)
            }
            _ => Rgba8::new(1, 2, 3, 4),
        })
        .collect();
    same(&color.read()?, &expected, size);

    // Another picture of another size.
    let small = Image::from_pixels(&device, 2, 1, &[Rgba8::new(255, 0, 0, 255), Rgba8::new(0, 0, 255, 255)])?;
    renderer.draw(&vertices, Some(&indices), &(Uniform(plain), small), &target, &State::default())?;
    let expected: Vec<Rgba8> = (0..24 * 16)
        .map(|pixel| if pixel % 24 < 12 { Rgba8::new(255, 0, 0, 255) } else { Rgba8::new(0, 0, 255, 255) })
        .collect();
    same(&color.read()?, &expected, size);
    Ok(())
}

/// A scene with all that there is: triangles around the eye with depths, a
/// picture on them, colours that are mixed in perspective, and blending.
fn scene<P: Pixel>(device: &Device) -> Result<(Vec<P>, Vec<f32>)> {
    let mut random = Random::new(9);
    let eye = Eye { size: [160, 100], near: 0.3, far: 50.0 };
    let mut corner = |spread: f64| {
        let point = [0; 3].map(|_| (random.below(2000) as f64 - 1000.0) / 1000.0 * spread);
        eye.vertex([point[0], point[1], point[2] + spread * 0.7])
            .shaded([0; 4].map(|_| random.below(1000) as f32 / 1000.0))
    };
    let mut vertices: Vec<Vertex> = (0..600).map(|_| corner(6.0)).collect();
    vertices.extend((0..90).map(|_| corner(40.0)));
    let indices: Vec<u32> = (0..2400).map(|_| random.below(vertices.len()) as u32).collect();
    let (vertices, indices) = (device.buffer_from(&vertices)?, device.buffer_from(&indices)?);

    let picture = Image::from_pixels(device, 16, 12, &pattern(16, 12))?;
    let camera =
        Camera { scale: Float2::new(0.9, 1.1), offset: Float2::new(0.05, -0.1), tint: Float4::new(1.0, 0.8, 0.9, 1.0) };
    let bindings = (Uniform(camera), picture);
    let (color, depth) = (Image::<P>::new(device, 160, 100)?, Image::<f32>::new(device, 160, 100)?);
    let target = Target::with_depth(&color, &depth)?;
    depth.pixels().fill(1.0)?;
    let mut renderer = Textured::<P>::new(device, project, sampled)?;
    renderer.draw(
        &vertices,
        Some(&indices.slice(..1500)),
        &bindings,
        &target,
        &State { cull: Cull::Back, ..State::default() },
    )?;
    let over = State { blend: Blend::Over, depth_write: false, ..State::default() };
    renderer.draw(&vertices, Some(&indices.slice(1500..2100)), &bindings, &target, &over)?;
    renderer.draw(
        &vertices,
        Some(&indices.slice(2100..)),
        &bindings,
        &target,
        &State { blend: Blend::Add, depth_test: false, ..over },
    )?;
    Ok((color.read()?, depth.read()?))
}

#[test]
fn every_device_draws_the_same_picture_to_the_bit() -> Result<()> {
    let (tested, reference) = (Devices::tested(), Devices::reference());
    let size = [160, 100];
    let (bytes, depths) = scene::<Rgba8>(&tested)?;
    let (expected, expected_depths) = scene::<Rgba8>(&reference)?;
    same(&bytes, &expected, size);
    same(
        &depths.iter().map(|depth| depth.to_bits()).collect::<Vec<_>>(),
        &expected_depths.iter().map(|depth| depth.to_bits()).collect::<Vec<_>>(),
        size,
    );
    // (Much of the picture is drawn into, and much of it more than once.)
    let drawn = depths.iter().filter(|depth| **depth < 1.0).count();
    assert!(drawn > 8000, "{drawn} pixels have a depth");

    let (floats, _) = scene::<Float4>(&tested)?;
    let (expected, _) = scene::<Float4>(&reference)?;
    let bits = |colors: &[Float4]| colors.iter().map(|color| color.to_array().map(f32::to_bits)).collect::<Vec<_>>();
    same(&bits(&floats), &bits(&expected), size);
    Ok(())
}

#[kernel]
fn sort_rows(values: &mut [u32], starts: &[u32]) {
    let row = Grid::id().x;
    Heap::sort(values, starts[row], starts[row + 1]);
}

#[test]
fn parts_of_a_buffer_are_sorted_in_place() -> Result<()> {
    let device = Devices::tested();
    let mut random = Random::new(10);
    // Parts of every length up to 40, and longer ones: in any order, in order,
    // the other way around, and all the same. One part ends before it starts.
    let lengths: Vec<usize> = (0..40).chain([100, 1000, 4097, 30_000]).collect();
    let mut values = vec![7u32; 5];
    let mut starts = vec![5u32];
    for (at, length) in lengths.iter().enumerate() {
        values.extend((0..*length).map(|i| match at % 4 {
            0 | 1 => random.below(*length * 2) as u32,
            2 => i as u32,
            _ => (length - i) as u32 / 3,
        }));
        starts.push(values.len() as u32);
    }
    values.extend([9; 5]);
    starts.extend([values.len() as u32 - 5, 3]);
    let mut expected = values.clone();
    starts
        .windows(2)
        .filter(|ends| ends[0] < ends[1])
        .for_each(|ends| expected[ends[0] as usize..ends[1] as usize].sort());
    let buffer = device.buffer_from(&values)?;
    device.run(sort_rows(&buffer, &device.buffer_from(&starts)?), starts.len() as u32 - 1)?;
    assert!(buffer.read()? == expected, "the parts are not sorted, or others were changed");
    Ok(())
}

#[kernel]
fn invert(values: &mut [f32]) {
    let i = Grid::id().x;
    values[i] = Portable::recip(values[i]);
}

#[test]
fn reciprocals_are_within_two_units_in_the_last_place_and_the_same_everywhere() -> Result<()> {
    let (device, reference) = (Devices::tested(), Devices::reference());
    // Every number from 1 to 2, and some with other exponents.
    let mut numbers: Vec<f32> = (0..1u32 << 23).map(|digits| f32::from_bits(127 << 23 | digits)).collect();
    let mut random = Random::new(11);
    numbers.extend(
        (0..1 << 20)
            .map(|_| f32::from_bits(random.next() as u32))
            .filter(|number| number.is_normal() && number.abs() < 8e37),
    );
    let values = device.buffer_from(&numbers)?;
    device.run(invert(&values), values.count()?)?;
    let inverses = values.read()?;
    for (number, inverse) in numbers.iter().zip(&inverses) {
        let exact = 1.0 / *number as f64;
        let unit = (f32::from_bits((exact as f32).to_bits() + 1) - exact as f32).abs() as f64;
        assert!((*inverse as f64 - exact).abs() <= 2.0 * unit, "1/{number} is {exact}, not {inverse}");
    }
    let expected = reference.buffer_from(&numbers[1 << 22..])?;
    reference.run(invert(&expected), expected.count()?)?;
    assert!(inverses[1 << 22..] == expected.read()?, "devices differ");

    let ends = [
        0.0,
        -0.0,
        1e-39,
        f32::MIN_POSITIVE,
        1.0,
        -4.0,
        8e37,
        1e38,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let values = device.buffer_from(&ends)?;
    device.run(invert(&values), 12)?;
    let inverses = values.read()?;
    let infinite = f32::INFINITY;
    assert_eq!(
        inverses[..11],
        [infinite, -infinite, infinite, 1.0 / f32::MIN_POSITIVE, 1.0, -0.25, 1.0 / 8e37, 0.0, 0.0, 0.0, -0.0]
    );
    assert!(inverses[11].is_nan() && inverses[10].is_sign_negative() && inverses[1].is_sign_negative());
    Ok(())
}

#[kernel]
fn place(positions: &[Float4], corners: &mut [Corner], size: UInt2) {
    let i = Grid::id().x;
    corners[i] = Corner::new(positions[i], size);
}

#[test]
fn vertices_in_front_of_the_eye_lie_on_a_grid_of_256_steps_in_a_pixel() -> Result<()> {
    let device = Devices::tested();
    let size = [640u32, 480];
    // Places in pixels, with a w: on the grid, between its steps, and outside.
    let places = [
        [0.0, 0.0, 1.0],
        [640.0, 480.0, 1.0],
        [100.5, 200.25, 7.0],
        [3.0 + 0.3 / 256.0, 5.0 - 0.3 / 256.0, 0.01],
        [-6e4, 6e4, 1.0],
        [9.0, 9.0, 1e-18],
    ];
    let positions = places.map(|[x, y, w]| Vertex::at(size, x, y, 0.25, w).position);
    let corners = device.buffer(8)?;
    let outside =
        [Float4::new(0.0, 0.0, 0.0, 0.0), Float4::new(0.0, 0.0, 0.5, -1.0), Float4::new(2.2e6 / 320.0, 0.0, 0.5, 1.0)];
    device.run(
        place(&device.buffer_from(&[positions.as_slice(), &outside[..2]].concat())?, &corners, UInt2::new(640, 480)),
        8,
    )?;
    let corners: Vec<Corner> = corners.read()?;
    for (corner, [x, y, _]) in corners.iter().zip(places) {
        assert_eq!((corner.exact, corner.x, corner.y), (1, (x * 256.0).round() as i32, (y * 256.0).round() as i32));
        assert_eq!((corner.place, corner.depth), (Float3::new(corner.x as f32, corner.y as f32, 1.0), 0.25));
    }
    // Any other vertex keeps its homogeneous place, times a power of two that
    // brings its greatest part to between 1 and 2.
    assert!(corners[6..].iter().all(|corner| corner.exact == 0));
    let scale = 1.0 / 65536.0;
    assert_eq!((corners[7].scale, corners[7].depth), (scale, 0.5 * scale));
    assert_eq!(corners[7].place, Float3::new(-320.0 * 256.0, -240.0 * 256.0, -1.0) * scale);
    // Beyond 2^21 pixels the grid ends.
    let corners = device.buffer(1)?;
    device.run(place(&device.buffer_from(&outside[2..])?, &corners, UInt2::new(640, 480)), 1)?;
    assert_eq!(corners.read()?[0].exact, 0);
    Ok(())
}

/// Two triangles for a shape with four corners at places in pixels, each with a
/// depth and a w.
fn sheet(size: [u32; 2], corners: [[f64; 4]; 4], mark: [u32; 4]) -> [[Vertex; 3]; 2] {
    let corners = corners.map(|[x, y, depth, w]| Vertex::at(size, x, y, depth, w).marked(mark));
    [[corners[0], corners[1], corners[2]], [corners[0], corners[2], corners[3]]]
}

#[test]
fn triangles_of_one_depth_have_that_depth_at_every_pixel() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    for size in [[100, 75], [640, 480]] {
        let (width, height) = (size[0] as f64, size[1] as f64);
        let whole = |depth: f64, w: [f64; 4]| {
            let corners = [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]];
            sheet(
                size,
                [0, 1, 2, 3].map(|corner| [corners[corner][0], corners[corner][1], depth, w[corner]]),
                [8, 0, 0, 8],
            )
        };
        let inner = [[3.3, 3.3], [width - 6.6, 3.3], [width - 3.3, height - 9.9], [3.3, height - 3.3]];
        let red = vec![Float4::new(1.0, 0.0, 0.0, 1.0); (size[0] * size[1]) as usize];
        for depth in [0.5, 0.3, 0.0, 0.999] {
            // A second shape in the same plane is not nearer anywhere: the first
            // one stays.
            let second = sheet(size, inner.map(|[x, y]| [x, y, depth, 1.0]), [0, 8, 0, 8]);
            let triangles = [whole(depth, [1.0; 4]), second].concat();
            let (colors, depths) = drawn(&mut renderer, &device, size, &triangles, &State::default(), true)?;
            same(&colors, &red, size);
            same(&depths.expect("it has depths"), &vec![depth as f32; red.len()], size);
        }
        // The farthest plane, as a sky has it: z is w, whatever w is.
        for w in [[1.0; 4], [0.7; 4], [3.0, 10.0, 0.9, 123.4], [1e-3, 5e3, 77.7, 0.11]] {
            let (colors, depths) = drawn(
                &mut renderer,
                &device,
                size,
                &whole(1.0, w),
                &State { depth_test: false, ..State::default() },
                true,
            )?;
            same(&colors, &red, size);
            same(&depths.expect("it has depths"), &vec![1.0; red.len()], size);
        }
    }
    Ok(())
}

#[test]
fn colours_and_depths_of_huge_triangles_and_of_any_w_are_right() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, smooth)?;
    let size = [33, 21];
    let shades = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
    let check = |renderer: &mut Smooth<Float4>, corners: [[f64; 4]; 3]| -> Result<()> {
        let corners = [0, 1, 2].map(|corner| {
            let [x, y, depth, w] = corners[corner];
            Vertex::at(size, x, y, depth, w).shaded(shades[corner])
        });
        let (colors, depths) = drawn(renderer, &device, size, &[corners], &State::default(), true)?;
        let mut canvas = Canvas::new(size, true);
        canvas.draw(&[corners], &State::default(), Canvas::smooth);
        close(&colors, &canvas.colors(), size, 1e-4);
        let (depths, expected) = (depths.expect("it has depths"), canvas.depths.expect("it has depths"));
        let worst = depths.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let places = corners.map(|vertex| middle_place(&vertex, size));
        assert!(worst < 1e-5, "{places:?}: depths differ by {worst}");
        Ok(())
    };
    // Corners far outside of the picture: on the grid, and beyond it.
    for reach in [1e3, 1e5, 1.9e6, 1e7, 1e8, 1e9, 1e12] {
        check(&mut renderer, [[-reach, -reach, 0.2, 1.0], [reach, -reach * 0.5, 0.5, 1.0], [10.0, reach, 0.9, 1.0]])?;
        check(&mut renderer, [[-40.0, -30.0, 0.2, 1.0], [reach, 3.0, 0.5, 1.0], [10.0, 50.0, 0.9, 1.0]])?;
    }
    // Any w that an exact vertex can have.
    for w in [3e-18, 1e-10, 1e10, 3e17] {
        check(&mut renderer, [[-3.0, -2.0, 0.2, w], [50.0, 3.0, 0.5, w * 3.0], [10.0, 40.0, 0.9, w * 0.5]])?;
    }
    // And any other: such vertices are off the grid, so no middle of a pixel may
    // lie on an edge here.
    for w in [1e-33, 1e-25, 1e25, 1e33] {
        check(&mut renderer, [[-3.25, -2.125, 0.2, w], [50.25, 3.375, 0.5, w * 3.0], [10.75, 40.875, 0.9, w * 0.5]])?;
        check(&mut renderer, [[-3.25, -2.125, 0.2, 1.0], [50.25, 3.375, 0.5, w * 3.0], [10.75, 40.875, 0.9, w * 0.5]])?;
        check(&mut renderer, [[-3.25, -2.125, 0.2, w], [50.25, 3.375, 0.5, 1.0 / w], [10.75, 40.875, 0.9, 7.0]])?;
    }
    Ok(())
}

#[test]
fn a_pixel_under_a_vertex_is_drawn_once_also_if_other_vertices_are_off_the_grid() -> Result<()> {
    let device = Devices::tested();
    let mut renderer = Smooth::<Float4>::new(&device, carry, flat)?;
    let mut random = Random::new(12);
    let size = [64, 64];
    let once = vec![Float4::new(1.0, 0.0, 0.0, 0.0); 64 * 64];
    for trial in 0..120 {
        // Triangles around a vertex on the middle of a pixel. Their other corners
        // lie far away or behind the eye, in the direction of the angles.
        let middle = Vertex::at(size, random.below(64) as f64 + 0.5, random.below(64) as f64 + 0.5, 0.5, 1.0)
            .marked([8, 0, 0, 0]);
        let count = 5 + random.below(8);
        let mut angles: Vec<f64> = (0..count)
            .map(|step| (step as f64 + random.below(800) as f64 / 1000.0) / count as f64 * std::f64::consts::TAU)
            .collect();
        angles.push(angles[0]);
        let corner = |angle: f64, number: usize| {
            let (x, y) = (middle_place(&middle, size)[0], middle_place(&middle, size)[1]);
            match (trial + number * (trial % 2)) % 3 {
                0 => Vertex::at(size, x + 1e7 * angle.cos(), y + 1e7 * angle.sin(), 0.5, 1.0),
                1 => Vertex::at(size, x - 40.0 * angle.cos(), y - 40.0 * angle.sin(), 0.5, -1.0),
                _ => Vertex::at(size, x + 300.0 * angle.cos(), y + 300.0 * angle.sin(), 0.5, 1.0),
            }
        };
        let fan: Vec<[Vertex; 3]> =
            (0..count).map(|step| [middle, corner(angles[step], step), corner(angles[step + 1], step + 1)]).collect();
        let fan: Vec<[Vertex; 3]> =
            fan.into_iter().map(|triangle| triangle.map(|vertex| vertex.marked([8, 0, 0, 0]))).collect();
        same(&drawn(&mut renderer, &device, size, &fan, &ADD, false)?.0, &once, size);
    }
    Ok(())
}

/// The place of a vertex in pixels.
fn middle_place(vertex: &Vertex, size: [u32; 2]) -> [f64; 2] {
    let position = vertex.position;
    [
        (position.x / position.w * 0.5 + 0.5) as f64 * size[0] as f64,
        (0.5 - position.y / position.w * 0.5) as f64 * size[1] as f64,
    ]
}

#[test]
fn very_small_depths_are_the_same_on_every_device() -> Result<()> {
    let (tested, reference) = (Devices::tested(), Devices::reference());
    let size = [64, 48];
    for depth in [1e-20, 1e-28, 1e-31, 1e-33, 1e-36] {
        let triangles = [[[3.0, 2.0], [60.0, 10.0], [20.0, 45.0]]
            .map(|[x, y]| Vertex::at(size, x, y, depth, 1.0).marked([8, 0, 0, 0]))];
        let on = |device: &Device| -> Result<Vec<u32>> {
            let mut renderer = Smooth::<Float4>::new(device, carry, flat)?;
            let (_, depths) = drawn(&mut renderer, device, size, &triangles, &State::default(), true)?;
            Ok(depths.expect("it has depths").iter().map(|depth| depth.to_bits()).collect())
        };
        let depths = on(&tested)?;
        same(&depths, &on(&reference)?, size);
        assert!(depths.contains(&(depth as f32).to_bits()), "no pixel has the depth {depth}");
    }
    Ok(())
}

#[test]
fn a_target_is_cleared_to_a_colour_and_a_depth() -> Result<()> {
    let device = Devices::tested();
    let (color, depth) = (Image::<Rgba8>::new(&device, 7, 5)?, Image::<f32>::new(&device, 7, 5)?);
    Target::with_depth(&color, &depth)?.clear(Rgba8::new(1, 2, 3, 4), 0.75)?;
    assert_eq!((color.read()?, depth.read()?), (vec![Rgba8::new(1, 2, 3, 4); 35], vec![0.75; 35]));
    Target::new(&color)?.clear(Rgba8::new(9, 8, 7, 6), 0.25)?;
    assert_eq!((color.read()?, depth.read()?), (vec![Rgba8::new(9, 8, 7, 6); 35], vec![0.75; 35]));
    Ok(())
}

#[kernel]
fn divide(values: &[f32], divisors: &[f32], quotients: &mut [f32], exponents: &mut [i32], powers: &mut [f32]) {
    let i = Grid::id().x;
    quotients[i] = Portable::div(values[i], divisors[i]);
    exponents[i] = Portable::exponent(values[i]);
    powers[i] = Portable::two(exponents[i]);
}

#[test]
fn quotients_are_within_one_unit_in_the_last_place_and_the_same_everywhere() -> Result<()> {
    let (device, reference) = (Devices::tested(), Devices::reference());
    let mut random = Random::new(13);
    // Numbers of every size from 1e-18 to 1e18 whose quotient is of such a size
    // too, with either sign; then numbers divided by themselves, and products
    // divided by one of the two that they are of.
    let number = |random: &mut Random, least: f64, most: f64| {
        let size = (least.ln() + random.below(1 << 24) as f64 / (1 << 24) as f64 * (most.ln() - least.ln())).exp();
        (if random.chance(2) { -size } else { size }) as f32
    };
    let mut values = Vec::new();
    let mut divisors = Vec::new();
    for round in 0..600_000 {
        let divisor = number(&mut random, 1.1e-18, 9e17);
        let quotient =
            number(&mut random, (1.1e-18 / divisor.abs() as f64).max(1.1e-18), (9e17 / divisor.abs() as f64).min(9e17));
        let whole = (random.below(4095) + 1) as f32;
        values.push(match round % 3 {
            0 => divisor * quotient,
            1 => divisor,
            _ => number(&mut random, 1.0, 4096.0).round() * whole,
        });
        divisors.push(if round % 3 == 2 { whole } else { divisor });
    }
    let on = |device: &Device, values: &[f32], divisors: &[f32]| -> Result<(Vec<f32>, Vec<i32>, Vec<f32>)> {
        let count = values.len();
        let (quotients, exponents, powers) = (device.buffer(count)?, device.buffer(count)?, device.buffer(count)?);
        let (values, divisors) = (device.buffer_from(values)?, device.buffer_from(divisors)?);
        device.run(divide(&values, &divisors, &quotients, &exponents, &powers), count as u32)?;
        Ok((quotients.read()?, exponents.read()?, powers.read()?))
    };
    let (quotients, exponents, powers) = on(&device, &values, &divisors)?;
    let mut rounded = 0;
    for (at, quotient) in quotients.iter().enumerate() {
        let exact = values[at] as f64 / divisors[at] as f64;
        let unit = (f32::from_bits((exact as f32).to_bits() + 1) - exact as f32).abs() as f64;
        assert!(
            (*quotient as f64 - exact).abs() <= unit,
            "{} / {} is {exact}, not {quotient}",
            values[at],
            divisors[at]
        );
        rounded += (*quotient == exact as f32) as u32;
        if at % 3 != 0 {
            assert_eq!(*quotient as f64, exact, "{} / {}", values[at], divisors[at]);
        }
        // The power of two that the size of a number is at least.
        let (size, power) = (values[at].abs() as f64, 2.0f64.powi(exponents[at]));
        assert!(power <= size && size < power * 2.0 && powers[at] as f64 == power, "the exponent of {}", values[at]);
    }
    assert!(rounded > 590_000, "{rounded} quotients are rounded as division rounds");
    let expected = on(&reference, &values, &divisors)?;
    assert!((quotients, exponents, powers) == expected, "devices differ");

    // Beyond those sizes: the number times the reciprocal of the other.
    let ends = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 5.0),
        (0.0, 0.0),
        (3e-30, 1e-30),
        (1e30, 1e-30),
        (f32::NAN, 1.0),
        (1.0, f32::INFINITY),
    ];
    let (values, divisors): (Vec<f32>, Vec<f32>) = ends.into_iter().unzip();
    let (quotients, exponents, powers) = on(&device, &values, &divisors)?;
    assert_eq!(quotients[..3], [f32::INFINITY, -f32::INFINITY, 0.0]);
    assert!(
        quotients[3].is_nan()
            && (quotients[4] - 3.0).abs() < 1e-6
            && quotients[5] == f32::INFINITY
            && quotients[6].is_nan()
    );
    assert_eq!(quotients[7], 0.0);
    assert_eq!((exponents[0], exponents[2], exponents[4], exponents[6]), (0, -127, -99, 128));
    assert_eq!((powers[0], powers[2], powers[6]), (1.0, f32::MIN_POSITIVE, 2.0f32.powi(127)));
    Ok(())
}

/// Where the vertices of a triangle lie is what they carry.
#[function]
fn as_given(vertex: Float4, _bindings: ()) -> (Float4, f32) {
    (vertex, vertex.w)
}

#[function]
fn white(_carried: f32, _bindings: ()) -> Float4 {
    Vector4::of(1.0, 1.0, 1.0, 1.0)
}

/// How many pixels of 64 by 64 one triangle covers.
fn covered(device: &Device, corners: [[f32; 4]; 3]) -> Result<usize> {
    let mut renderer = Renderer::<Float4, f32, (), Rgba8>::new(device, as_given, white)?;
    let target = Target::new(&Image::<Rgba8>::new(device, 64, 64)?)?;
    let vertices = device.buffer_from(&corners.map(|[x, y, z, w]| Float4::new(x, y, z, w)))?;
    renderer.draw(&vertices, None, &(), &target, &State::default())?;
    Ok(target.color().read()?.iter().filter(|pixel| pixel.x != 0).count())
}

#[test]
fn triangles_with_a_vertex_that_is_no_number_are_not_drawn() -> Result<()> {
    let device = Devices::tested();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (corner, part) in (0..3).flat_map(|corner| (0..4).map(move |part| (corner, part))) {
            for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                let mut corners =
                    order.map(|i| [[-0.5, -0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0], [0.5, 0.0, 0.5, 1.0]][i]);
                corners[corner][part] = bad;
                assert_eq!(covered(&device, corners)?, 0, "{corners:?}");
            }
        }
    }
    Ok(())
}

/// The third corner lies so far to the right that the two edges to it are level.
#[test]
fn triangles_reach_as_far_as_floats_do() -> Result<()> {
    let device = Devices::tested();
    for far in [1.0e20f32, 1.0e30, 1.0e34, 1.0e35, 1.0e38, f32::MAX] {
        let corners = [[-0.5, -0.5, 0.5, 1.0], [-0.5, 0.5, 0.5, 1.0], [far, 0.0, 0.5, 1.0]];
        // 48 pixels from the left corner to the right side, 32 from top to bottom.
        assert_eq!(covered(&device, corners)?, 48 * 32, "{far:e}");
    }
    Ok(())
}
