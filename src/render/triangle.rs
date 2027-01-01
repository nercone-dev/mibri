use super::{Portable, Tile};
use crate::kernel::{Expr, Float3, Float4, Grid, Int3, UInt2, UInt3, Vector2, Vector3};
use crate::{KernelType, function, kernel};

/// A vertex on the screen.
///
/// A vertex that lies in front of the eye and not too far from the picture is
/// *exact*: it is moved to the nearest place of a grid of [`Corner::UNIT`] steps
/// in each pixel, so that edges between such vertices are computed with integers,
/// without any rounding. Any other vertex keeps its homogeneous coordinates.
#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
pub struct Corner {
    /// The homogeneous position in steps of the grid: column, row and w, all times
    /// `scale`. An exact vertex has its column and row here, and a w of 1.
    pub place: Float3,
    /// What the position was multiplied with: 1/w for an exact vertex, else a
    /// power of two that brings the greatest part of `place` to between 1 and 2.
    pub scale: f32,
    /// The z of the position, times `scale`: the depth of an exact vertex.
    pub depth: f32,
    /// The column and row of an exact vertex.
    pub x: i32,
    pub y: i32,
    /// 1 for an exact vertex, else 0.
    pub exact: u32,
}

impl Corner {
    /// The steps of the grid in a pixel, as a power of two.
    pub const BITS: u32 = 8;
    pub const UNIT: u32 = 1 << Self::BITS;
    /// The steps that an exact vertex lies from the first pixel at most: with
    /// this, no edge value leaves 64 bits.
    pub const REACH: f32 = (1u32 << 29) as f32;
    /// The least and the greatest w of an exact vertex, and the greatest size of
    /// its depth: what is computed from them stays far from the ends of floats.
    pub const NEAREST: f32 = 1e-18;
    pub const FARTHEST: f32 = 1e18;
    /// The greatest `c` of a line between vertices that are not exact, which is
    /// far from the end of 64 bits. (No number is that large; infinity is.)
    const LIMIT: f32 = (1u64 << 61) as f32;

    /// The vertex at a position in clip space (x and y from -1 to 1 with y up, z
    /// from 0 to 1, all times w), in a picture of `size` pixels, which are at most
    /// 65536 along each side.
    #[function]
    pub fn new(position: Float4, size: UInt2) -> Corner {
        let (width, height) = ((size.x * Self::UNIT) as f32, (size.y * Self::UNIT) as f32);
        let (x, y, z, w) = (position.x, position.y, position.z, position.w);
        // (A NaN is neither.)
        let front = w >= Self::NEAREST && w <= Self::FARTHEST;
        let scale = if front { Portable::recip(w) } else { 1.0f32 };
        let column = (x * scale * 0.5 + 0.5) * width;
        let row = (0.5 - y * scale * 0.5) * height;
        let depth = if front { Portable::div(z, w) } else { z };
        if front && column.abs() <= Self::REACH && row.abs() <= Self::REACH && depth.abs() <= Self::FARTHEST {
            let (column, row) = (column.round_ties_even(), row.round_ties_even());
            Corner { place: Vector3::of(column, row, 1.0), scale, depth, x: column as i32, y: row as i32, exact: 1u32 }
        } else {
            // (A vertex that is no number lies at zero, whose lines are zero: a triangle
            // with it has no area.)
            let known = x == x && y == y && z == z && w == w;
            let (x, y, w) = if known { (x, y, w) } else { (0.0f32, 0.0f32, 0.0f32) };
            // (Brought to about 1 first: a place in steps of the grid may be no float.)
            let near = Portable::two((-Portable::exponent(x.abs().max(y.abs()).max(w.abs()))).clamp(-100, 100));
            let (x, y, w) = (x * near, y * near, w * near);
            let place = Vector3::of((x * 0.5 + w * 0.5) * width, (w * 0.5 - y * 0.5) * height, w);
            // (Any scale above zero gives the same place: this one keeps what is
            // computed from the place inside of floats.)
            let size = place.x.abs().max(place.y.abs()).max(place.z.abs());
            let size = Portable::two((-Portable::exponent(size)).clamp(-100, 100));
            let scale = near * size;
            Corner { place: place * size, scale, depth: z * scale, x: 0i32, y: 0i32, exact: 0u32 }
        }
    }

    /// The middle of a pixel, in steps of the grid.
    #[function]
    pub fn centre(pixel: u32) -> i64 {
        pixel as i64 * Self::UNIT as i64 + (Self::UNIT / 2) as i64
    }

    /// The value of a line at a place of the grid.
    #[function]
    pub fn value(a: i32, b: i32, c: i64, x: i32, y: i32) -> i64 {
        a as i64 * x as i64 + b as i64 * y as i64 + c
    }

    /// The line from one vertex to another as `a * column + b * row + c`, which is
    /// positive to the right of the way along it (on a screen whose rows go down),
    /// and what to multiply that value with for the one of the two `place`s.
    ///
    /// Between exact vertices these are the exact integers. Else `a` and `b` are
    /// floats that were scaled by a power of two and cut off, and the line goes
    /// through the vertex that is exact, if one is. The line from the second
    /// vertex to the first is exactly the opposite in every case, so two triangles
    /// never both cover a pixel on the edge that they share, and never both leave
    /// it out.
    #[function]
    pub fn line(from: Corner, to: Corner) -> (i32, i32, i64, f32) {
        if from.exact != 0 && to.exact != 0 {
            let c = from.x as i64 * to.y as i64 - to.x as i64 * from.y as i64;
            (from.y - to.y, to.x - from.x, c, 1.0f32)
        } else {
            let line = from.place.cross(to.place);
            // Brings the greater of `a` and `b` to 28 bits; less, where `c` would
            // not fit into 60 bits beside them (the line passes far from the
            // picture then, and they matter little).
            let steep = line.x.abs().max(line.y.abs()).max(line.z.abs() * (1.0 / (1u64 << 32) as f32));
            let power = (28 - Portable::exponent(steep)).clamp(-100, 100);
            let grow = Portable::two(power);
            let (a, b) = ((line.x * grow) as i32, (line.y * grow) as i32);
            let c = if from.exact != 0 {
                -Self::value(a, b, 0i64, from.x, from.y)
            } else if to.exact != 0 {
                -Self::value(a, b, 0i64, to.x, to.y)
            } else {
                (line.z * grow).clamp(-Self::LIMIT, Self::LIMIT) as i64
            };
            (a, b, c, Portable::two(-power))
        }
    }
}

/// A triangle as tiles draw it.
#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
pub struct Triangle {
    /// The three edges, each across from the corner of its number:
    /// `a * column + b * row + c` at the middle of a pixel, in steps of the grid of
    /// [`Corner`], is zero or more for the pixels that the triangle covers.
    pub c: Vector3<i64>,
    pub a: Int3,
    pub b: Int3,
    /// The values of the edges times these are the weights of the corners at a
    /// pixel, before they are divided by their sum.
    pub weights: Float3,
    /// The sum of the values of the edges times these, times `scale`, is the
    /// depth. It lies from `nearest` to `farthest`, the least and the greatest
    /// depth of the corners, whatever rounding makes of the sum.
    pub depths: Float3,
    pub scale: f32,
    pub nearest: f32,
    pub farthest: f32,
    /// The vertex of each corner.
    pub vertices: UInt3,
    /// The first and the last column and row with pixels that it may cover. The
    /// first ones are greater than the last ones if nothing of it is drawn.
    pub first: Vector2<u16>,
    pub last: Vector2<u16>,
}

impl Triangle {
    /// Whether an edge owns the pixels whose middle lies on it: a left edge does,
    /// and so does a level one at the top (the "top-left rule"). `a` and `b` are
    /// those of an edge whose inner side is positive.
    #[function]
    pub fn owns(a: i32, b: i32) -> bool {
        a > 0 || (a == 0 && b > 0)
    }

    /// What each of three edges was moved in by: 1 for an edge that does not own
    /// its pixels, so that zero is outside for it, and 0 for one that does.
    #[function]
    pub fn inset(a: Int3, b: Int3) -> Vector3<i64> {
        a.zip(b, |a, b| if Self::owns(a, b) { 0i64 } else { 1i64 })
    }

    /// Three numbers above zero, times the power of two that brings the greatest
    /// of them to between 1 and 2.
    #[function]
    pub fn unit(values: Float3) -> Float3 {
        values * Portable::two(-Portable::exponent(values.x.max(values.y).max(values.z)))
    }

    /// The triangle of three vertices, in a picture of `size` pixels.
    ///
    /// `faces` says which triangles are drawn: its `x` is not zero for those whose
    /// vertices go clockwise on the screen, its `y` for those that go
    /// counter-clockwise.
    #[function]
    pub fn new(first: Corner, second: Corner, third: Corner, vertices: UInt3, size: UInt2, faces: UInt2) -> Triangle {
        let (a0, b0, c0, scale0) = Corner::line(second, third);
        let (a1, b1, c1, scale1) = Corner::line(third, first);
        let (a2, b2, c2, scale2) = Corner::line(first, second);
        // Twice the area in steps of the grid, or what takes its place for
        // homogeneous coordinates; positive is clockwise. Each edge has that value
        // at the corner across from it, and for an exact corner it is exact.
        let area = if first.exact != 0 {
            Corner::value(a0, b0, c0, first.x, first.y) as f32 * scale0
        } else if second.exact != 0 {
            Corner::value(a1, b1, c1, second.x, second.y) as f32 * scale1
        } else if third.exact != 0 {
            Corner::value(a2, b2, c2, third.x, third.y) as f32 * scale2
        } else {
            first.place.dot(second.place.cross(third.place))
        };
        let faced = (area > 0.0 && faces.x != 0) || (area < 0.0 && faces.y != 0);
        let turn = if area > 0.0 { 1i32 } else { -1i32 };
        let (a, b) = (Vector3::of(a0, a1, a2) * turn, Vector3::of(b0, b1, b2) * turn);
        let c = Vector3::of(c0, c1, c2) * (turn as i64) - Self::inset(a, b);

        // Only what the weights are to each other matters. (Both factors are
        // brought to 1 first: their product may be no float.)
        let scales = Self::unit(Vector3::of(first.scale, second.scale, third.scale));
        let weights = Self::unit(scales * Self::unit(Vector3::of(scale0, scale1, scale2)));
        let depths = Vector3::of(first.depth * scale0, second.depth * scale1, third.depth * scale2);

        // The pixels of the picture whose middle lies between the least and the
        // greatest place, and the depths between those of the corners; all of
        // them, where the corners are not exact.
        let exact = first.exact != 0 && second.exact != 0 && third.exact != 0;
        let end = Vector2::of(size.x as i32 - 1, size.y as i32 - 1);
        let half = (Corner::UNIT / 2) as i32;
        let pixel = |place: Expr<i32>| place >> Corner::BITS as i32;
        let (low, high, nearest, farthest) = if exact {
            let low = Vector2::of(first.x.min(second.x).min(third.x), first.y.min(second.y).min(third.y));
            let high = Vector2::of(first.x.max(second.x).max(third.x), first.y.max(second.y).max(third.y));
            (
                low.map(|low| pixel(low + half - 1).max(0)),
                high.zip(end, |high, end| pixel(high - half).min(end)),
                first.depth.min(second.depth).min(third.depth),
                first.depth.max(second.depth).max(third.depth),
            )
        } else {
            (Vector2::of(0i32, 0i32), end, f32::NEG_INFINITY, f32::INFINITY)
        };
        let visible = faced && low.x <= high.x && low.y <= high.y;
        Triangle {
            c,
            a,
            b,
            weights,
            depths,
            scale: Portable::recip(area.abs()),
            nearest,
            farthest,
            vertices,
            first: if visible { low.map(|low| low as u16) } else { Vector2::of(1u16, 1u16) },
            last: if visible { high.map(|high| high as u16) } else { Vector2::of(0u16, 0u16) },
        }
    }

    /// The depth at a pixel where the edges have these values.
    #[function]
    pub fn depth(triangle: Triangle, values: Float3) -> f32 {
        (values.dot(triangle.depths) * triangle.scale).clamp(triangle.nearest, triangle.farthest)
    }

    /// The value of each edge at the middle of a pixel of its own.
    #[function]
    pub fn values(triangle: Triangle, x: UInt3, y: UInt3) -> Vector3<i64> {
        let (a, b) = (triangle.a.map(|a| a as i64), triangle.b.map(|b| b as i64));
        triangle.c + a * x.map(|x| Corner::centre(x)) + b * y.map(|y| Corner::centre(y))
    }

    /// Whether the triangle may cover pixels of the columns and rows from `first`
    /// to `last`. It covers none if all of them lie on the outer side of one edge.
    #[function]
    pub fn reaches(triangle: Triangle, first: UInt2, last: UInt2) -> bool {
        // For each edge, the pixel that lies furthest in.
        let x = triangle.a.map(|a| if a > 0 { last.x } else { first.x });
        let y = triangle.b.map(|b| if b > 0 { last.y } else { first.y });
        let values = Self::values(triangle, x, y);
        (values.x | values.y | values.z) >= 0
    }

    /// The triangle of each three indices, or of each three vertices.
    #[kernel]
    pub(super) fn setup(
        indices: &[u32],
        corners: &[Corner],
        triangles: &mut [Triangle],
        start: u32,
        size: UInt2,
        faces: UInt2,
        #[constant] indexed: bool,
    ) {
        let number = Grid::id().x;
        let first = (start + number) * 3;
        let vertices = if indexed {
            Vector3::of(indices[first], indices[first + 1], indices[first + 2])
        } else {
            Vector3::of(first, first + 1, first + 2)
        };
        triangles[number] =
            Self::new(corners[vertices.x], corners[vertices.y], corners[vertices.z], vertices, size, faces);
    }

    /// Counts each triangle in the bins of the tiles that it reaches, or adds it to
    /// their lists, which start where the bins say. One that could reach more than
    /// [`Tile::FEW`] tiles goes to blocks of tiles instead: `tiles` is how many tiles
    /// the picture has along x and y, and the bins of the blocks lie behind theirs.
    #[kernel]
    pub(super) fn bin(
        triangles: &[Triangle],
        bins: &mut [u32],
        lists: &mut [u32],
        tile: u32,
        tiles: UInt2,
        #[constant] append: bool,
    ) {
        let number = Grid::id().x;
        let triangle = triangles[number];
        if triangle.first.x > triangle.last.x {
            return;
        }
        let (first, last) = (triangle.first.map(|first| first as u32), triangle.last.map(|last| last as u32));
        let (across, down) = (last.x / tile - first.x / tile + 1, last.y / tile - first.y / tile + 1);
        let large = across > Tile::FEW || down > Tile::FEW || across * down > Tile::FEW;
        let columns = if large { (tiles.x + Tile::BLOCK - 1) / Tile::BLOCK } else { tiles.x };
        let bins_before = if large { tiles.x * tiles.y } else { 0u32 };
        let tile = if large { tile * Tile::BLOCK } else { tile };
        for y in first.y / tile..last.y / tile + 1 {
            for x in first.x / tile..last.x / tile + 1 {
                let low = Vector2::of((x * tile).max(first.x), (y * tile).max(first.y));
                let high = Vector2::of((x * tile + tile - 1).min(last.x), (y * tile + tile - 1).min(last.y));
                if Self::reaches(triangle, low, high) {
                    let bin = bins_before + y * columns + x;
                    let place = bins.atomic_add(bin, 1);
                    if append {
                        lists[place] = number;
                    }
                }
            }
        }
    }
}
