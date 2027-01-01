use super::{Blend, Corner, Pixel, Portable, Triangle};
use crate::image::{Color, PlaneMut};
use crate::ir::{Builder, Scalar};
use crate::kernel::{Expr, Grid, KernelType, Layout, Merge, Number, Vector2, Vector3, Vector4};
use crate::{function, kernel};

/// Sorting that one invocation does alone.
#[derive(Debug)]
pub struct Heap;

impl Heap {
    /// Sorts the elements from `start` to before `end` in place, from the least to
    /// the greatest: a heap sort, which needs no memory and whose steps grow with
    /// `n log n` whatever the order was.
    ///
    /// ```
    /// use mibri::prelude::*;
    /// use mibri::render::Heap;
    ///
    /// #[kernel]
    /// fn sort_rows(values: &mut [u32], width: u32) {
    ///     let row = Grid::id().x;
    ///     Heap::sort(values, row * width, (row + 1) * width);
    /// }
    ///
    /// let device = Device::new()?;
    /// let values = device.buffer_from(&[3u32, 1, 2, 9, 7, 8])?;
    /// device.run(sort_rows(&values, 3), 2)?;
    /// assert_eq!(values.read()?, [1, 2, 3, 7, 8, 9]);
    /// # Ok::<(), mibri::Error>(())
    /// ```
    #[function]
    pub fn sort<T: Number>(values: &mut [T], start: u32, end: u32) {
        let mut size = if end > start { end - start } else { 0u32 };
        // First every element with elements below it sinks, from the last such one
        // to the top: the greatest is at the top then. After that the top goes
        // behind the rest, again and again, and what took its place sinks.
        let mut root = size / 2;
        while size > 1 {
            if root > 0 {
                root -= 1;
            } else {
                size -= 1;
                let greatest = values[start];
                values[start] = values[start + size];
                values[start + size] = greatest;
            }
            let sinking = values[start + root];
            let mut hole = root;
            loop {
                // (Not past the last element with elements below it: twice its
                // number would not fit into 32 bits in a very long part.)
                if hole >= size / 2 {
                    break;
                }
                let mut child = hole * 2 + 1;
                if child + 1 < size && values[start + child + 1] > values[start + child] {
                    child += 1;
                }
                if values[start + child] <= sinking {
                    break;
                }
                values[start + hole] = values[start + child];
                hole = child;
            }
            values[start + hole] = sinking;
        }
    }
}

/// What a vertex shader gives the fragments of its triangles.
#[derive(Debug)]
pub struct Varying;

impl Varying {
    /// The value at a place between three vertices. Each `f32` of it is the sum of
    /// those of the vertices times their weights; everything else is what the
    /// first vertex has.
    pub fn mix<V: Merge>(mut first: V, mut second: V, mut third: V, weights: Vector3<Expr<f32>>) -> V {
        let others = Layout::scalars(&mut second).into_iter().zip(Layout::scalars(&mut third));
        let mut others = others.collect::<Vec<_>>().into_iter();
        first.each(&mut |scalar| {
            let (second, third) = others.next().expect("the three values are of one type");
            if Builder::with(|builder| builder.scalar(*scalar)) == Scalar::F32 {
                let part = Expr::<f32>::from_value;
                *scalar = (part(*scalar) * weights.x + part(second) * weights.y + part(third) * weights.z).value();
            }
        });
        first
    }
}

/// The depths of the pixels, where a target has them.
pub type Depths = Option<PlaneMut<f32>>;

/// A square of pixels, which one invocation draws.
#[derive(Debug)]
pub struct Tile;

impl Tile {
    /// The tiles along a side of a block of tiles.
    pub const BLOCK: u32 = 16;

    /// The most tiles that one triangle is added to. What could reach more is added
    /// to blocks: one invocation adds a triangle everywhere, and a triangle can cover
    /// the picture.
    pub const FEW: u32 = 64;

    /// Sorts the list of each tile, or block of tiles: many invocations added to it at
    /// once, in any order.
    #[kernel]
    pub(super) fn sort(bins: &[u32], lists: &mut [u32]) {
        let bin = Grid::id().x;
        // (Before the first bin there is none: reading there gives zero.)
        Heap::sort(lists, bins[bin - 1], bins[bin]);
    }

    /// Draws the triangles of the tile at the position of the invocation, in the
    /// order of their numbers.
    ///
    /// `bins[n]` is where the list of tile `n` ends in `lists`, and the list of the
    /// next tile starts; behind the tiles come the blocks of tiles. Each list is
    /// sorted. `tile` is the pixels along a side, and the grid has a column of
    /// invocations for each column of tiles. `fragment` gives the colour
    /// of a fragment from what its vertices carry. Depths are tested and written
    /// as `test` and `write` say, where there is a picture of them.
    #[function]
    pub fn draw<A: KernelType, P: Pixel, F>(
        bins: &[u32],
        lists: &[u32],
        triangles: &[Triangle],
        varyings: &[A],
        color: PlaneMut<P>,
        #[constant] depths: Depths,
        tile: u32,
        #[constant] blend: Blend,
        #[constant] test: bool,
        #[constant] write: bool,
        #[constant] fragment: F,
    ) where
        F: FnOnce(A::Value) -> Vector4<Expr<f32>>,
    {
        let id = Grid::id();
        let size = Grid::size();
        let bin = id.y * size.x + id.x;
        let block =
            size.x * size.y + id.y / Self::BLOCK * ((size.x + Self::BLOCK - 1) / Self::BLOCK) + id.x / Self::BLOCK;
        // (Before the first bin there is none: reading there gives zero.)
        let (mut own, own_end) = (bins[bin - 1], bins[bin]);
        let (mut shared, shared_end) = (bins[block - 1], bins[block]);
        let corner = Vector2::of(id.x * tile, id.y * tile);
        while own < own_end || shared < shared_end {
            // The next one of both lists: no triangle is in both.
            let first_of_own = if own < own_end { lists[own] } else { u32::MAX };
            let first_shared = if shared < shared_end { lists[shared] } else { u32::MAX };
            let number = first_of_own.min(first_shared);
            if first_of_own < first_shared {
                own += 1;
            } else {
                shared += 1;
            }
            let triangle = triangles[number];
            let (first, last) = (triangle.first.map(|first| first as u32), triangle.last.map(|last| last as u32));
            let low = Vector2::of(first.x.max(corner.x), first.y.max(corner.y));
            let high = Vector2::of(last.x.min(corner.x + tile - 1), last.y.min(corner.y + tile - 1));
            let carried = (varyings[triangle.vertices.x], varyings[triangle.vertices.y], varyings[triangle.vertices.z]);
            // The edges at the first pixel, and what a step to the next one adds.
            let mut row = Triangle::values(triangle, Vector3::splat(low.x), Vector3::splat(low.y));
            let across = triangle.a.map(|a| a as i64 * Corner::UNIT as i64);
            let down = triangle.b.map(|b| b as i64 * Corner::UNIT as i64);
            let inset = Triangle::inset(triangle.a, triangle.b);
            for y in low.y..high.y + 1 {
                let mut next = row;
                row += down;
                for x in low.x..high.x + 1 {
                    let edges = next;
                    next += across;
                    if (edges.x | edges.y | edges.z) < 0 {
                        continue;
                    }
                    let values = (edges + inset).map(|edge| edge as f32);
                    let weights = values * triangle.weights;
                    let sum = weights.x + weights.y + weights.z;
                    let depth = Triangle::depth(triangle, values);
                    // (A NaN is not inside.)
                    let inside = depth >= 0.0 && depth <= 1.0 && sum > 0.0;
                    if !inside {
                        continue;
                    }
                    let place = y * color.width() + x;
                    if let Some(depths) = depths {
                        let nearer = depth < depths.pixels()[place];
                        if test && !nearer {
                            continue;
                        }
                        if write {
                            depths.pixels()[place] = depth;
                        }
                    }
                    let weights = weights * Portable::recip(sum);
                    let over = fragment(Varying::mix(carried.0, carried.1, carried.2, weights));
                    let pixels = color.pixels();
                    pixels[place] = P::from_color(match blend {
                        Blend::None => over,
                        Blend::Over => Color::over(over, P::to_color(pixels[place])),
                        Blend::Add => over + P::to_color(pixels[place]),
                    });
                }
            }
        }
    }
}
