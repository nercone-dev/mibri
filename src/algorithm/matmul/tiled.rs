//! Products of whole tiles, for matrix units.

use super::{MatMul, Matrices, MatrixViews, Part};
use crate::commands::{Commands, Dispatch};
use crate::device::BackendKind;
use crate::error::Result;
use crate::invocation::Invocation;
use crate::ir::{Builder, CompareOp, Stage, TileShape};
use crate::kernel::{Expr, Float, Flow, Group, KernelType, Language, Local, Number, Tile, Variable, View};

impl MatMul {
    /// Computes a part that consists of whole tiles, `tiles` of them with each subgroup.
    pub(super) fn tiled<T: Float, O: Float, S: Float>(
        &self,
        commands: &mut Commands,
        shape: TileShape,
        tiles: [u32; 2],
        part: Part,
        matrices: Matrices<'_, T, O>,
    ) -> Result<()> {
        let (accumulate, transposed) = (self.accumulate, self.transposed);
        let is_direct = Self::stores_tiles(commands.device(), O::SCALAR, &shape);
        let mut kernel = Invocation::new(Stage::Compute, "matmul_tiles", concat!(module_path!(), "::matmul_tiles"));
        kernel.workgroup(commands.device().info().subgroup_size);
        kernel.constant(&(shape, tiles, O::SCALAR, transposed, accumulate, is_direct));
        matrices.bind(&mut kernel, part);
        // SAFETY: the matrices are inside of the buffers.
        kernel.body(move || unsafe {
            Language::unchecked(|| {
                if is_direct {
                    Self::direct_kernel::<T, S>(shape, tiles, transposed, accumulate);
                } else {
                    Self::tile_kernel::<T, O, S>(shape, tiles, transposed, accumulate);
                }
            })
        });
        let groups = [part.columns / (shape.columns * tiles[1]), part.rows / (shape.rows * tiles[0]), 1];
        commands.dispatch(kernel, Dispatch::Groups(groups))?;
        Ok(())
    }

    /// Sums of so many tiles, row by row.
    fn accumulators<S: Float>(shape: TileShape, [down, across]: [u32; 2]) -> Vec<Vec<Tile<S>>> {
        (0..down).map(|_| (0..across).map(|_| Tile::accumulator(shape)).collect()).collect()
    }

    /// Adds the products of whole tiles to `sums`, for the output from `row` and
    /// `column` on.
    fn add_tiles<T: Float, S: Float>(
        shape: TileShape,
        transposed: [bool; 2],
        [a, b]: [View<T>; 2],
        part: <Part as KernelType>::Value,
        [row, column]: [Expr<u32>; 2],
        sums: &[Vec<Tile<S>>],
    ) {
        /// # Safety
        ///
        /// As for [`Tile::load`].
        unsafe fn load<T: Number>(
            tile: Tile<T>,
            from: View<T>,
            transposed: bool,
            row: Expr<u32>,
            column: Expr<u32>,
            stride: Expr<u32>,
        ) {
            let start = Part::place(transposed, row, column, stride);
            // SAFETY: the caller vouches for it.
            unsafe {
                if transposed { tile.load_transposed(from, start, stride) } else { tile.load(from, start, stride) }
            }
        }
        let whole = part.to / shape.inner;
        Flow::for_each(Flow::range::<u32>(0, whole), |step: Expr<u32>| {
            let k = step * shape.inner;
            let left: Vec<_> = (0..sums.len()).map(|_| Tile::<T>::a(shape)).collect();
            let right: Vec<_> = (0..sums[0].len()).map(|_| Tile::<T>::b(shape)).collect();
            for (i, tile) in (0..).zip(&left) {
                // SAFETY: whole tiles lie inside of the matrices.
                unsafe { load(*tile, a, transposed[0], row + i * shape.rows, k, part.a_stride) };
            }
            for (i, tile) in (0..).zip(&right) {
                // SAFETY: as above.
                unsafe { load(*tile, b, transposed[1], k, column + i * shape.columns, part.b_stride) };
            }
            for (left, sums) in left.iter().zip(sums) {
                for (right, sum) in right.iter().zip(sums) {
                    sum.add_product(*left, *right);
                }
            }
        });
    }

    /// The tile kernel where `c` holds sums as the matrix units make them.
    fn direct_kernel<T: Float, S: Float>(shape: TileShape, tiles: [u32; 2], transposed: [bool; 2], accumulate: bool) {
        let MatrixViews { part, a, b, c } = MatrixViews::<T, S>::parameters();
        let group = Group::id();
        let row = part.row + group.y() * (shape.rows * tiles[0]);
        let column = part.column + group.x() * (shape.columns * tiles[1]);
        let place =
            |i: usize, j: usize| (row + i as u32 * shape.rows) * part.c_stride + column + j as u32 * shape.columns;
        let sums = Self::accumulators::<S>(shape, tiles);
        let each = |act: &dyn Fn(Tile<S>, Expr<u32>)| {
            for (i, sums) in sums.iter().enumerate() {
                for (j, sum) in sums.iter().enumerate() {
                    act(*sum, place(i, j));
                }
            }
        };
        if accumulate {
            // SAFETY: whole tiles lie inside of the matrices.
            each(&|sum, place| unsafe { sum.load(c, place, part.c_stride) });
        }
        Self::add_tiles(shape, transposed, [a, b], part, [row, column], &sums);
        // SAFETY: as above.
        each(&|sum, place| unsafe { sum.store(c, place, part.c_stride) });
    }

    /// The tile kernel for other types of `c`.
    fn tile_kernel<T: Float, O: Float, S: Float>(
        shape: TileShape,
        tiles: [u32; 2],
        transposed: [bool; 2],
        accumulate: bool,
    ) {
        let MatrixViews { part, a, b, c } = MatrixViews::<T, O>::parameters();
        let (height, width) = (shape.rows * tiles[0], shape.columns * tiles[1]);
        let group = Group::id();
        let (row, column) = (part.row + group.y() * height, part.column + group.x() * width);
        let sums = Self::accumulators::<S>(shape, tiles);
        Self::add_tiles(shape, transposed, [a, b], part, [row, column], &sums);
        let whole = part.to / shape.inner;
        let results = Group::shared::<S>(height * width);
        for (i, sums) in (0..).zip(&sums) {
            for (j, sum) in (0..).zip(sums) {
                // SAFETY: the array has room for all tiles.
                unsafe { sum.store(results, i * shape.rows * width + j * shape.columns, width) };
            }
        }
        Group::barrier();
        let [lanes, ..] = Local::size();
        let write_back = |i: Expr<u32>| {
            let element = Local::index() + i * lanes;
            let write = || {
                let (r, s) = (row + element / width, column + element % width);
                let mut sum = Flow::variable(results.at(element).get());
                // The rest of the inner dimension, less than a tile.
                Flow::for_each(Flow::range::<u32>(whole * shape.inner, part.to), |k: Expr<u32>| {
                    let product = a.at(Part::place(transposed[0], r, k, part.a_stride)).get().cast::<S>()
                        * b.at(Part::place(transposed[1], k, s, part.b_stride)).get().cast::<S>();
                    sum.set(sum.get() + product);
                });
                let place = c.at(r * part.c_stride + s);
                if accumulate {
                    sum = Flow::variable(place.get().cast::<S>() + sum.get());
                }
                place.set(sum.get().cast::<O>());
            };
            if (height * width).is_multiple_of(lanes) {
                write();
            } else {
                Flow::if_then(element.compare(CompareOp::Lt, height * width), write);
            }
        };
        let steps = (height * width).div_ceil(lanes);
        if Builder::with(|b| b.target().backend) == BackendKind::CPU {
            Flow::for_each(Flow::range::<u32>(0, steps), write_back);
        } else {
            // A GPU starts the next load before the one before is done, if it
            // sees both. (For a processor so much code takes a second to compile.)
            (0..steps).for_each(|i| write_back(i.constant()));
        }
    }
}
