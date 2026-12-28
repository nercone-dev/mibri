//! Products of matrices.

mod general;
mod tiled;
mod widened;

use crate::buffer::Buffer;
use crate::commands::Commands;
use crate::device::{BackendKind, Device, DeviceKind};
use crate::error::{Error, Result};
use crate::ir::{Scalar, TileShape};
use crate::kernel::Float;
use crate::program::Invocation;

/// What the kernels of [`MatMul`] have to know: sizes, strides, and the part
/// of the output they compute.
#[repr(C)]
#[derive(Clone, Copy, Debug, mibri_macros::KernelType)]
struct Part {
    a_stride: u32,
    b_stride: u32,
    c_stride: u32,
    row: u32,
    column: u32,
    rows: u32,
    columns: u32,
    /// The range of the inner dimension.
    from: u32,
    to: u32,
}

/// The matrix product `c = a * b`, with matrices stored row after row.
///
/// Uses the matrix units of the device where it has any ([`Tile`](crate::kernel::Tile)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatMul {
    /// Rows of `a` and `c`.
    pub rows: u32,
    /// Columns of `a` and rows of `b`.
    pub inner: u32,
    /// Columns of `b` and `c`.
    pub columns: u32,
    /// Elements from a row to the next, for `a`, `b` and `c`.
    pub strides: [u32; 3],
    /// Whether `a` and `b` are stored column after column. Their strides are
    /// then the elements from a column to the next.
    pub transposed: [bool; 2],
    /// Adds the product to what `c` holds instead of replacing it.
    pub accumulate: bool,
}

impl MatMul {
    /// Fewer subgroups with matrix units than this leave a part of a GPU idle.
    const MANY: u32 = 256;
    /// Tiles a subgroup computes, along both axes of `c`.
    const TILES: u32 = 2;
    /// The same for a thread of a processor, at most.
    const CACHED_TILES: u32 = 4;
    /// The part of a product that whole tiles have to cover on a processor.
    const COVERED: f64 = 0.75;
    /// Workgroups that the threads of a processor can share evenly.
    const SHARED: u32 = 64;

    /// Matrices without gaps between their rows.
    pub const fn new(rows: u32, inner: u32, columns: u32) -> Self {
        Self { rows, inner, columns, strides: [inner, columns, columns], transposed: [false; 2], accumulate: false }
    }

    /// Says that `a` or `b` is stored column after column, without gaps
    /// between the columns. Set other [`strides`](Self::strides) after this.
    ///
    /// Weights of neural networks are often stored so that `x * W` needs
    /// `b` this way: `MatMul::new(tokens, inputs, outputs).transposed(false, true)`
    /// takes the row of weights for each output.
    pub const fn transposed(self, a: bool, b: bool) -> Self {
        let a_stride = if a { self.rows } else { self.inner };
        let b_stride = if b { self.inner } else { self.columns };
        Self { transposed: [a, b], strides: [a_stride, b_stride, self.strides[2]], ..self }
    }

    /// How many elements lie between the starts of two rows (or columns, if transposed) of `a`, `b` and `c`.
    pub const fn strides(self, a: u32, b: u32, c: u32) -> Self {
        Self { strides: [a, b, c], ..self }
    }

    /// Adds the product to what `c` holds, instead of replacing it.
    pub const fn accumulate(self) -> Self {
        Self { accumulate: true, ..self }
    }

    /// Sums are computed with at least 32 bits, except in matrix units that
    /// only have 16.
    pub fn record<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let stored = |rows, columns, transposed| if transposed { (columns, rows) } else { (rows, columns) };
        let (a_rows, a_columns) = stored(self.rows, self.inner, self.transposed[0]);
        let (b_rows, b_columns) = stored(self.inner, self.columns, self.transposed[1]);
        let sizes = [
            (a_rows, a_columns, self.strides[0], a.len()),
            (b_rows, b_columns, self.strides[1], b.len()),
            (self.rows, self.columns, self.strides[2], c.len()),
        ];
        for ((rows, columns, stride, length), name) in sizes.into_iter().zip(["a", "b", "c"]) {
            let end = rows.saturating_sub(1) as u64 * stride as u64 + columns as u64;
            if rows == 0 || columns == 0 || stride < columns {
                return Err(Error::Invalid(format!("the matrix {name} has rows of no or too many elements")));
            }
            if end > length as u64 || end > u32::MAX as u64 {
                return Err(Error::Invalid(format!("the matrix {name} does not fit into its buffer or 2^32 elements")));
            }
        }
        if c.overlaps(a) || c.overlaps(b) {
            return Err(Error::Invalid("a product cannot be written over its factors".to_owned()));
        }
        // A packed column vector is also one contiguous row. Make this
        // explicit so the compiler sees unit stride along the inner axis,
        // even when the other factor has padding between its rows.
        let mut product = *self;
        if self.columns == 1 && !self.transposed[1] && self.strides[1] == 1 {
            product.transposed[1] = true;
            product.strides[1] = self.inner;
        }
        if self.rows == 1 && self.transposed[0] && self.strides[0] == 1 {
            product.transposed[0] = false;
            product.strides[0] = self.inner;
        }
        commands.together(|commands| product.parts(commands, a, b, c))
    }

    /// Divides the product between the kernels.
    fn parts<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let [a_stride, b_stride, c_stride] = self.strides;
        let (rows, columns) = (self.rows, self.columns);
        let whole = Part { a_stride, b_stride, c_stride, row: 0, column: 0, rows, columns, from: 0, to: self.inner };
        let device = commands.device().clone();
        let target = device.backend().target();
        let alignment = target.tile_alignment as u64;
        let is_aligned = |shape: &TileShape| {
            // From one tile to the next, along both axes and in both factors.
            let steps = [shape.rows, shape.inner, shape.columns, a_stride, b_stride];
            let starts = [a.pointer().address(), b.pointer().address()];
            steps.iter().map(|n| *n as u64 * T::SCALAR.size() as u64).chain(starts).all(|n| n.is_multiple_of(alignment))
        };
        let fits = |shape: &&TileShape| shape.a == T::SCALAR && shape.b == T::SCALAR && is_aligned(shape);
        let mut shapes: Vec<_> = target.tiles.iter().filter(fits).copied().collect();
        // The most precise sums, of the largest tiles.
        let precise = shapes.iter().map(|shape| shape.accumulator.size()).max();
        shapes.retain(|shape| Some(shape.accumulator.size()) == precise && shape.inner <= self.inner);
        shapes.sort_by_key(|shape| std::cmp::Reverse(shape.rows * shape.inner * shape.columns));
        // Prefer complete coverage for short batches. A 12-row tile
        // would leave a second kernel to compute the last four of 16.
        if device.info().kind == DeviceKind::CPU && rows <= 16 {
            shapes.sort_by_key(|s| rows % s.rows);
        }
        self.cover(commands, &shapes, whole, a, b, c)
    }

    /// Computes a part of the output: as much as possible with whole tiles of
    /// the first shape, and what is left at the edges with the shapes after it,
    /// or without any.
    fn cover<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        shapes: &[TileShape],
        part: Part,
        a: &Buffer<T>,
        b: &Buffer<T>,
        c: &Buffer<O>,
    ) -> Result<()> {
        let Some((shape, smaller)) = shapes.split_first() else {
            return match T::SCALAR {
                Scalar::F64 => self.general::<T, O, f64>(commands, part, a, b, c),
                _ => self.general::<T, O, f32>(commands, part, a, b, c),
            };
        };
        // Several tiles share what is loaded for them, if that leaves enough
        // subgroups to do. A single one is still better than none.
        let lengths = [(part.rows, shape.rows), (part.columns, shape.columns)];
        let tiles = if commands.device().info().kind == DeviceKind::CPU {
            // One thread takes many, as it has a cache for them, if there are
            // enough for all threads.
            let tiles = |most: u32| lengths.map(|(length, tile)| (length / tile).clamp(1, most));
            let groups = |[down, across]: [u32; 2]| {
                (part.rows / (shape.rows * down)).saturating_mul(part.columns / (shape.columns * across))
            };
            let is_enough = |tiles: &[u32; 2]| groups(*tiles) >= Self::SHARED;
            (2..=Self::CACHED_TILES).rev().map(tiles).find(is_enough).unwrap_or([1; 2])
        } else {
            let [down, across] = lengths.map(|(length, tile)| length / (tile * Self::TILES));
            let is_large = down.saturating_mul(across) >= Self::MANY;
            [down, across].map(|count| if is_large && count > 0 { Self::TILES } else { 1 })
        };
        // Not every device has room for the sums of the largest.
        let is_direct = Self::stores_tiles(commands.device(), O::SCALAR, shape);
        let has_room = |[down, across]: &[u32; 2]| {
            let sums = (shape.rows * down) as u64 * (shape.columns * across) as u64;
            is_direct || sums * shape.accumulator.size() as u64 <= commands.device().info().max_shared_memory as u64
        };
        let Some(tiles) = [tiles, [1, tiles[1]], [tiles[0], 1], [1; 2]].into_iter().find(has_room) else {
            return self.cover(commands, smaller, part, a, b, c);
        };
        let (height, width) = (shape.rows * tiles[0], shape.columns * tiles[1]);
        let inside = Part { rows: part.rows / height * height, columns: part.columns / width * width, ..part };
        // A processor is not that much slower without tiles, and loses more time
        // where large edges are left.
        let work = |part: Part, inner: u32| part.rows as f64 * part.columns as f64 * inner as f64;
        let covered = work(inside, part.to / shape.inner * shape.inner) / work(part, part.to);
        let is_worth_it = commands.device().info().kind != DeviceKind::CPU || covered >= Self::COVERED;
        if inside.rows == 0 || inside.columns == 0 || !is_worth_it {
            return self.cover(commands, smaller, part, a, b, c);
        }
        // What is left of the inner dimension is added to `c`, if that holds the
        // sums as they are. Otherwise the tile kernel does it, element by
        // element.
        let end =
            if O::SCALAR.size() >= shape.accumulator.size() { part.to / shape.inner * shape.inner } else { part.to };
        let main = Part { to: end, ..inside };
        match shape.accumulator {
            Scalar::F16 => self.tiled::<T, O, half::f16>(commands, *shape, tiles, main, a, b, c)?,
            Scalar::F32 => self.tiled::<T, O, f32>(commands, *shape, tiles, main, a, b, c)?,
            other => return Err(Error::Invalid(format!("tiles with sums of {other:?}"))),
        }
        if end < part.to {
            self.accumulate().cover(commands, &[], Part { from: end, ..inside }, a, b, c)?;
        }
        // The edges: with smaller tiles, or with fewer of the only ones.
        let shapes = if smaller.is_empty() { shapes } else { smaller };
        if inside.columns < part.columns {
            let (column, columns) = (part.column + inside.columns, part.columns - inside.columns);
            self.cover(commands, shapes, Part { column, columns, ..part }, a, b, c)?;
        }
        if inside.rows < part.rows {
            let (row, rows) = (part.row + inside.rows, part.rows - inside.rows);
            self.cover(commands, shapes, Part { row, rows, columns: inside.columns, ..part }, a, b, c)?;
        }
        Ok(())
    }

    /// Whether tiles are stored to `c` themselves. Sums that it can hold as they
    /// are need no way through shared memory. The lanes of AMD's and NVIDIA's units
    /// hold columns, though: written from there, products took up to twice as long
    /// as with whole rows.
    fn stores_tiles(device: &Device, output: Scalar, shape: &TileShape) -> bool {
        output == shape.accumulator && matches!(device.info().backend, BackendKind::Metal | BackendKind::CPU)
    }

    fn arguments<T: Float, O: Float>(kernel: &mut Invocation, part: Part, a: &Buffer<T>, b: &Buffer<T>, c: &Buffer<O>) {
        kernel.data(&part);
        kernel.buffer(a, crate::ir::Access::Read);
        kernel.buffer(b, crate::ir::Access::Read);
        kernel.buffer(c, crate::ir::Access::ReadWrite);
    }
}
