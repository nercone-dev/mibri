//! Which kernels compute which part of a product.

use super::{MatMul, Matrices, Part};
use crate::commands::Commands;
use crate::device::{BackendKind, Device, DeviceKind};
use crate::error::{Error, Result};
use crate::ir::{Scalar, TileShape};
use crate::kernel::Float;

impl MatMul {
    /// Fewer subgroups with matrix units than this leave a part of a GPU idle.
    const BUSY_TILES: u32 = 256;
    /// Tiles a subgroup computes, along both axes of `c`.
    const TILES: u32 = 2;
    /// The same for a thread of a processor, at most.
    const CACHED_TILES: u32 = 4;
    /// The part of a product that whole tiles have to cover on a processor.
    const COVERED: f64 = 0.75;
    /// Workgroups that the threads of a processor can share evenly.
    const SHARED: u32 = 64;

    /// Divides the product among the kernels.
    pub(super) fn divide<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        matrices: Matrices<'_, T, O>,
    ) -> Result<()> {
        let [a_stride, b_stride, c_stride] = self.strides;
        let (rows, columns) = (self.rows, self.columns);
        let whole = Part { a_stride, b_stride, c_stride, row: 0, column: 0, rows, columns, from: 0, to: self.inner };
        let shapes = self.shapes(commands.device(), &matrices);
        self.cover(commands, &shapes, whole, matrices)
    }

    /// The tiles that the device has for these matrices, best first.
    fn shapes<T: Float, O: Float>(&self, device: &Device, matrices: &Matrices<'_, T, O>) -> Vec<TileShape> {
        let target = device.backend().target();
        let alignment = target.tile_alignment as u64;
        let is_aligned = |shape: &TileShape| {
            // From one tile to the next, along both axes and in both factors.
            let steps = [shape.rows, shape.inner, shape.columns, self.strides[0], self.strides[1]];
            let starts = [matrices.a.pointer().address(), matrices.b.pointer().address()];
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
        if device.info().kind == DeviceKind::CPU && self.rows <= 16 {
            shapes.sort_by_key(|shape| self.rows % shape.rows);
        }
        shapes
    }

    /// Computes a part of the output: as much as possible with whole tiles of
    /// the first shape, and what is left at the edges with the shapes after it,
    /// or without any.
    fn cover<T: Float, O: Float>(
        &self,
        commands: &mut Commands,
        shapes: &[TileShape],
        part: Part,
        matrices: Matrices<'_, T, O>,
    ) -> Result<()> {
        let Some((shape, smaller)) = shapes.split_first() else {
            return match T::SCALAR {
                Scalar::F64 => self.general::<T, O, f64>(commands, part, matrices),
                _ => self.general::<T, O, f32>(commands, part, matrices),
            };
        };
        let Some(tiles) = Self::tiles_at_once(commands.device(), shape, part, O::SCALAR) else {
            return self.cover(commands, smaller, part, matrices);
        };
        let (height, width) = (shape.rows * tiles[0], shape.columns * tiles[1]);
        let inside = Part { rows: part.rows / height * height, columns: part.columns / width * width, ..part };
        // A processor is not that much slower without tiles, and loses more time
        // where large edges are left.
        let work = |part: Part, inner: u32| part.rows as f64 * part.columns as f64 * inner as f64;
        let covered = work(inside, part.to / shape.inner * shape.inner) / work(part, part.to);
        let is_worth_it = commands.device().info().kind != DeviceKind::CPU || covered >= Self::COVERED;
        if inside.rows == 0 || inside.columns == 0 || !is_worth_it {
            return self.cover(commands, smaller, part, matrices);
        }
        // What is left of the inner dimension is added to `c`, if that holds the
        // sums as they are. Otherwise the tile kernel does it, element by
        // element.
        let end =
            if O::SCALAR.size() >= shape.accumulator.size() { part.to / shape.inner * shape.inner } else { part.to };
        let main = Part { to: end, ..inside };
        match shape.accumulator {
            Scalar::F16 => self.tiled::<T, O, half::f16>(commands, *shape, tiles, main, matrices)?,
            Scalar::F32 => self.tiled::<T, O, f32>(commands, *shape, tiles, main, matrices)?,
            other => return Err(Error::Invalid(format!("tiles with sums of {other:?}"))),
        }
        if end < part.to {
            self.accumulate().cover(commands, &[], Part { from: end, ..inside }, matrices)?;
        }
        // The edges: with smaller tiles, or with fewer of the only ones.
        let shapes = if smaller.is_empty() { shapes } else { smaller };
        if inside.columns < part.columns {
            let (column, columns) = (part.column + inside.columns, part.columns - inside.columns);
            self.cover(commands, shapes, Part { column, columns, ..part }, matrices)?;
        }
        if inside.rows < part.rows {
            let (row, rows) = (part.row + inside.rows, part.rows - inside.rows);
            self.cover(commands, shapes, Part { row, rows, columns: inside.columns, ..part }, matrices)?;
        }
        Ok(())
    }

    /// How many tiles a subgroup computes along both axes of `c`: several share what is loaded for
    /// them, if that leaves enough subgroups to do. `None` if there is no room for the sums of one.
    fn tiles_at_once(device: &Device, shape: &TileShape, part: Part, output: Scalar) -> Option<[u32; 2]> {
        let lengths = [(part.rows, shape.rows), (part.columns, shape.columns)];
        let tiles = if device.info().kind == DeviceKind::CPU {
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
            let is_large = down.saturating_mul(across) >= Self::BUSY_TILES;
            [down, across].map(|count| if is_large && count > 0 { Self::TILES } else { 1 })
        };
        let is_direct = Self::stores_tiles(device, output, shape);
        let has_room = |[down, across]: &[u32; 2]| {
            let sums = (shape.rows * down) as u64 * (shape.columns * across) as u64;
            is_direct || sums * shape.accumulator.size() as u64 <= device.info().max_shared_memory as u64
        };
        [tiles, [1, tiles[1]], [tiles[0], 1], [1; 2]].into_iter().find(has_room)
    }

    /// Whether tiles are stored to `c` themselves. Sums that it can hold as they
    /// are need no way through shared memory. The lanes of AMD's and NVIDIA's units
    /// hold columns, though: written from there, products took up to twice as long
    /// as with whole rows.
    pub(super) fn stores_tiles(device: &Device, output: Scalar, shape: &TileShape) -> bool {
        output == shape.accumulator && matches!(device.info().backend, BackendKind::Metal | BackendKind::CPU)
    }
}
