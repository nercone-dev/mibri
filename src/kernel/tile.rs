//! Matrix units.

use super::implement::copy_and_debug;
use super::{IntoIndex, IntoValue, Number, Scalar, TileShape, Variable, View};
use crate::ir::{self, Address, Builder, MemoryPlace, Statement, TileID, TileUse};
use std::marker::PhantomData;

/// A small matrix spread over the lanes of a subgroup, for the matrix units of
/// GPUs.
///
/// Which shapes exist depends on the target ([`Tile::shapes`]); a kernel
/// that uses tiles needs another way for targets without any. Every lane of
/// the subgroup must take part in each operation, with equal arguments.
/// [`crate::algorithm::MatMul`] multiplies matrices on every target.
pub struct Tile<T> {
    id: TileID,
    of: PhantomData<fn() -> T>,
}

copy_and_debug!(Tile.id);

impl<T: Number> Tile<T> {
    fn new(shape: TileShape, role: TileUse) -> Self {
        Builder::with(|b| {
            if !b.target().tiles.contains(&shape) {
                b.error(format!("the device has no matrix unit for {shape:?}"));
            }
        });
        let id = Builder::with(|b| b.tile(ir::Tile { shape, role }));
        Self { id, of: PhantomData }
    }

    /// The left factor of products of this shape.
    pub fn a(shape: TileShape) -> Self {
        Self::expect(shape.a);
        Self::new(shape, TileUse::A)
    }

    /// The right factor of products of this shape.
    pub fn b(shape: TileShape) -> Self {
        Self::expect(shape.b);
        Self::new(shape, TileUse::B)
    }

    /// The sum of products of this shape, zero at first.
    pub fn accumulator(shape: TileShape) -> Self {
        Self::expect(shape.accumulator);
        let tile = Self::new(shape, TileUse::Accumulator);
        tile.clear();
        tile
    }

    fn expect(scalar: Scalar) {
        if scalar != T::SCALAR {
            Builder::with(|b| b.error(format!("the tile has elements of {scalar:?}, not {:?}", T::SCALAR)));
        }
    }

    /// Sets all elements to zero.
    pub fn clear(self) {
        Builder::with(|b| b.push(Statement::TileZero(self.id)));
    }

    fn place(memory: View<T>, start: impl IntoIndex) -> MemoryPlace {
        match memory.at(start).base().memory("a tile is loaded from a buffer or a shared array") {
            // One element inside says nothing about the others: the caller vouches for all.
            MemoryPlace::Buffer(address) => MemoryPlace::Buffer(Address { bound: None, ..address }),
            shared => shared,
        }
    }

    /// Reads the tile, whose rows are `stride` elements apart, the first one
    /// at `start`.
    ///
    /// # Safety
    ///
    /// The whole tile must lie in the memory: it is not checked. In a buffer
    /// its address and the bytes from row to row must be multiples of
    /// [`Tile::alignment`], in a shared array the bytes before it and from row
    /// to row as well.
    pub unsafe fn load(self, memory: View<T>, start: impl IntoIndex, stride: impl IntoValue<u32>) {
        self.read(memory, start, stride, false);
    }

    /// Reads the tile, whose columns are `stride` elements apart, the first
    /// one at `start`. The elements of a column are neighbours.
    ///
    /// Factors are read fastest if what is multiplied with each other are
    /// neighbours: the rows of `a` ([`load`](Self::load)) and the columns of
    /// `b` (this).
    ///
    /// # Safety
    ///
    /// As for [`load`](Self::load), with columns for rows.
    pub unsafe fn load_transposed(self, memory: View<T>, start: impl IntoIndex, stride: impl IntoValue<u32>) {
        self.read(memory, start, stride, true);
    }

    fn read(self, memory: View<T>, start: impl IntoIndex, stride: impl IntoValue<u32>, transposed: bool) {
        let (place, stride) = (Self::place(memory, start), stride.into_value().id());
        Builder::with(|b| b.push(Statement::TileLoad { tile: self.id, place, stride, transposed }));
    }

    /// Writes the tile.
    ///
    /// # Safety
    ///
    /// As for [`load`](Self::load).
    pub unsafe fn store(self, memory: View<T>, start: impl IntoIndex, stride: impl IntoValue<u32>) {
        self.write(memory, start, stride, false);
    }

    /// Writes the tile column after column.
    ///
    /// # Safety
    ///
    /// As for [`load_transposed`](Self::load_transposed).
    pub unsafe fn store_transposed(self, memory: View<T>, start: impl IntoIndex, stride: impl IntoValue<u32>) {
        self.write(memory, start, stride, true);
    }

    fn write(self, memory: View<T>, start: impl IntoIndex, stride: impl IntoValue<u32>, transposed: bool) {
        let (place, stride) = (Self::place(memory, start), stride.into_value().id());
        Builder::with(|b| b.push(Statement::TileStore { tile: self.id, place, stride, transposed }));
    }

    /// `self += a * b`, for tiles that were made for the same shape.
    ///
    /// Sums of integers wrap around.
    pub fn add_product<A: Number, B: Number>(self, a: Tile<A>, b: Tile<B>) {
        Builder::with(|builder| {
            // (Those of another kernel may not exist here.)
            let shape = |id: TileID| builder.kernel().tiles.get(id.0 as usize).map(|tile| tile.shape);
            let own = shape(self.id);
            if own.is_none() || shape(a.id) != own || shape(b.id) != own {
                builder.error("the tiles belong to products of different shapes");
            }
            builder.push(Statement::TileMultiply { accumulator: self.id, a: a.id, b: b.id });
        });
    }
}

impl Tile<f32> {
    /// The products the target has instructions for.
    pub fn shapes() -> Vec<TileShape> {
        Builder::with(|b| b.target().tiles.clone())
    }

    /// Bytes that the address of a tile in a buffer, and those from row to row (or
    /// column to column), must be multiples of.
    pub fn alignment() -> u32 {
        Builder::with(|b| b.target().tile_alignment)
    }
}
