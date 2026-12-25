use super::{IntoIndex, IntoValue, Number, PlaceRoot, Variable, View};
use crate::ir::{Builder, SharedID, Statement, Tile as TileVariable, TileID, TilePlace, TileShape, TileUse};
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

impl<T> Clone for Tile<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Tile<T> {}

impl<T: Number> Tile<T> {
    fn new(shape: TileShape, role: TileUse, rows: u32, columns: u32) -> Self {
        Builder::with(|b| {
            if !b.target().tiles.contains(&shape) {
                b.error(format!("the device has no matrix unit for {shape:?}"));
            }
        });
        let id = Builder::with(|b| b.tile(TileVariable { scalar: T::SCALAR, rows, columns, role }));
        Self { id, of: PhantomData }
    }

    /// The left factor of products of this shape.
    pub fn a(shape: TileShape) -> Self {
        Self::expect(shape.a);
        Self::new(shape, TileUse::A, shape.rows, shape.inner)
    }

    /// The right factor of products of this shape.
    pub fn b(shape: TileShape) -> Self {
        Self::expect(shape.b);
        Self::new(shape, TileUse::B, shape.inner, shape.columns)
    }

    /// The sum of products of this shape, zero at first.
    pub fn accumulator(shape: TileShape) -> Self {
        Self::expect(shape.accumulator);
        let tile = Self::new(shape, TileUse::Accumulator, shape.rows, shape.columns);
        tile.clear();
        tile
    }

    fn expect(scalar: crate::ir::Scalar) {
        if scalar != T::SCALAR {
            Builder::with(|b| b.error(format!("the tile has elements of {scalar:?}, not {:?}", T::SCALAR)));
        }
    }

    pub fn clear(self) {
        Builder::with(|b| b.push(Statement::TileZero(self.id)));
    }

    fn place(memory: View<T>, start: impl IntoIndex) -> TilePlace {
        let base = memory.at(start).base();
        match base.root {
            PlaceRoot::Buffer(address) => TilePlace::Buffer(crate::ir::Address { bound: None, ..address }),
            PlaceRoot::Shared { first, index } => TilePlace::Shared { id: SharedID(first.0 + base.leaf), index },
            PlaceRoot::Local { .. } => Builder::with(|b| {
                b.error("a tile is loaded from a buffer or a shared array");
                TilePlace::Shared { id: SharedID(0), index: b.u32(0) }
            }),
        }
    }

    /// Reads the tile, whose rows are `stride` elements apart, the first one
    /// at `start`.
    ///
    /// # Safety
    ///
    /// The whole tile must lie in the memory: it is not checked. In a buffer
    /// its address and the bytes from row to row must be multiples of
    /// [`Target::tile_alignment`](crate::ir::Target::tile_alignment), in a
    /// shared array the bytes before it and from row to row as well.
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

    /// `self += a * b`
    ///
    /// Sums of integers wrap around.
    pub fn add_product<A: Number, B: Number>(self, a: Tile<A>, b: Tile<B>) {
        Builder::with(|builder| {
            let tile = |id: TileID| builder.kernel().tiles[id.0 as usize];
            let (sum, left, right) = (tile(self.id), tile(a.id), tile(b.id));
            let exists = builder.target().tiles.iter().any(|shape| {
                (shape.a, shape.b, shape.accumulator) == (left.scalar, right.scalar, sum.scalar)
                    && [shape.rows, shape.inner] == [left.rows, left.columns]
                    && [shape.inner, shape.columns] == [right.rows, right.columns]
            });
            if !exists {
                builder.error("the device has no matrix unit for a product of these tiles");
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
}
