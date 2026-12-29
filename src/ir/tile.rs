//! Matrix tiles: products of small matrices that a device has instructions for.

use super::*;

/// A matrix product `accumulator (rows x columns) += a (rows x inner) * b
/// (inner x columns)` a target computes with one instruction or a few.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileShape {
    /// Rows of `a` and of the accumulator.
    pub rows: u32,
    /// Columns of `a`, which are as many as the rows of `b`.
    pub inner: u32,
    /// Columns of `b` and of the accumulator.
    pub columns: u32,
    /// The type of the elements of `a`.
    pub a: Scalar,
    /// The type of the elements of `b`.
    pub b: Scalar,
    /// The type of the sums.
    pub accumulator: Scalar,
}

/// A variable that holds one matrix of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    /// The product it belongs to.
    pub shape: TileShape,
    pub role: TileUse,
}

impl Tile {
    pub const fn scalar(&self) -> Scalar {
        match self.role {
            TileUse::A => self.shape.a,
            TileUse::B => self.shape.b,
            TileUse::Accumulator => self.shape.accumulator,
        }
    }

    pub const fn rows(&self) -> u32 {
        match self.role {
            TileUse::A | TileUse::Accumulator => self.shape.rows,
            TileUse::B => self.shape.inner,
        }
    }

    pub const fn columns(&self) -> u32 {
        match self.role {
            TileUse::A => self.shape.inner,
            TileUse::B | TileUse::Accumulator => self.shape.columns,
        }
    }
}

/// What a tile is in a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileUse {
    A,
    B,
    Accumulator,
}
