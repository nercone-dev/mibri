//! Matrix tiles.

use super::{Tile, TileShape};
use crate::compile::processor::tiles::ProcessorTile;

/// Matrix tiles, which lie in the context of a subgroup.
pub struct Tiles;

impl Tiles {
    /// # Safety
    ///
    /// Such a tile lies there.
    #[inline(always)]
    pub unsafe fn clear(tile: Tile, place: *mut u8) {
        // SAFETY: the caller vouches for the tile.
        unsafe { ProcessorTile::clear(place.cast(), (tile.rows() * tile.columns()) as u64) };
    }

    /// Reads a tile from memory, or writes it there. The stride is in elements.
    ///
    /// # Safety
    ///
    /// Such a tile lies there, and all of its rows, or columns if it is
    /// transposed, are in memory that the kernel can reach.
    #[inline(always)]
    pub unsafe fn transfer(tile: Tile, place: *mut u8, memory: *mut u8, stride: u32, transposed: bool, is_load: bool) {
        let transfer = ProcessorTile::transfer(&tile, is_load, transposed);
        // SAFETY: the caller vouches for the tile and the memory.
        unsafe { transfer(place.cast(), memory.cast(), stride as u64) };
    }

    /// `sum += a * b`
    ///
    /// # Safety
    ///
    /// The tiles of the product lie there.
    #[inline(always)]
    pub unsafe fn multiply(shape: TileShape, sum: *mut u8, a: *mut u8, b: *mut u8) {
        let multiply = ProcessorTile::multiply(&shape);
        // SAFETY: the caller vouches for the tiles.
        unsafe { multiply(sum.cast(), a.cast(), b.cast()) };
    }
}
