//! Matrix tiles, which lie in the context.

use super::RustWriter;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    fn tile(&self, id: TileID) -> String {
        format!("context.add({})", self.tiles[id.0 as usize])
    }

    fn shape_text(shape: &TileShape) -> String {
        let TileShape { rows, inner, columns, a, b, accumulator } = shape;
        format!(
            "TileShape {{ rows: {rows}, inner: {inner}, columns: {columns}, a: Scalar::{a:?}, b: Scalar::{b:?}, \
             accumulator: Scalar::{accumulator:?} }}"
        )
    }

    fn tile_text(&self, id: TileID) -> String {
        let Tile { shape, role } = &self.kernel.tiles[id.0 as usize];
        format!("Tile {{ shape: {}, role: TileUse::{role:?} }}", Self::shape_text(shape))
    }

    pub(super) fn clear_tile(&mut self, id: TileID) {
        let (kind, tile) = (self.tile_text(id), self.tile(id));
        self.code.line(format!("Tiles::clear({kind}, {tile});"));
    }

    /// Loads or stores a tile, with what the first lane says: all have to say the
    /// same.
    pub(super) fn move_tile(
        &mut self,
        id: TileID,
        place: &MemoryPlace,
        stride: ValueID,
        transposed: bool,
        is_load: bool,
    ) {
        let memory = match place {
            MemoryPlace::Buffer(address) => {
                let root = match address.root {
                    Root::Pointer(pointer) => format!("Memory::start({})", self.first_lane(pointer)),
                    Root::Parameter(index) => format!("p{index}"),
                };
                let base = address.base.map(|base| self.first_lane(base));
                let start = Self::displaced(address, &root, base.as_deref());
                format!("Memory::place({start}, {}, {})", self.first_lane(address.index), address.stride)
            }
            MemoryPlace::Shared { id, index } => {
                let (scalar, start) = self.shared_array(*id);
                format!("Memory::place({start}, {}, {})", self.first_lane(*index), scalar.size())
            }
        };
        let (kind, tile, stride) = (self.tile_text(id), self.tile(id), self.first_lane(stride));
        self.code.line(format!("Tiles::transfer({kind}, {tile}, {memory}, {stride}, {transposed}, {is_load});"));
    }

    pub(super) fn multiply_tiles(&mut self, accumulator: TileID, a: TileID, b: TileID) {
        let [sum, a, b] = [accumulator, a, b].map(|tile| self.tile(tile));
        let shape = Self::shape_text(&self.kernel.tiles[accumulator.0 as usize].shape);
        self.code.line(format!("Tiles::multiply({shape}, {sum}, {a}, {b});"));
    }
}
