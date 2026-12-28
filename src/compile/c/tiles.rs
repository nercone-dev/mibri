//! Matrix units.

use super::CWriter;
use crate::ir::*;

impl<'a> CWriter<'a> {
    /// Whether the tile has another shape than SIMD-group matrices.
    pub(super) fn has_other_shape(tile: &Tile) -> bool {
        [tile.shape.rows, tile.shape.inner, tile.shape.columns] != [8; 3]
    }

    /// Whether the tile is one of Metal's tensors.
    pub(super) fn is_tensor(&self, tile: &Tile) -> bool {
        self.metal() && Self::has_other_shape(tile)
    }

    pub(super) fn tile_type(&self, tile: &Tile) -> String {
        if self.is_tensor(tile) {
            let TileShape { rows, inner, columns, a, b, accumulator } = tile.shape;
            // `char` is a type of its own beside the signed one.
            let name = |scalar| if scalar == Scalar::I8 { "int8_t" } else { self.type_name(scalar) };
            let [a, b] = [a, b].map(name);
            // Sums of integers wrap around, so their sign is of no matter.
            let sum = if accumulator == Scalar::U32 { "int" } else { self.type_name(accumulator) };
            format!("mibri_product<{a}, {b}, {sum}, {rows}, {inner}, {columns}>")
        } else if self.metal() {
            format!("simdgroup_{}{}x{}", self.type_name(tile.scalar()), tile.columns(), tile.rows())
        } else {
            let name = if tile.role == TileUse::Accumulator { "mibri_accumulator" } else { "mibri_tile" };
            format!("{name}<{}>", self.type_name(tile.scalar()))
        }
    }

    pub(super) fn clear_tile(&mut self, id: TileID) {
        let tile = self.kernel.tiles[id.0 as usize];
        let id = id.0;
        if self.is_tensor(&tile) {
            self.line(format!("mibri_clear(t{id});"));
        } else if self.metal() {
            let (name, columns, rows) = (self.type_name(tile.scalar()), tile.columns(), tile.rows());
            self.line(format!("t{id} = make_filled_simdgroup_matrix<{name}, {columns}, {rows}>(0);"));
        } else {
            self.line(format!("t{id}.clear();"));
        }
    }

    pub(super) fn multiply_tiles(&mut self, accumulator: TileID, a: TileID, b: TileID) {
        let tile = self.kernel.tiles[accumulator.0 as usize];
        let (c, a, b) = (accumulator.0, a.0, b.0);
        if self.is_tensor(&tile) {
            self.line(format!("{}::add(t{a}, t{b}, t{c});", self.tile_type(&tile)));
        } else if self.metal() {
            self.line(format!("simdgroup_multiply_accumulate(t{c}, t{a}, t{b}, t{c});"));
        } else {
            self.line(format!("t{c}.add_product(t{a}, t{b});"));
        }
    }

    /// Loads or stores a tile, as `name` says: `load` or `store`.
    pub(super) fn move_tile(&mut self, name: &str, id: TileID, place: &MemoryPlace, stride: ValueID, transposed: bool) {
        let tile = self.kernel.tiles[id.0 as usize];
        let pointer = match place {
            MemoryPlace::Buffer(address) => self.pointer(address, tile.scalar()),
            MemoryPlace::Shared { id, index } => format!("(s{} + {})", id.0, self.value(*index)),
        };
        let (id, stride) = (id.0, self.value(stride));
        if self.is_tensor(&tile) {
            self.line(format!("mibri_{name}<{transposed}>(t{id}, {pointer}, {stride});"));
        } else if self.metal() {
            self.line(format!("simdgroup_{name}(t{id}, {pointer}, {stride}, ulong2(0), {transposed});"));
        } else {
            // The matrix unit holds rows of `a`, but columns of the others.
            let along = (tile.role == TileUse::A) != transposed;
            self.line(format!("t{id}.{name}<{along}>({pointer}, {stride});"));
        }
    }
}
