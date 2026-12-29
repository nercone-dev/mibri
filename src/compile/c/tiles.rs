//! Matrix units.

use super::{CWriter, Dialect};
use crate::ir::*;

/// What a tile is in the written code.
enum TileForm {
    /// One of Metal's SIMD-group matrices, which have 8 x 8 elements.
    Matrix,
    /// One of Metal's tensors, for all other shapes.
    Tensor,
    /// An object of HIP's prelude.
    Object,
}

impl<'a> CWriter<'a> {
    /// Whether the kernel uses matrix units that Metal calls tensor operations.
    pub fn has_tensors(kernel: &Kernel) -> bool {
        kernel.tiles.iter().any(|tile| matches!(Self::tile_form(Dialect::Metal, tile), TileForm::Tensor))
    }

    fn tile_form(dialect: Dialect, tile: &Tile) -> TileForm {
        match dialect {
            Dialect::Metal if [tile.shape.rows, tile.shape.inner, tile.shape.columns] == [8; 3] => TileForm::Matrix,
            Dialect::Metal => TileForm::Tensor,
            Dialect::HIP => TileForm::Object,
        }
    }

    pub(super) fn tile_type(&self, tile: &Tile) -> String {
        let name = self.type_name(tile.scalar());
        match (Self::tile_form(self.dialect, tile), tile.role) {
            (TileForm::Matrix, _) => format!("simdgroup_{name}{}x{}", tile.columns(), tile.rows()),
            (TileForm::Tensor, TileUse::A) => self.product_type(tile.shape) + "::Left",
            (TileForm::Tensor, TileUse::B) => self.product_type(tile.shape) + "::Right",
            (TileForm::Tensor, TileUse::Accumulator) => self.product_type(tile.shape) + "::Sum",
            (TileForm::Object, TileUse::Accumulator) => format!("mibri_accumulator<{name}>"),
            (TileForm::Object, _) => format!("mibri_tile<{name}>"),
        }
    }

    /// The type that knows the three tensors of a product.
    fn product_type(&self, shape: TileShape) -> String {
        let TileShape { rows, inner, columns, a, b, accumulator } = shape;
        // `char` is a type of its own beside the signed one.
        let name = |scalar| if scalar == Scalar::I8 { "int8_t" } else { self.type_name(scalar) };
        let [a, b] = [a, b].map(name);
        // Sums of integers wrap around, so their sign is of no matter.
        let sum = if accumulator == Scalar::U32 { "int" } else { self.type_name(accumulator) };
        format!("mibri_product<{a}, {b}, {sum}, {rows}, {inner}, {columns}>")
    }

    pub(super) fn clear_tile(&mut self, id: TileID) {
        let tile = self.kernel.tiles[id.0 as usize];
        let id = id.0;
        self.line(match Self::tile_form(self.dialect, &tile) {
            TileForm::Matrix => {
                let (name, columns, rows) = (self.type_name(tile.scalar()), tile.columns(), tile.rows());
                format!("t{id} = make_filled_simdgroup_matrix<{name}, {columns}, {rows}>(0);")
            }
            TileForm::Tensor => format!("mibri_clear(t{id});"),
            TileForm::Object => format!("t{id}.clear();"),
        });
    }

    /// Loads or stores a tile.
    pub(super) fn move_tile(
        &mut self,
        id: TileID,
        place: &MemoryPlace,
        stride: ValueID,
        transposed: bool,
        is_load: bool,
    ) {
        let tile = self.kernel.tiles[id.0 as usize];
        let (id, name) = (id.0, if is_load { "load" } else { "store" });
        let (pointer, stride) = (self.element(place, tile.scalar()), self.value(stride));
        self.line(match Self::tile_form(self.dialect, &tile) {
            TileForm::Matrix => format!("simdgroup_{name}(t{id}, {pointer}, {stride}, ulong2(0), {transposed});"),
            TileForm::Tensor => format!("mibri_{name}<{transposed}>(t{id}, {pointer}, {stride});"),
            TileForm::Object => {
                // The matrix unit holds rows of `a`, but columns of the others.
                let along = (tile.role == TileUse::A) != transposed;
                format!("t{id}.{name}<{along}>({pointer}, {stride});")
            }
        });
    }

    pub(super) fn multiply_tiles(&mut self, accumulator: TileID, a: TileID, b: TileID) {
        let tile = self.kernel.tiles[accumulator.0 as usize];
        let (c, a, b) = (accumulator.0, a.0, b.0);
        self.line(match Self::tile_form(self.dialect, &tile) {
            TileForm::Matrix => format!("simdgroup_multiply_accumulate(t{c}, t{a}, t{b}, t{c});"),
            TileForm::Tensor => format!("{}::add(t{a}, t{b}, t{c});", self.product_type(tile.shape)),
            TileForm::Object => format!("t{c}.add_product(t{a}, t{b});"),
        });
    }
}
