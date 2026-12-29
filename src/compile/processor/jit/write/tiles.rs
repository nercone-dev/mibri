//! Matrix tiles, which lie in the context.

use super::CraneliftWriter;
use crate::compile::processor::tiles::ProcessorTile;
use crate::ir::*;
use cranelift_codegen::ir::{InstBuilder, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    fn tile(&mut self, id: TileID) -> Value {
        self.b.ins().iadd_imm_s(self.frame.context, self.tiles[id.0 as usize] as i64)
    }

    pub(super) fn clear_tile(&mut self, id: TileID) {
        let kind = &self.kernel.tiles[id.0 as usize];
        let elements = self.b.ins().iconst(types::I64, (kind.rows() * kind.columns()) as i64);
        let tile = self.tile(id);
        self.call(ProcessorTile::clear as *const (), &[tile, elements], types::I64);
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
                    Root::Pointer(pointer) => self.first_lane(pointer),
                    Root::Parameter(index) => self.buffer(index),
                };
                let base = address.base.map(|base| self.first_lane(base));
                let index = self.first_lane(address.index);
                self.element(address, root, base, index)
            }
            MemoryPlace::Shared { id, index } => {
                let (scalar, start) = self.shared_array(*id);
                let index = self.first_lane(*index);
                self.place(start, index, scalar.size())
            }
        };
        let stride = self.first_lane(stride);
        let stride = self.b.ins().uextend(types::I64, stride);
        let tile = self.tile(id);
        let transfer = ProcessorTile::transfer(&self.kernel.tiles[id.0 as usize], is_load, transposed);
        self.call(transfer as *const (), &[tile, memory, stride], types::I64);
    }

    pub(super) fn multiply_tiles(&mut self, accumulator: TileID, a: TileID, b: TileID) {
        let tiles = [accumulator, a, b].map(|tile| self.tile(tile));
        let multiply = ProcessorTile::multiply(&self.kernel.tiles[accumulator.0 as usize].shape);
        self.call(multiply as *const (), &tiles, types::I64);
    }
}
