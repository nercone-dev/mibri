//! Matrix units.

use super::grammar::{CooperativeMatrixLayout as Layout, Op as Code, StorageClass};
use super::types::TypeKey;
use super::{ID, SPIRVWriter, grammar};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    pub(super) fn tile_type(&mut self, tile: &Tile) -> ID {
        let role = match tile.role {
            TileUse::A => grammar::CooperativeMatrixUse::MatrixAKHR,
            TileUse::B => grammar::CooperativeMatrixUse::MatrixBKHR,
            TileUse::Accumulator => grammar::CooperativeMatrixUse::MatrixAccumulatorKHR,
        };
        self.type_id(TypeKey::Matrix(tile.scalar(), tile.rows(), tile.columns(), role as u32))
    }

    /// The type of a matrix's elements, whose sign is part of it.
    pub(super) fn component_type(&mut self, scalar: Scalar) -> ID {
        if scalar.is_integer() && scalar.is_signed() {
            self.type_id(TypeKey::Signed(scalar))
        } else {
            self.scalar_type(scalar)
        }
    }

    pub(super) fn clear_tile(&mut self, tile: TileID) {
        let id = self.tiles[tile.0 as usize];
        let tile = self.kernel.tiles[tile.0 as usize];
        let ty = self.tile_type(&tile);
        let zero = self.component_type(tile.scalar());
        let zero = self.null(zero);
        let zero = self.result(Code::CompositeConstruct, ty, &[zero]);
        self.act(Code::Store, &[id, zero]);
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
        let variable = self.tiles[id.0 as usize];
        let tile = self.kernel.tiles[id.0 as usize];
        let (pointer, access) = self.tile_element(place, &tile, transposed);
        let ty = self.tile_type(&tile);
        if is_load {
            let operands = [vec![pointer, self.layout(transposed), self.value(stride)], access].concat();
            let value = self.result(Code::CooperativeMatrixLoadKHR, ty, &operands);
            self.act(Code::Store, &[variable, value]);
        } else {
            let value = self.result(Code::Load, ty, &[variable]);
            let operands = [vec![pointer, value, self.layout(transposed), self.value(stride)], access].concat();
            self.act(Code::CooperativeMatrixStoreKHR, &operands);
        }
    }

    /// A pointer to the first element of a tile in memory, and how it is accessed.
    fn tile_element(&mut self, place: &MemoryPlace, tile: &Tile, transposed: bool) -> (ID, Vec<u32>) {
        let scalar = tile.scalar();
        match place {
            MemoryPlace::Buffer(address) => {
                // Matrices are loaded from arrays.
                let class = StorageClass::PhysicalStorageBuffer;
                let ty = self.scalar_type(scalar);
                let elements = self.type_id(TypeKey::Elements(ty, scalar.size()));
                let block = self.type_id(TypeKey::Struct(elements));
                let (block, element) = (self.pointer_type(class, block), self.pointer_type(class, ty));
                let place = self.buffer_element(address);
                self.storage_access(scalar);
                let block = self.result(Code::ConvertUToPtr, block, &[place]);
                let first = self.word(0);
                let pointer = self.result(Code::AccessChain, element, &[block, first, first]);
                // As much as Vulkan asks for: a row (or column), or 16 bytes.
                let line = if transposed { tile.rows() } else { tile.columns() };
                let alignment = (line * scalar.size()).min(Self::TILE_ALIGNMENT);
                (pointer, self.visible(Some(alignment)))
            }
            MemoryPlace::Shared { id, index } => {
                // (Which may hold bits in place of floats. A matrix is loaded from either.)
                let (held, array) = self.shared[id.0 as usize];
                (self.variable_element(StorageClass::Workgroup, array, Some(*index), held), self.visible(None))
            }
        }
    }

    fn layout(&mut self, transposed: bool) -> ID {
        self.word(if transposed { Layout::ColumnMajorKHR } else { Layout::RowMajorKHR } as u32)
    }

    pub(super) fn multiply_tiles(&mut self, accumulator: TileID, a: TileID, b: TileID) {
        let kinds = [a, b, accumulator, accumulator].map(|tile| self.kernel.tiles[tile.0 as usize].scalar());
        let [c, a, b] = [accumulator, a, b].map(|tile| {
            let ty = self.tile_type(&self.kernel.tiles[tile.0 as usize]);
            self.result(Code::Load, ty, &[self.tiles[tile.0 as usize]])
        });
        let ty = self.tile_type(&self.kernel.tiles[accumulator.0 as usize]);
        let mut operands = vec![a, b, c];
        // Which of the three and the result have a sign.
        let signs = (0..).zip(kinds).filter(|(_, kind)| kind.is_signed() && kind.is_integer());
        let signs = signs.fold(0u32, |signs, (bit, _)| signs | 1 << bit);
        if signs != 0 {
            operands.push(signs);
        }
        let sum = self.result(Code::CooperativeMatrixMulAddKHR, ty, &operands);
        self.act(Code::Store, &[self.tiles[accumulator.0 as usize], sum]);
    }
}
