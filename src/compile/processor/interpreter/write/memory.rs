//! Steps that reach memory, and the addresses they need.

use super::{FixedRow, Writer};
use crate::compile::processor::analysis::Shape;
use crate::compile::processor::interpreter::memory::{Memory, Pattern, RowAddress};
use crate::compile::processor::interpreter::operations::Operations;
use crate::compile::processor::interpreter::{Interpreter, Region, Slot, Step};
use crate::compile::processor::tiles::ProcessorTile;
use crate::ir::*;

impl Writer<'_> {
    /// The address of an argument.
    pub(super) fn argument(&mut self, offset: u32) -> RowAddress {
        let root = self.fixed(FixedRow::Address { region: Region::Arguments, offset: 0 });
        let index = self.number(4, 0);
        RowAddress { offset, ..RowAddress::of_elements(root, index, 0, Pattern::Same) }
    }

    /// The address of an element of a buffer.
    pub(super) fn buffer(&mut self, address: &Address, scalar: Scalar) -> RowAddress {
        let is_same = |value: Option<ValueID>| value.is_none_or(|v| self.divergence.is_uniform(v));
        let pointer = match address.root {
            Root::Pointer(pointer) => Some(pointer),
            Root::Parameter(_) => None,
        };
        let has_one_start = is_same(pointer) && is_same(address.base) && is_same(address.bound);
        let pattern = match self.divergence.shape(address.index) {
            Shape::Uniform if has_one_start => Pattern::Same,
            Shape::Linear(1) if has_one_start && address.stride == scalar.size() => Pattern::Consecutive,
            _ => Pattern::Scattered,
        };
        let root = match address.root {
            Root::Pointer(pointer) => self.value(pointer),
            Root::Parameter(index) => self.fixed(FixedRow::Buffer(index)),
        };
        RowAddress {
            base: address.base.map(|base| self.value(base)),
            bound: address.bound.map(|bound| self.value(bound)),
            offset: address.offset,
            is_aligned: pointer.is_none(),
            ..RowAddress::of_elements(root, self.value(address.index), address.stride, pattern)
        }
    }

    /// The address of an element of a shared array.
    pub(super) fn shared(&self, id: SharedID, index: ValueID, scalar: Scalar) -> RowAddress {
        let pattern = match self.divergence.shape(index) {
            Shape::Uniform => Pattern::Same,
            Shape::Linear(1) => Pattern::Consecutive,
            _ => Pattern::Scattered,
        };
        RowAddress::of_elements(self.shared[id.0 as usize], self.value(index), scalar.size(), pattern)
    }

    /// The address of an element of a private array, which has a row of them for each index.
    pub(super) fn private(&self, id: LocalID, index: ValueID) -> RowAddress {
        let size = Operations::held_size(self.kernel.locals[id.0 as usize].scalar);
        let pattern = if self.divergence.is_uniform(index) { Pattern::WholeRow } else { Pattern::Scattered };
        let stride = size * Interpreter::LANES as u32;
        let root = self.locals[id.0 as usize];
        RowAddress { apart: size, ..RowAddress::of_elements(root, self.value(index), stride, pattern) }
    }

    fn buffer_or_shared(&mut self, place: &MemoryPlace, scalar: Scalar) -> RowAddress {
        match place {
            MemoryPlace::Buffer(address) => self.buffer(address, scalar),
            MemoryPlace::Shared { id, index } => self.shared(*id, *index, scalar),
        }
    }

    /// `scalar` is what the elements are in memory.
    pub(super) fn load(&mut self, to: Slot, scalar: Scalar, address: RowAddress) {
        let run = Memory::load(scalar, address.is_aligned);
        self.steps.push(Step::Load { run, to, mask: self.active, address: Box::new(address) });
    }

    /// `scalar` is what the elements are in memory.
    pub(super) fn store(&mut self, value: ValueID, scalar: Scalar, address: RowAddress) {
        let run = Memory::store(scalar, address.is_aligned);
        self.steps.push(Step::Store { run, from: self.value(value), mask: self.active, address: Box::new(address) });
    }

    pub(super) fn atomic(
        &mut self,
        to: Slot,
        scalar: Scalar,
        op: AtomicOp,
        place: &MemoryPlace,
        value: ValueID,
    ) -> Result<(), String> {
        let address = self.atomic_address(place, scalar)?;
        let run = Memory::atomic(op, scalar).ok_or_else(|| format!("no atomic {op:?} of {scalar:?}"))?;
        let operands = [self.value(value); 2];
        self.steps.push(Step::Atomic { run, to, mask: self.active, address, operands });
        Ok(())
    }

    pub(super) fn compare_exchange(
        &mut self,
        to: Slot,
        scalar: Scalar,
        place: &MemoryPlace,
        [expected, value]: [ValueID; 2],
    ) -> Result<(), String> {
        let address = self.atomic_address(place, scalar)?;
        let run = Memory::compare_exchange(scalar).ok_or_else(|| format!("no exchange of {scalar:?}"))?;
        let operands = [value, expected].map(|operand| self.value(operand));
        self.steps.push(Step::Atomic { run, to, mask: self.active, address, operands });
        Ok(())
    }

    fn atomic_address(&mut self, place: &MemoryPlace, scalar: Scalar) -> Result<Box<RowAddress>, String> {
        let address = self.buffer_or_shared(place, scalar);
        // (Processors with 32 bits align some types to fewer bytes than they have.)
        if !(address.stride | address.offset).is_multiple_of(scalar.size()) {
            return Err(format!("an atomic {scalar:?} does not lie at a multiple of its size"));
        }
        Ok(Box::new(address))
    }

    pub(super) fn move_tile(
        &mut self,
        id: TileID,
        place: &MemoryPlace,
        stride: ValueID,
        is_transposed: bool,
        is_load: bool,
    ) {
        let kind = &self.kernel.tiles[id.0 as usize];
        let run = ProcessorTile::transfer(kind, is_load, is_transposed);
        let address = Box::new(self.buffer_or_shared(place, kind.scalar()));
        self.steps.push(Step::MoveTile { run, tile: self.tiles[id.0 as usize], address, stride: self.value(stride) });
    }
}
