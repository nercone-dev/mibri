//! The values that say where memory is reached.

use crate::ir::*;
use std::collections::HashSet;

/// Finds the values that say where memory is reached, and the variables and arrays that hold such.
/// What another thread may write must not change between a comparison and its use there, so these are
/// read once ([`Memory::fetch`](crate::compile::processor::precompiled::lanes::Memory::fetch)).
#[derive(Default)]
pub(super) struct Indices {
    values: HashSet<ValueID>,
    locals: HashSet<LocalID>,
    shared: HashSet<SharedID>,
}

impl Indices {
    pub fn of(kernel: &Kernel) -> HashSet<ValueID> {
        let mut indices = Self::default();
        loop {
            let known = indices.found();
            indices.block(&kernel.body);
            if known == indices.found() {
                return indices.values;
            }
        }
    }

    /// How much was found. It only ever becomes more.
    fn found(&self) -> [usize; 3] {
        [self.values.len(), self.locals.len(), self.shared.len()]
    }

    fn address(&mut self, address: &Address) {
        let mut address = *address;
        address.operands(&mut |value| {
            self.values.insert(*value);
        });
    }

    fn place(&mut self, place: &MemoryPlace) {
        match place {
            MemoryPlace::Buffer(address) => self.address(address),
            MemoryPlace::Shared { index, .. } => {
                self.values.insert(*index);
            }
        }
    }

    /// Goes from the last use to the first computation.
    fn block(&mut self, block: &Block) {
        for statement in block.iter().rev() {
            statement.blocks().into_iter().rev().flatten().for_each(|block| self.block(block));
            match statement {
                Statement::Let(id, op) => self.operation(*id, *op),
                Statement::Store { address, .. } => self.address(address),
                Statement::StoreLocal { id, index, value } => {
                    self.values.extend(index);
                    if self.locals.contains(id) {
                        self.values.insert(*value);
                    }
                }
                Statement::StoreShared { id, index, value } => {
                    self.values.insert(*index);
                    if self.shared.contains(id) {
                        self.values.insert(*value);
                    }
                }
                // (The index starts there.)
                Statement::For { index, start, end, .. } => {
                    if self.values.contains(index) {
                        self.values.extend([*start, *end]);
                    }
                }
                Statement::TileLoad { place, stride, .. } | Statement::TileStore { place, stride, .. } => {
                    self.place(place);
                    self.values.insert(*stride);
                }
                _ => {}
            }
        }
    }

    fn operation(&mut self, id: ValueID, mut op: Op) {
        match op {
            Op::Load(address) => return self.address(&address),
            Op::LoadLocal { id: local, index } => {
                self.values.extend(index);
                if self.values.contains(&id) {
                    self.locals.insert(local);
                }
                return;
            }
            Op::LoadShared { id: shared, index } => {
                self.values.insert(index);
                if self.values.contains(&id) {
                    self.shared.insert(shared);
                }
                return;
            }
            Op::Atomic { place, .. } | Op::CompareExchange { place, .. } => return self.place(&place),
            _ => {}
        }
        if self.values.contains(&id) {
            op.operands(&mut |value| {
                self.values.insert(*value);
            });
        }
    }
}
