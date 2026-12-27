//! The loads that say where memory is reached.

use crate::ir::*;
use std::collections::HashSet;

/// Finds the values that say where memory is reached. What another thread
/// may write must not change between a comparison and its use there.
pub(super) struct Indices {
    pub(super) values: HashSet<ValueID>,
    pub(super) locals: HashSet<LocalID>,
    pub(super) shared: HashSet<SharedID>,
}

impl Indices {
    pub(super) fn of(kernel: &Kernel) -> HashSet<ValueID> {
        let mut indices = Self { values: HashSet::new(), locals: HashSet::new(), shared: HashSet::new() };
        loop {
            let known = (indices.values.len(), indices.locals.len(), indices.shared.len());
            indices.block(&kernel.body);
            if known == (indices.values.len(), indices.locals.len(), indices.shared.len()) {
                return indices.values;
            }
        }
    }

    fn address(&mut self, address: &Address) {
        let mut address = *address;
        address.operands(&mut |value| {
            self.values.insert(*value);
        });
    }

    pub(super) fn place(&mut self, place: &MemoryPlace) {
        match place {
            MemoryPlace::Buffer(address) => self.address(address),
            MemoryPlace::Shared { index, .. } => {
                self.values.insert(*index);
            }
        }
    }

    /// Goes from the last use to the first computation.
    pub(super) fn block(&mut self, block: &Block) {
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

    pub(super) fn operation(&mut self, id: ValueID, mut op: Op) {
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
