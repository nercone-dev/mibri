//! How long a value is needed.

use crate::ir::*;

/// How long values are used. Statements are counted in the order they are
/// written in.
pub(super) struct Lifetimes {
    /// The end of the last statement that uses the value, among those of the
    /// block it was computed in: what is in a loop runs again.
    pub(super) last: Vec<u32>,
    /// Blocks around the statement that computes the value.
    depth: Vec<usize>,
    /// Where each variable is written.
    stores: Vec<Vec<u32>>,
    /// Uses inside of the statements around the current one, whose end is not
    /// known yet, by the depth of that statement.
    inside: Vec<Vec<ValueID>>,
    pub(super) position: u32,
}

impl Lifetimes {
    pub(super) fn of(kernel: &Kernel) -> Self {
        let mut lifetimes = Self {
            last: vec![0; kernel.values.len()],
            depth: vec![0; kernel.values.len()],
            stores: vec![Vec::new(); kernel.locals.len()],
            inside: Vec::new(),
            position: 0,
        };
        lifetimes.block(&kernel.body);
        lifetimes
    }

    fn used(&mut self, value: ValueID) {
        self.last[value.0 as usize] = self.position;
        let depth = self.depth[value.0 as usize];
        if depth + 1 < self.inside.len() {
            self.inside[depth].push(value);
        }
    }

    fn defined(&mut self, value: ValueID) {
        self.depth[value.0 as usize] = self.inside.len() - 1;
    }

    pub(super) fn block(&mut self, block: &Block) {
        self.inside.push(Vec::new());
        self.statements(block);
        self.inside.pop();
    }

    pub(super) fn statements(&mut self, block: &Block) {
        let mut operands = Vec::new();
        for statement in block {
            self.position += 1;
            operands.clear();
            statement.collect_operands(&mut operands);
            operands.iter().for_each(|value| self.used(*value));
            match statement {
                Statement::Let(id, _) => self.defined(*id),
                Statement::StoreLocal { id, .. } => self.stores[id.0 as usize].push(self.position),
                Statement::If { then, otherwise, .. } => {
                    self.block(then);
                    self.block(otherwise);
                }
                // The end is compared in every round.
                Statement::For { index, end, body, .. } => {
                    self.defined(*index);
                    self.block(body);
                    self.used(*end);
                }
                // The body sees the values of the head, so both are one block.
                Statement::While { head, condition, body } => {
                    self.inside.push(Vec::new());
                    self.statements(head);
                    self.position += 1;
                    self.used(*condition);
                    self.statements(body);
                    self.inside.pop();
                }
                _ => {}
            }
            let depth = self.inside.len() - 1;
            for value in std::mem::take(&mut self.inside[depth]) {
                self.last[value.0 as usize] = self.position;
            }
        }
    }

    /// Whether a variable keeps what it holds now, at `position`, as long as
    /// the value is used that was read from it.
    pub(super) fn keeps(&self, variable: LocalID, value: ValueID, position: u32) -> bool {
        let stores = &self.stores[variable.0 as usize];
        let next = stores.partition_point(|store| *store <= position);
        stores.get(next).is_none_or(|store| *store > self.last[value.0 as usize])
    }
}
