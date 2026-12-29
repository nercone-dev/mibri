//! Numbers of values and variables without gaps.

use crate::ir::*;

/// The new numbers of some things, in the order in which the old ones are first seen.
struct Numbers<T> {
    new: Vec<Option<u32>>,
    /// What had the old numbers, and what has the new ones.
    all: Vec<T>,
    left: Vec<T>,
}

impl<T: Copy> Numbers<T> {
    fn new(all: Vec<T>) -> Self {
        Self { new: vec![None; all.len()], all, left: Vec::new() }
    }

    fn change(&mut self, number: &mut u32) {
        let old = *number as usize;
        *number = *self.new[old].get_or_insert_with(|| {
            self.left.push(self.all[old]);
            self.left.len() as u32 - 1
        });
    }
}

impl Optimizer {
    /// Gives the values and variables that are left the lowest numbers: tables of what comes
    /// after have a place for each, and devices are asked for the types of all of them.
    pub(super) fn close_gaps(kernel: &mut Kernel) {
        let mut values = Numbers::new(std::mem::take(&mut kernel.values));
        let mut locals = Numbers::new(std::mem::take(&mut kernel.locals));
        kernel.interface.locals().for_each(|id| locals.change(&mut id.0));
        Self::renumber(&mut kernel.body, &mut values, &mut locals);
        (kernel.values, kernel.locals) = (values.left, locals.left);
    }

    fn renumber(block: &mut Block, values: &mut Numbers<Scalar>, locals: &mut Numbers<Local>) {
        for statement in block {
            statement.operands(&mut |id| values.change(&mut id.0));
            match statement {
                Statement::Let(id, op) => {
                    if let Op::LoadLocal { id, .. } = op {
                        locals.change(&mut id.0);
                    }
                    values.change(&mut id.0);
                }
                Statement::Texture(ids, _) => ids.iter_mut().for_each(|id| values.change(&mut id.0)),
                Statement::StoreLocal { id, .. } => locals.change(&mut id.0),
                Statement::For { index, .. } => values.change(&mut index.0),
                _ => {}
            }
            statement.blocks_mut().into_iter().flatten().for_each(|block| Self::renumber(block, values, locals));
            if let Statement::While { condition, .. } = statement {
                values.change(&mut condition.0);
            }
        }
    }
}
