//! Takes out what nobody reads.

use crate::ir::*;
use std::collections::HashMap;

/// Removes writes that are overwritten, and what no result depends on.
pub(super) struct Unused<'a> {
    /// The variables that a result depends on.
    read: &'a [bool],
    /// The values that are used by what comes after.
    used: Vec<bool>,
}

impl Unused<'_> {
    pub(super) fn remove(kernel: &mut Kernel) {
        Self::remove_overwritten(&mut kernel.body);
        let read = Uses::find(kernel);
        Unused { read: &read, used: vec![false; kernel.values.len()] }.block(&mut kernel.body);
    }

    /// Goes through a block backwards, so that every use is seen before the
    /// assignment it uses.
    fn block(&mut self, block: &mut Block) {
        let mut kept = vec![true; block.len()];
        for (statement, kept) in block.iter_mut().zip(&mut kept).rev() {
            *kept = self.statement(statement);
            if *kept {
                statement.operands(&mut |v| self.used[v.0 as usize] = true);
            }
        }
        Self::keep(block, kept);
    }

    /// Whether a statement has to stay, after its blocks were gone through.
    fn statement(&mut self, statement: &mut Statement) -> bool {
        match statement {
            Statement::Let(id, op) => self.used[id.0 as usize] || !op.is_removable(),
            Statement::Texture(ids, _) => ids.iter().any(|id| self.used[id.0 as usize]),
            Statement::StoreLocal { id, .. } => self.read[id.0 as usize],
            Statement::If { then, otherwise, .. } => {
                self.block(otherwise);
                self.block(then);
                !then.is_empty() || !otherwise.is_empty()
            }
            Statement::For { body, .. } => {
                self.block(body);
                !body.is_empty()
            }
            Statement::While { head, condition, body } => {
                self.block(body);
                self.used[condition.0 as usize] = true;
                self.block(head);
                true
            }
            _ => true,
        }
    }

    /// Removes writes to variables that are written again before anyone reads
    /// them.
    fn remove_overwritten(block: &mut Block) {
        // The last write to each variable that nobody has read yet, by its place in the block.
        let mut unread: HashMap<LocalID, usize> = HashMap::new();
        let mut kept = vec![true; block.len()];
        for (index, statement) in block.iter_mut().enumerate() {
            Self::forget_read(std::slice::from_ref(statement), &mut unread);
            if let Statement::StoreLocal { id, index: None, .. } = statement
                && let Some(before) = unread.insert(*id, index)
            {
                kept[before] = false;
            }
            statement.blocks_mut().into_iter().flatten().for_each(Self::remove_overwritten);
        }
        Self::keep(block, kept);
    }

    /// Takes out the variables that statements, or those inside of them, may read. If
    /// a block can be left early, what comes after may read any.
    fn forget_read(statements: &[Statement], unread: &mut HashMap<LocalID, usize>) {
        Statement::walk(statements, &mut |statement| match statement {
            Statement::Let(_, Op::LoadLocal { id, .. }) => {
                unread.remove(id);
            }
            Statement::Break | Statement::Continue | Statement::Return => unread.clear(),
            _ => {}
        });
    }

    /// Leaves the statements in the block that are marked, all at once: taking the others out
    /// one by one would move the rest each time.
    fn keep(block: &mut Block, kept: Vec<bool>) {
        let mut kept = kept.into_iter();
        block.retain(|_| kept.next().unwrap_or(true));
    }
}

/// What the results of a kernel depend on.
struct Uses<'a> {
    /// The statement that assigns each value, except for the numbers of loops.
    assigned: Vec<Option<&'a Statement>>,
    /// The writes to each variable.
    written: Vec<Vec<&'a Statement>>,
    /// The values that are known to be used, and those of them whose operands are not yet.
    used: Vec<bool>,
    waiting: Vec<ValueID>,
}

impl<'a> Uses<'a> {
    /// Which variables something is made of that can be seen outside of the kernel. Not
    /// among them are those that are only read to write them again, as a sum that a loop
    /// adds up for nobody.
    fn find(kernel: &'a Kernel) -> Vec<bool> {
        let (values, locals) = (kernel.values.len(), kernel.locals.len());
        let mut uses = Self {
            assigned: vec![None; values],
            written: vec![Vec::new(); locals],
            used: vec![false; values],
            waiting: Vec::new(),
        };
        Statement::walk(&kernel.body, &mut |statement| uses.note(statement));
        let mut read = vec![false; locals];
        let mut found: Vec<LocalID> = kernel.interface.clone().locals().map(|id| *id).collect();
        let mut operands = Vec::new();
        loop {
            while let Some(id) = found.pop() {
                if !std::mem::replace(&mut read[id.0 as usize], true) {
                    for statement in std::mem::take(&mut uses.written[id.0 as usize]) {
                        statement.collect_operands(&mut operands);
                    }
                    uses.mark(&mut operands);
                }
            }
            let Some(value) = uses.waiting.pop() else { return read };
            if let Some(statement) = uses.assigned[value.0 as usize] {
                if let Statement::Let(_, Op::LoadLocal { id, .. }) = statement {
                    found.push(*id);
                }
                statement.collect_operands(&mut operands);
                uses.mark(&mut operands);
            }
        }
    }

    fn mark(&mut self, values: &mut Vec<ValueID>) {
        for value in values.drain(..) {
            if !std::mem::replace(&mut self.used[value.0 as usize], true) {
                self.waiting.push(value);
            }
        }
    }

    /// Notes what a statement assigns or writes, and marks what has an effect of its own.
    fn note(&mut self, statement: &'a Statement) {
        let mut operands = Vec::new();
        match statement {
            Statement::Let(id, op) => {
                self.assigned[id.0 as usize] = Some(statement);
                if !op.is_removable() {
                    operands.push(*id);
                }
            }
            Statement::Texture(ids, _) => {
                ids.iter().for_each(|id| self.assigned[id.0 as usize] = Some(statement));
            }
            Statement::StoreLocal { id, .. } => self.written[id.0 as usize].push(statement),
            Statement::While { condition, .. } => operands.push(*condition),
            _ => statement.collect_operands(&mut operands),
        }
        self.mark(&mut operands);
    }
}
