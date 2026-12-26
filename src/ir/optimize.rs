use super::*;
use std::collections::{HashMap, HashSet};

/// Improvements that hold for every target: equal computations are done once,
/// computations that do not change in a loop leave it, variables whose value is
/// known are not read, and what nobody uses is dropped. Everything a target's
/// own compiler does better is left to it.
pub struct Optimizer {
    /// What each value of the input became.
    names: Vec<ValueID>,
    /// Depth of the block each value is assigned in.
    levels: Vec<usize>,
    scalars: Vec<Scalar>,
    scopes: Vec<Scope>,
}

#[derive(Default)]
struct Scope {
    statements: Block,
    /// Pure operations computed in this block.
    known: HashMap<(Scalar, Op), ValueID>,
    /// What variables hold after the statements so far, where that is known.
    held: HashMap<LocalID, ValueID>,
    /// Whether the block runs repeatedly.
    is_loop: bool,
}

impl Optimizer {
    pub fn run(kernel: &mut Kernel) {
        let mut optimizer = Self {
            names: (0..kernel.values.len() as u32).map(ValueID).collect(),
            levels: vec![0; kernel.values.len()],
            scalars: kernel.values.clone(),
            scopes: vec![Scope::default()],
        };
        for statement in std::mem::take(&mut kernel.body) {
            optimizer.statement(statement);
        }
        kernel.body = optimizer.scopes.pop().map(|s| s.statements).unwrap_or_default();
        Self::remove_overwritten(&mut kernel.body);
        Self::remove_unused(kernel);
    }

    /// The variables that are written in a block or the blocks inside of it.
    fn find_written(block: &Block, written: &mut HashSet<LocalID>) {
        for statement in block {
            if let Statement::StoreLocal { id, .. } = statement {
                written.insert(*id);
            }
            statement.blocks().into_iter().flatten().for_each(|b| Self::find_written(b, written));
        }
    }

    /// Forgets what the blocks of a statement may change.
    fn forget(&mut self, blocks: [&Block; 2]) {
        let mut written = HashSet::new();
        blocks.into_iter().for_each(|block| Self::find_written(block, &mut written));
        if let Some(scope) = self.scopes.last_mut() {
            scope.held.retain(|id, _| !written.contains(id));
        }
    }

    fn block(&mut self, block: Block, is_loop: bool) -> Block {
        let held = self.scopes.last().map(|scope| scope.held.clone()).unwrap_or_default();
        self.scopes.push(Scope { is_loop, held, ..Scope::default() });
        for statement in block {
            self.statement(statement);
        }
        self.scopes.pop().map(|s| s.statements).unwrap_or_default()
    }

    fn push(&mut self, statement: Statement) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.statements.push(statement);
        }
    }

    fn name(&self, value: ValueID) -> ValueID {
        self.names[value.0 as usize]
    }

    fn statement(&mut self, mut statement: Statement) {
        let names = &self.names;
        statement.operands(&mut |v| *v = names[v.0 as usize]);
        let level = self.scopes.len() - 1;
        match statement {
            Statement::Let(id, op) if op.is_pure() => self.pure(id, op),
            Statement::Let(id, Op::LoadLocal { id: local, index: None }) => {
                let Some(scope) = self.scopes.last_mut() else { return };
                if let Some(value) = scope.held.get(&local) {
                    self.names[id.0 as usize] = *value;
                    return;
                }
                scope.held.insert(local, id);
                self.levels[id.0 as usize] = level;
                self.push(statement);
            }
            Statement::Let(id, _) => {
                self.levels[id.0 as usize] = level;
                self.push(statement);
            }
            Statement::StoreLocal { id, index: None, value } => {
                if let Some(scope) = self.scopes.last_mut() {
                    scope.held.insert(id, value);
                }
                self.push(statement);
            }
            Statement::Texture(ids, _) => {
                for id in ids {
                    self.levels[id.0 as usize] = level;
                }
                self.push(statement);
            }
            Statement::If { condition, then, otherwise } => {
                let then = self.block(then, false);
                let otherwise = self.block(otherwise, false);
                self.forget([&then, &otherwise]);
                if !then.is_empty() || !otherwise.is_empty() {
                    self.push(Statement::If { condition, then, otherwise });
                }
            }
            Statement::For { index, start, end, body } => {
                self.forget([&body, &Vec::new()]);
                self.levels[index.0 as usize] = level + 1;
                let body = self.block(body, true);
                self.push(Statement::For { index, start, end, body });
            }
            Statement::While { head, condition, body } => {
                self.forget([&head, &body]);
                let head = self.block(head, true);
                let condition = self.name(condition);
                let body = self.block(body, true);
                self.push(Statement::While { head, condition, body });
            }
            statement => self.push(statement),
        }
    }

    fn pure(&mut self, id: ValueID, mut op: Op) {
        let scalar = self.scalars[id.0 as usize];
        // Equal floats can have different bits, so constants compare by bits,
        // which `Constant` already does.
        let key = (scalar, op);
        if let Some(known) = self.scopes.iter().rev().find_map(|scope| scope.known.get(&key)) {
            self.names[id.0 as usize] = *known;
            return;
        }
        let mut lowest = 0;
        op.operands(&mut |v| lowest = lowest.max(self.levels[v.0 as usize]));
        let current = self.scopes.len() - 1;
        let free = matches!(op, Op::Constant(_) | Op::Builtin(_) | Op::Argument(_) | Op::AddressOf(_));
        // The outermost block whose inner neighbour is a loop. Leaving only an
        // `if` gains nothing and would compute what may not be needed; if there
        // is a loop around it, too, once is better than in many rounds.
        let level = if free { 0 } else { (lowest..current).find(|l| self.scopes[l + 1].is_loop).unwrap_or(current) };
        self.levels[id.0 as usize] = level;
        let scope = &mut self.scopes[level];
        scope.statements.push(Statement::Let(id, op));
        scope.known.insert(key, id);
    }

    /// Removes writes to variables that are written again before anyone reads
    /// them.
    fn remove_overwritten(block: &mut Block) {
        let mut unread: HashMap<LocalID, usize> = HashMap::new();
        let mut removed = Vec::new();
        for (index, statement) in block.iter_mut().enumerate() {
            match statement {
                Statement::StoreLocal { id, index: None, .. } => removed.extend(unread.insert(*id, index)),
                Statement::Let(_, Op::LoadLocal { id, .. }) => {
                    unread.remove(id);
                }
                Statement::If { then, otherwise, .. } => {
                    Self::remove_overwritten(then);
                    Self::remove_overwritten(otherwise);
                }
                Statement::For { body, .. } => Self::remove_overwritten(body),
                Statement::While { head, body, .. } => {
                    Self::remove_overwritten(head);
                    Self::remove_overwritten(body);
                }
                // What comes after the block may read.
                Statement::Break | Statement::Continue | Statement::Return => unread.clear(),
                _ => {}
            }
            if statement.blocks().into_iter().flatten().next().is_some() {
                for block in statement.blocks().into_iter().flatten() {
                    Self::forget_read(block, &mut unread);
                }
            }
        }
        removed.sort_unstable();
        let mut removed = removed.into_iter().peekable();
        let mut index = 0;
        block.retain(|_| {
            index += 1;
            removed.next_if_eq(&(index - 1)).is_none()
        });
    }

    /// Takes out the variables that a block, or one inside of it, may read. If
    /// it can be left early, what comes after may read any.
    fn forget_read(block: &Block, unread: &mut HashMap<LocalID, usize>) {
        for statement in block {
            match statement {
                Statement::Let(_, Op::LoadLocal { id, .. }) => {
                    unread.remove(id);
                }
                Statement::Break | Statement::Continue | Statement::Return => unread.clear(),
                _ => {}
            }
            statement.blocks().into_iter().flatten().for_each(|b| Self::forget_read(b, unread));
        }
    }

    fn remove_unused(kernel: &mut Kernel) {
        let mut read = vec![false; kernel.locals.len()];
        fn find_reads(block: &Block, read: &mut [bool]) {
            for statement in block {
                if let Statement::Let(_, Op::LoadLocal { id, .. }) = statement {
                    read[id.0 as usize] = true;
                }
                statement.blocks().into_iter().flatten().for_each(|b| find_reads(b, read));
            }
        }
        find_reads(&kernel.body, &mut read);
        let interface = &kernel.interface;
        let outputs = interface.position.iter().flatten();
        let outputs = outputs.chain(interface.varyings.iter().map(|(id, _)| id));
        for id in outputs.chain(interface.colors.iter().flatten()).chain(&interface.depth) {
            read[id.0 as usize] = true;
        }
        let mut used = vec![false; kernel.values.len()];
        Self::sweep(&mut kernel.body, &read, &mut used);
    }

    /// Goes through a block backwards, so that every use is seen before the
    /// assignment it uses.
    fn sweep(block: &mut Block, read: &[bool], used: &mut [bool]) {
        let mut kept = vec![true; block.len()];
        for (statement, kept) in block.iter_mut().zip(&mut kept).rev() {
            let keep = match statement {
                Statement::Let(id, op) => used[id.0 as usize] || !op.is_removable(),
                Statement::Texture(ids, _) => ids.iter().any(|id| used[id.0 as usize]),
                Statement::StoreLocal { id, .. } => read[id.0 as usize],
                Statement::If { then, otherwise, .. } => {
                    Self::sweep(otherwise, read, used);
                    Self::sweep(then, read, used);
                    !then.is_empty() || !otherwise.is_empty()
                }
                Statement::For { body, .. } => {
                    Self::sweep(body, read, used);
                    !body.is_empty()
                }
                Statement::While { head, condition, body } => {
                    Self::sweep(body, read, used);
                    used[condition.0 as usize] = true;
                    Self::sweep(head, read, used);
                    true
                }
                _ => true,
            };
            if keep {
                statement.operands(&mut |v| used[v.0 as usize] = true);
            }
            *kept = keep;
        }
        // All at once: taking them out one by one would move the rest each time.
        let mut kept = kept.into_iter();
        block.retain(|_| kept.next().unwrap_or(true));
    }
}
