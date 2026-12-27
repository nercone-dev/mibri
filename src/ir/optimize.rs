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
    /// What variables hold after the statements so far, where that is known.
    held: HashMap<LocalID, ValueID>,
}

#[derive(Default)]
struct Scope {
    statements: Block,
    /// Pure operations computed in this block.
    known: HashMap<(Scalar, Op), ValueID>,
    /// What `held` said before each change in this block, to go back to at its end. (A
    /// copy for each block took a second for some thousand blocks with as many variables.)
    before: Vec<(LocalID, Option<ValueID>)>,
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
            held: HashMap::new(),
        };
        for statement in std::mem::take(&mut kernel.body) {
            optimizer.statement(statement);
        }
        kernel.body = optimizer.scopes.pop().map(|s| s.statements).unwrap_or_default();
        Self::remove_overwritten(&mut kernel.body);
        Self::remove_unused(kernel);
        Self::renumber(kernel);
    }

    /// Notes what a variable holds from here on, if that is known.
    fn hold(&mut self, id: LocalID, value: Option<ValueID>) {
        let before = match value {
            Some(value) => self.held.insert(id, value),
            None => self.held.remove(&id),
        };
        if before != value
            && let Some(scope) = self.scopes.last_mut()
        {
            scope.before.push((id, before));
        }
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
        written.into_iter().for_each(|id| self.hold(id, None));
    }

    fn block(&mut self, block: Block, is_loop: bool) -> Block {
        self.scopes.push(Scope { is_loop, ..Scope::default() });
        for statement in block {
            self.statement(statement);
        }
        let Scope { statements, before, .. } = self.scopes.pop().unwrap_or_default();
        for (id, value) in before.into_iter().rev() {
            match value {
                Some(value) => self.held.insert(id, value),
                None => self.held.remove(&id),
            };
        }
        statements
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
                if let Some(value) = self.held.get(&local) {
                    self.names[id.0 as usize] = *value;
                    return;
                }
                self.hold(local, Some(id));
                self.levels[id.0 as usize] = level;
                self.push(statement);
            }
            Statement::Let(id, _) => {
                self.levels[id.0 as usize] = level;
                self.push(statement);
            }
            Statement::StoreLocal { id, index: None, value } => {
                self.hold(id, Some(value));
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
        let read = Uses::find(kernel);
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

    /// Gives the values and variables that are left the lowest numbers: tables of what comes
    /// after have a place for each, and devices are asked for the types of all of them.
    fn renumber(kernel: &mut Kernel) {
        fn visit(block: &mut Block, value: &mut dyn FnMut(&mut ValueID), local: &mut dyn FnMut(&mut LocalID)) {
            for statement in block {
                statement.operands(value);
                match statement {
                    Statement::Let(id, op) => {
                        if let Op::LoadLocal { id, .. } = op {
                            local(id);
                        }
                        value(id);
                    }
                    Statement::Texture(ids, _) => ids.iter_mut().for_each(&mut *value),
                    Statement::StoreLocal { id, .. } => local(id),
                    Statement::If { then, otherwise, .. } => {
                        visit(then, value, local);
                        visit(otherwise, value, local);
                    }
                    Statement::For { index, body, .. } => {
                        value(index);
                        visit(body, value, local);
                    }
                    Statement::While { head, condition, body } => {
                        visit(head, value, local);
                        value(condition);
                        visit(body, value, local);
                    }
                    _ => {}
                }
            }
        }
        /// The new numbers, in the order in which the old ones are first seen.
        struct Numbers<T> {
            new: Vec<Option<u32>>,
            left: Vec<T>,
        }
        impl<T: Copy> Numbers<T> {
            fn of(&mut self, old: u32, all: &[T]) -> u32 {
                *self.new[old as usize].get_or_insert_with(|| {
                    self.left.push(all[old as usize]);
                    self.left.len() as u32 - 1
                })
            }
        }
        let (values, locals) = (&kernel.values, &kernel.locals);
        let mut kept_values = Numbers { new: vec![None; values.len()], left: Vec::new() };
        let mut kept_locals = Numbers { new: vec![None; locals.len()], left: Vec::new() };
        let mut local = |id: &mut LocalID| id.0 = kept_locals.of(id.0, locals);
        kernel.interface.locals().for_each(&mut local);
        visit(&mut kernel.body, &mut |id| id.0 = kept_values.of(id.0, values), &mut local);
        (kernel.values, kernel.locals) = (kept_values.left, kept_locals.left);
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
        uses.block(&kernel.body);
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

    /// Notes what is assigned and written, and marks what has an effect of its own.
    fn block(&mut self, block: &'a Block) {
        for statement in block {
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
            statement.blocks().into_iter().flatten().for_each(|block| self.block(block));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Flow, Global, Variable, View};
    use crate::precompile::Profile;

    /// A sum that is only read to add to it is not computed, and leaves no variable behind
    /// and no numbers without a value.
    #[test]
    fn sums_for_nobody_are_removed() {
        let target = Profile::metal(false).target;
        let kernel = Builder::build("sums", Stage::Compute, [1; 3], &target, || {
            let out = View::<f32>::parameter(Access::ReadWrite);
            let i = Global::id().x();
            let (kept, lost, others) = (Flow::variable(0.0f32), Flow::variable(0.0f32), Flow::variable(1.0f32));
            Flow::for_each(Flow::range::<u32>(0, 10), |_: crate::kernel::Expr<u32>| {
                let value = out.at(i).get();
                kept.set(kept.get() + value);
                lost.set(lost.get() + value.sin() * others.get());
                others.set(others.get() + lost.get());
            });
            out.at(i).set(kept.get());
        });
        let kernel = kernel.unwrap();
        assert!(!kernel.uses(&|op| matches!(op, Op::Unary(UnaryOp::Sin, _))));
        assert_eq!(kernel.locals.iter().filter(|local| local.scalar == Scalar::F32).count(), 1);
        assert!(kernel.assigned().into_iter().all(|is_assigned| is_assigned));
    }
}
