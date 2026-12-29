//! Leaves out what every target can do without.
//!
//! The [`Optimizer`] goes through a kernel once from start to end and writes it again. Then what
//! nobody reads is taken out (`unused`), and what is left is counted anew (`numbers`).

mod numbers;
mod unused;

use super::*;
use std::collections::{HashMap, HashSet};
use unused::Unused;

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
        Unused::remove(kernel);
        Self::close_gaps(kernel);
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

    /// Forgets the variables that these blocks may write to.
    fn forget(&mut self, blocks: &[&Block]) {
        let mut written = HashSet::new();
        for block in blocks {
            Statement::walk(block, &mut |statement| {
                if let Statement::StoreLocal { id, .. } = statement {
                    written.insert(*id);
                }
            });
        }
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
        match statement {
            Statement::Let(id, op) if op.is_pure() => self.pure(id, op),
            Statement::Let(id, Op::LoadLocal { id: local, index: None }) => {
                if let Some(value) = self.held.get(&local) {
                    self.names[id.0 as usize] = *value;
                    return;
                }
                self.hold(local, Some(id));
                self.assign(statement);
            }
            Statement::Let(..) | Statement::Texture(..) => self.assign(statement),
            Statement::StoreLocal { id, index: None, value } => {
                self.hold(id, Some(value));
                self.push(statement);
            }
            Statement::If { condition, then, otherwise } => {
                let then = self.block(then, false);
                let otherwise = self.block(otherwise, false);
                self.forget(&[&then, &otherwise]);
                if !then.is_empty() || !otherwise.is_empty() {
                    self.push(Statement::If { condition, then, otherwise });
                }
            }
            Statement::For { index, start, end, body } => {
                self.forget(&[&body]);
                self.levels[index.0 as usize] = self.scopes.len();
                let body = self.block(body, true);
                self.push(Statement::For { index, start, end, body });
            }
            Statement::While { head, condition, body } => {
                self.forget(&[&head, &body]);
                let head = self.block(head, true);
                let condition = self.name(condition);
                let body = self.block(body, true);
                self.push(Statement::While { head, condition, body });
            }
            statement => self.push(statement),
        }
    }

    /// Adds a statement that assigns values where it stands.
    fn assign(&mut self, statement: Statement) {
        for id in statement.results() {
            self.levels[id.0 as usize] = self.scopes.len() - 1;
        }
        self.push(statement);
    }

    /// Adds a pure operation, unless it was computed before, to the outermost block that gains
    /// from it.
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
        let free = matches!(op, Op::Constant(_) | Op::Builtin(_) | Op::Argument(_));
        // The outermost block with a loop right inside of it. Leaving only an `if` gains
        // nothing and would compute what may not be needed; if there is a loop around it,
        // too, once is better than in many rounds.
        let level = if free { 0 } else { (lowest..current).find(|l| self.scopes[l + 1].is_loop).unwrap_or(current) };
        self.levels[id.0 as usize] = level;
        let scope = &mut self.scopes[level];
        scope.statements.push(Statement::Let(id, op));
        scope.known.insert(key, id);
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
        let mut assigned = vec![false; kernel.values.len()];
        Statement::walk(&kernel.body, &mut |statement| {
            statement.results().iter().for_each(|id| assigned[id.0 as usize] = true);
        });
        assert!(assigned.into_iter().all(|is_assigned| is_assigned));
    }
}
