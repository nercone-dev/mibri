//! What a kernel still needs at a barrier.

use super::super::super::analysis::Analysis;
use crate::ir::*;
use std::collections::HashMap;

/// The statements between which something is needed, by their positions in the
/// kernel.
#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    /// The first use of any kind.
    pub(super) first: u32,
    /// The last read.
    pub(super) last: u32,
}

/// Where the variables and values of a kernel are used. What is used in a loop is
/// used in all of its rounds: from its start, or to its end.
pub(super) struct Uses {
    position: u32,
    pub(super) locals: Vec<Span>,
    pub(super) values: Vec<Span>,
    /// By their [`Analysis::key`].
    barriers: HashMap<usize, u32>,
}

/// What a block uses.
#[derive(Default)]
struct Used {
    locals: Vec<LocalID>,
    values: Vec<ValueID>,
}

impl Uses {
    pub(super) fn of(kernel: &Kernel) -> Self {
        let never = Span { first: u32::MAX, last: 0 };
        let (locals, values) = (vec![never; kernel.locals.len()], vec![never; kernel.values.len()]);
        let mut uses = Self { position: 0, locals, values, barriers: HashMap::new() };
        uses.block(&kernel.body, &mut Used::default());
        uses
    }

    pub(super) fn barrier(&self, statement: &Statement) -> u32 {
        self.barriers.get(&Analysis::key(statement)).copied().unwrap_or(0)
    }

    fn block(&mut self, block: &Block, used: &mut Used) {
        for statement in block {
            self.position += 1;
            let start = self.position;
            let (locals, values) = (used.locals.len(), used.values.len());
            statement.collect_operands(&mut used.values);
            for value in &used.values[values..] {
                self.values[value.0 as usize].last = start;
            }
            match statement {
                Statement::Let(_, Op::LoadLocal { id, .. }) => {
                    let span = &mut self.locals[id.0 as usize];
                    *span = Span { first: span.first.min(start), last: start };
                    used.locals.push(*id);
                }
                Statement::StoreLocal { id, .. } => {
                    let span = &mut self.locals[id.0 as usize];
                    span.first = span.first.min(start);
                    used.locals.push(*id);
                }
                Statement::Barrier => {
                    self.barriers.insert(Analysis::key(statement), start);
                }
                Statement::While { condition, .. } => used.values.push(*condition),
                _ => {}
            }
            statement.blocks().into_iter().flatten().for_each(|block| self.block(block, used));
            if matches!(statement, Statement::For { .. } | Statement::While { .. }) {
                self.position += 1;
                for id in &used.locals[locals..] {
                    let span = &mut self.locals[id.0 as usize];
                    span.first = span.first.min(start);
                    if span.last >= start {
                        span.last = self.position;
                    }
                }
                for id in &used.values[values..] {
                    self.values[id.0 as usize].last = self.position;
                }
            }
        }
    }
}
