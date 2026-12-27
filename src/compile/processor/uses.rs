//! What a kernel does with its values and variables, as the writers of machine code need to
//! know it.

use super::analysis::Analysis;
use crate::ir::*;
use std::collections::HashMap;

/// The statements between which something is needed, by their positions in the
/// kernel.
#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    /// Where a value is computed, or a variable is first used in any way.
    pub(super) first: u32,
    /// The last read.
    pub(super) last: u32,
}

/// Where the variables and values of a kernel are used, and how values are computed. What
/// is used in a loop is used in all of its rounds: a variable from its start and to its end,
/// and a value from outside of it to its end.
pub(super) struct Uses<'a> {
    kernel: &'a Kernel,
    position: u32,
    pub(super) locals: Vec<Span>,
    pub(super) values: Vec<Span>,
    definitions: Vec<Option<&'a Op>>,
    /// The positions of barriers, in their order, and by their [`Analysis::key`].
    barriers: Vec<u32>,
    keys: HashMap<usize, u32>,
}

/// What a block uses.
#[derive(Default)]
struct Used {
    locals: Vec<LocalID>,
    values: Vec<ValueID>,
}

impl<'a> Uses<'a> {
    pub(super) fn of(kernel: &'a Kernel) -> Self {
        let never = Span { first: u32::MAX, last: 0 };
        let mut uses = Self {
            kernel,
            position: 0,
            locals: vec![never; kernel.locals.len()],
            values: vec![never; kernel.values.len()],
            definitions: vec![None; kernel.values.len()],
            barriers: Vec::new(),
            keys: HashMap::new(),
        };
        uses.block(&kernel.body, &mut Used::default());
        uses
    }

    /// The position of a barrier.
    pub(super) fn barrier(&self, statement: &Statement) -> u32 {
        self.keys.get(&Analysis::key(statement)).copied().unwrap_or(0)
    }

    /// Whether anything reads the value.
    pub(super) fn is_used(&self, value: ValueID) -> bool {
        self.values[value.0 as usize].last > 0
    }

    /// Whether the value is read after a barrier that it was computed before.
    pub(super) fn is_kept(&self, value: ValueID) -> bool {
        let Span { first, last } = self.values[value.0 as usize];
        let next = self.barriers.partition_point(|barrier| *barrier <= first);
        self.barriers.get(next).is_some_and(|barrier| *barrier < last)
    }

    pub(super) fn definition(&self, value: ValueID) -> Option<&'a Op> {
        self.definitions[value.0 as usize]
    }

    /// What a value is in a lane, if that is known.
    pub(super) fn known(&self, value: ValueID, lane: u32, depth: u32) -> Option<Constant> {
        match self.definition(value)? {
            Op::Constant(constant) => Some(*constant),
            Op::Builtin(Builtin::Lane) => Some(Constant::u32(lane)),
            Op::Binary(op, a, b) if depth > 0 => {
                self.known(*a, lane, depth - 1)?.binary(*op, self.known(*b, lane, depth - 1)?)
            }
            _ => None,
        }
    }

    /// Whether a half is known to have no more digits than its type.
    pub(super) fn is_rounded(&self, value: ValueID) -> bool {
        // (Private variables and arrays hold what was computed.)
        matches!(
            self.definition(value),
            Some(
                Op::Constant(_) | Op::Argument(_) | Op::Load(_) | Op::LoadShared { .. } | Op::Cast(_) | Op::Bitcast(_)
            )
        )
    }

    /// Whether a `U32` is known to be the same number as an `I32`.
    pub(super) fn is_below_sign(&self, value: ValueID, depth: u32) -> bool {
        match self.definition(value) {
            Some(Op::Constant(constant)) => constant.bits as u32 <= i32::MAX as u32,
            Some(Op::Cast(a)) => matches!(self.kernel.scalar(*a), Scalar::Bool | Scalar::U8 | Scalar::U16),
            Some(Op::Binary(BinaryOp::And, a, b)) if depth > 0 => {
                self.is_below_sign(*a, depth - 1) || self.is_below_sign(*b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Or, a, b)) if depth > 0 => {
                self.is_below_sign(*a, depth - 1) && self.is_below_sign(*b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Shr, _, by)) => {
                matches!(self.definition(*by), Some(Op::Constant(by)) if !(by.bits as u32).is_multiple_of(32))
            }
            _ => false,
        }
    }

    fn read(&mut self, values: &[ValueID]) {
        for value in values {
            self.values[value.0 as usize].last = self.position;
        }
    }

    fn block(&mut self, block: &'a Block, used: &mut Used) {
        for statement in block {
            self.position += 1;
            let start = self.position;
            let (locals, values) = (used.locals.len(), used.values.len());
            statement.collect_operands(&mut used.values);
            self.read(&used.values[values..]);
            match statement {
                Statement::Let(id, op) => {
                    self.values[id.0 as usize].first = start;
                    self.definitions[id.0 as usize] = Some(op);
                    if let Op::LoadLocal { id, .. } = op {
                        let span = &mut self.locals[id.0 as usize];
                        *span = Span { first: span.first.min(start), last: start };
                        used.locals.push(*id);
                    }
                }
                Statement::StoreLocal { id, .. } => {
                    let span = &mut self.locals[id.0 as usize];
                    span.first = span.first.min(start);
                    used.locals.push(*id);
                }
                Statement::Barrier => {
                    self.barriers.push(start);
                    self.keys.insert(Analysis::key(statement), start);
                }
                Statement::For { index, body, .. } => {
                    self.values[index.0 as usize].first = start;
                    self.block(body, used);
                    self.repeat(start, &used.locals[locals..], &used.values[values..]);
                    // It is raised at the end of each round.
                    self.read(&[*index]);
                }
                Statement::While { head, condition, body } => {
                    self.block(head, used);
                    self.position += 1;
                    self.read(&[*condition]);
                    used.values.push(*condition);
                    self.block(body, used);
                    self.repeat(start, &used.locals[locals..], &used.values[values..]);
                }
                Statement::If { then, otherwise, .. } => {
                    self.block(then, used);
                    self.block(otherwise, used);
                }
                _ => {}
            }
        }
    }

    /// Ends a loop that began at `start` and used these: in the next round, all of it is still
    /// to come. (What is computed inside is computed anew.)
    fn repeat(&mut self, start: u32, locals: &[LocalID], values: &[ValueID]) {
        self.position += 1;
        for id in locals {
            let span = &mut self.locals[id.0 as usize];
            span.first = span.first.min(start);
            if span.last >= start {
                span.last = self.position;
            }
        }
        for id in values {
            let span = &mut self.values[id.0 as usize];
            if span.first < start {
                span.last = self.position;
            }
        }
    }
}
