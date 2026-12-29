//! Where values and variables are used, and how values are computed.
//!
//! Statements are numbered in the order they are written in: each has a position, a `while` a
//! second one between its head and its body, and a loop another one at its end. What is used in
//! a loop is used in all of its rounds: a variable from its start and to its end, and a value
//! from outside of it to its end.

use super::StatementKey;
use super::ranges::Range;
use crate::ir::*;
use std::cell::OnceCell;
use std::collections::HashMap;

/// The statements between which something is needed, by their positions.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    /// Where a value is computed, or a variable is first used in any way.
    pub first: u32,
    /// The last read.
    pub last: u32,
}

/// Where the variables and values of a kernel are used, and how values are computed.
pub struct Uses<'a> {
    kernel: &'a Kernel,
    position: u32,
    pub locals: Vec<Span>,
    pub values: Vec<Span>,
    definitions: Vec<Option<&'a Op>>,
    /// Where each variable is written.
    stores: Vec<Vec<u32>>,
    /// The positions of barriers, in their order.
    barriers: Vec<u32>,
    barrier_positions: HashMap<StatementKey, u32>,
    /// Between which numbers floats are, once somebody asked.
    pub(super) ranges: OnceCell<HashMap<ValueID, Range>>,
}

/// What a block uses.
#[derive(Default)]
struct Used {
    locals: Vec<LocalID>,
    values: Vec<ValueID>,
}

impl<'a> Uses<'a> {
    pub fn of(kernel: &'a Kernel) -> Self {
        let never = Span { first: u32::MAX, last: 0 };
        let mut uses = Self {
            kernel,
            position: 0,
            locals: vec![never; kernel.locals.len()],
            values: vec![never; kernel.values.len()],
            definitions: vec![None; kernel.values.len()],
            stores: vec![Vec::new(); kernel.locals.len()],
            barriers: Vec::new(),
            barrier_positions: HashMap::new(),
            ranges: OnceCell::new(),
        };
        uses.block(&kernel.body, &mut Used::default());
        uses
    }

    /// How many positions a statement takes, with everything in it.
    pub fn length(statement: &Statement) -> u32 {
        let own = match statement {
            Statement::While { .. } => 3,
            Statement::For { .. } => 2,
            _ => 1,
        };
        own + statement.blocks().into_iter().flatten().flatten().map(Self::length).sum::<u32>()
    }

    /// The position of a barrier.
    pub fn barrier(&self, statement: &Statement) -> u32 {
        self.barrier_positions.get(&StatementKey::of(statement)).copied().unwrap_or(0)
    }

    /// Whether anything reads the value.
    pub fn is_used(&self, value: ValueID) -> bool {
        self.values[value.0 as usize].last > 0
    }

    /// Whether the value is read after a barrier that it was computed before.
    pub fn is_kept(&self, value: ValueID) -> bool {
        let Span { first, last } = self.values[value.0 as usize];
        let next = self.barriers.partition_point(|barrier| *barrier <= first);
        self.barriers.get(next).is_some_and(|barrier| *barrier < last)
    }

    /// Whether a variable still holds what `value` was read from it as, at `position`, whenever
    /// the value is used.
    pub fn is_unchanged(&self, variable: LocalID, value: ValueID, position: u32) -> bool {
        let stores = &self.stores[variable.0 as usize];
        let next = stores.partition_point(|store| *store <= position);
        stores.get(next).is_none_or(|store| *store > self.values[value.0 as usize].last)
    }

    pub fn definition(&self, value: ValueID) -> Option<&'a Op> {
        self.definitions[value.0 as usize]
    }

    pub(super) fn kernel(&self) -> &'a Kernel {
        self.kernel
    }

    pub fn scalar(&self, value: ValueID) -> Scalar {
        self.kernel.scalar(value)
    }

    /// The number that a value is, if it is written in the kernel.
    pub fn constant(&self, value: ValueID) -> Option<Constant> {
        match self.definition(value) {
            Some(Op::Constant(constant)) => Some(*constant),
            _ => None,
        }
    }

    /// The lane that each of the `lanes` of a subgroup names with a value, if that is known.
    pub fn constant_lanes(&self, value: ValueID, lanes: u32) -> Option<Vec<u32>> {
        let source = |lane| self.constant_in_lane(value, lane, 4).map(|source| source.bits as u32 % lanes);
        (0..lanes).map(source).collect()
    }

    /// The number that a value is in a lane, if that is known. `depth` says how many operations
    /// deep to look.
    fn constant_in_lane(&self, value: ValueID, lane: u32, depth: u32) -> Option<Constant> {
        match self.definition(value)? {
            Op::Constant(constant) => Some(*constant),
            Op::Builtin(Builtin::Lane) => Some(Constant::u32(lane)),
            Op::Binary(op, a, b) if depth > 0 => {
                let [a, b] = [a, b].map(|operand| self.constant_in_lane(*operand, lane, depth - 1));
                a?.binary(*op, b?)
            }
            _ => None,
        }
    }

    /// Whether a half is known to have no more digits than its type.
    pub fn is_rounded(&self, value: ValueID) -> bool {
        // (Private variables and arrays hold what was computed.)
        matches!(
            self.definition(value),
            Some(
                Op::Constant(_) | Op::Argument(_) | Op::Load(_) | Op::LoadShared { .. } | Op::Cast(_) | Op::Bitcast(_)
            )
        )
    }

    /// Whether a `U32` is known to be the same number as an `I32`.
    pub fn is_below_sign(&self, value: ValueID, depth: u32) -> bool {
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
                self.constant(*by).is_some_and(|by| !(by.bits as u32).is_multiple_of(32))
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
                    self.stores[id.0 as usize].push(start);
                    used.locals.push(*id);
                }
                Statement::Barrier => {
                    self.barriers.push(start);
                    self.barrier_positions.insert(StatementKey::of(statement), start);
                }
                Statement::For { index, body, .. } => {
                    self.values[index.0 as usize].first = start;
                    self.block(body, used);
                    self.end_loop(start, &used.locals[locals..], &used.values[values..]);
                    // It is raised at the end of each round.
                    self.read(&[*index]);
                }
                Statement::While { head, condition, body } => {
                    self.block(head, used);
                    self.position += 1;
                    self.read(&[*condition]);
                    used.values.push(*condition);
                    self.block(body, used);
                    self.end_loop(start, &used.locals[locals..], &used.values[values..]);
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
    fn end_loop(&mut self, start: u32, locals: &[LocalID], values: &[ValueID]) {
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
