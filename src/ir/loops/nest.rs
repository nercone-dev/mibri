//! Loops with all loops inside of them, whose indices are inside of their buffers or not as
//! a whole.

use super::{Divider, Round};
use crate::ir::*;
use std::collections::HashMap;

/// A loop with all loops inside of it.
pub(super) struct Nest {
    /// The numbers of its loops, the outermost first, and where they start and end. (In an
    /// order that is always the same, as kernels are found by what is made of them.)
    pub(super) ranges: Vec<(ValueID, [ValueID; 2])>,
    /// The indices of its addresses, and what they are below.
    pub(super) indices: Vec<(ValueID, Option<ValueID>)>,
}

impl Nest {
    fn range(&self, index: ValueID) -> Option<[ValueID; 2]> {
        self.ranges.iter().find(|(id, _)| *id == index).map(|(_, range)| *range)
    }
}

/// How often a nest of loops goes round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rounds {
    Few,
    Many,
    /// Often enough if this is true.
    Known(ValueID),
}

impl Divider {
    /// Writes a loop, with all loops inside of it, once more for the case that every index in it
    /// is inside of its buffer, if that can be told before. `false` if it cannot.
    pub(super) fn enter(&mut self, round: &Round<'_>, ends: [ValueID; 2], body: &Block, out: &mut Block) -> bool {
        // Lanes that get different answers would not come together any more.
        if !self.is_vectors && body.iter().any(|s| s.contains(&Self::needs_all_lanes)) {
            return false;
        }
        let mut nest = Nest { ranges: vec![(round.index, ends)], indices: Vec::new() };
        if !self.reach(body, round, &mut nest) || nest.indices.iter().all(|(_, bound)| bound.is_none()) {
            return false;
        }
        // (A processor finds vectors in a loop without questions, however short it is.)
        let is_long = if self.is_vectors { None } else { Some(self.rounds(round, &nest, out)) };
        if is_long == Some(Rounds::Few) {
            return false;
        }
        let room = Self::size(body) + nest.indices.len() * Self::PER_INDEX;
        if room > self.room {
            return false;
        }
        self.room -= room;
        let mut question = Block::new();
        let Some(holds) = self.ask(round, &nest, &mut question) else { return false };
        let holds = match is_long {
            // Only the first question is asked where a loop turns out to be short.
            Some(Rounds::Known(is_long)) => {
                self.locals.push(Local { scalar: Scalar::Bool, length: None });
                let id = LocalID(self.locals.len() as u32 - 1);
                let no = self.values.emit(out, Scalar::Bool, Op::Constant(Constant::bool(false)));
                out.push(Statement::StoreLocal { id, index: None, value: no });
                question.push(Statement::StoreLocal { id, index: None, value: holds });
                out.push(Statement::If { condition: is_long, then: question, otherwise: Block::new() });
                self.values.emit(out, Scalar::Bool, Op::LoadLocal { id, index: None })
            }
            _ => {
                out.append(&mut question);
                holds
            }
        };
        let scalar = self.values.scalar(round.index);
        let index = self.values.new_value(scalar, None, false);
        let mut names = HashMap::from([(round.index, index)]);
        let mut fast = Block::new();
        self.values.copy(body, &mut names, None, &mut fast);
        self.widen(&mut fast, &nest, &names);
        let [start, end] = ends;
        let mut then = vec![Statement::For { index, start, end, body: fast }];
        if !self.is_vectors {
            then = self.unroll_all(then);
        }
        let otherwise = vec![Statement::For { index: round.index, start, end, body: body.clone() }];
        out.push(Statement::If { condition: holds, then, otherwise });
        true
    }

    /// Whether a statement means something else if a part of the lanes is elsewhere.
    fn needs_all_lanes(statement: &Statement) -> bool {
        matches!(
            statement,
            Statement::Let(_, Op::Subgroup(..) | Op::Shuffle(..) | Op::Any(_) | Op::All(_))
                | Statement::TileZero(_)
                | Statement::TileLoad { .. }
                | Statement::TileStore { .. }
                | Statement::TileMultiply { .. }
        )
    }

    /// Whether all indices of a nest are inside of their buffers.
    fn ask(&mut self, round: &Round<'_>, nest: &Nest, out: &mut Block) -> Option<ValueID> {
        let mut spans = HashMap::new();
        let mut holds = self.values.emit(out, Scalar::Bool, Op::Constant(Constant::bool(true)));
        for (index, bound) in &nest.indices {
            let [least, most] = self.span(*index, round, nest, &mut spans, &mut holds, out)?;
            let end = match bound {
                Some(bound) => {
                    let bound = self.values.before(out, *bound);
                    self.values.cast(out, bound, Scalar::I64)
                }
                None => self.values.integer(out, Scalar::I64, 1 << 32),
            };
            let zero = self.values.integer(out, Scalar::I64, 0);
            self.also(&mut holds, CompareOp::Ge, least, zero, out);
            self.also(&mut holds, CompareOp::Lt, most, end, out);
        }
        Some(holds)
    }

    /// Whether a nest goes round often enough for a question before it.
    fn rounds(&mut self, round: &Round<'_>, nest: &Nest, out: &mut Block) -> Rounds {
        let mut known = 1u32;
        let mut others = Vec::new();
        for (_, ends) in &nest.ranges {
            match ends.map(|id| self.values.constant_of(id).map(|constant| constant.bits as u32)) {
                [Some(start), Some(end)] => known = known.saturating_mul(end.wrapping_sub(start)),
                _ => others.push(*ends),
            }
        }
        if known >= Self::LONG {
            return Rounds::Many;
        }
        // One loop alone has to go round often enough together with those that are known. (For
        // loops whose ends depend on another one, nobody can tell here.)
        let mut is_long = None;
        for ends in others {
            if !ends.into_iter().all(|id| self.fixed(id, round)) {
                return Rounds::Many;
            }
            let [start, end] = ends.map(|id| {
                let id = self.values.before(out, id);
                self.values.cast(out, id, Scalar::U32)
            });
            let rounds = self.values.binary(out, BinaryOp::Sub, end, start);
            let least = self.values.integer(out, Scalar::U32, Self::LONG.div_ceil(known.max(1)) as i64);
            let is_enough = self.values.emit(out, Scalar::Bool, Op::Compare(CompareOp::Ge, rounds, least));
            is_long = Some(match is_long {
                Some(before) => self.values.binary(out, BinaryOp::Or, before, is_enough),
                None => is_enough,
            });
        }
        is_long.map_or(Rounds::Few, Rounds::Known)
    }

    /// Notes the indices in a nest of loops, and the ranges of its loops. `false` if there is
    /// an index whose range cannot be told before.
    pub(super) fn reach(&self, block: &Block, round: &Round<'_>, nest: &mut Nest) -> bool {
        block.iter().all(|statement| {
            let is_known = match statement {
                Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => {
                    let key = (address.index, address.bound);
                    let is_known = address.bound.is_none_or(|bound| self.fixed(bound, round))
                        && self.is_told(address.index, round, nest);
                    if is_known && !nest.indices.contains(&key) {
                        nest.indices.push(key);
                    }
                    is_known
                }
                Statement::For { index, start, end, body } => {
                    let is_known = !self.is_byte_fill(*index, body)
                        && [*start, *end].into_iter().all(|id| self.is_told(id, round, nest));
                    nest.ranges.push((*index, [*start, *end]));
                    is_known
                }
                // How often it goes on, and what its variables are, nobody knows.
                Statement::While { .. } => false,
                _ => true,
            };
            is_known && statement.blocks().into_iter().flatten().all(|block| self.reach(block, round, nest))
        })
    }

    /// Whether [`span`](Self::span) can tell the range of a value that is made of few others.
    fn is_told(&self, id: ValueID, round: &Round<'_>, nest: &Nest) -> bool {
        self.has_span(id, round, nest, &mut { Self::MOST_VALUES })
    }

    pub(super) fn has_span(&self, id: ValueID, round: &Round<'_>, nest: &Nest, left: &mut u32) -> bool {
        if *left == 0 || !matches!(self.values.scalar(id), Scalar::U32 | Scalar::I32) {
            return false;
        }
        *left -= 1;
        if self.fixed(id, round) || nest.range(id).is_some() {
            return true;
        }
        match self.values.definition(id) {
            Some(Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul, a, b)) => {
                self.has_span(a, round, nest, left) && self.has_span(b, round, nest, left)
            }
            Some(Op::Binary(BinaryOp::Shl, a, b)) => {
                self.has_span(a, round, nest, left) && self.values.constant_of(b).is_some()
            }
            Some(Op::Cast(a) | Op::Bitcast(a)) => self.has_span(a, round, nest, left),
            _ => false,
        }
    }

    pub(super) fn also(&mut self, holds: &mut ValueID, op: CompareOp, a: ValueID, b: ValueID, out: &mut Block) {
        let is_true = self.values.emit(out, Scalar::Bool, Op::Compare(op, a, b));
        *holds = self.values.binary(out, BinaryOp::And, *holds, is_true);
    }

    /// Adds to `holds` that a range is inside of another one.
    pub(super) fn keep(&mut self, holds: &mut ValueID, [least, most]: [ValueID; 2], ends: [i64; 2], out: &mut Block) {
        let [start, end] = ends.map(|n| self.values.integer(out, Scalar::I64, n));
        self.also(holds, CompareOp::Ge, least, start, out);
        self.also(holds, CompareOp::Le, most, end, out);
    }

    /// Computes the least and the largest number that a value has in a nest of loops, as
    /// numbers of 64 bits that do not wrap. What has to be true for that is added to `holds`.
    pub(super) fn span(
        &mut self,
        id: ValueID,
        round: &Round<'_>,
        nest: &Nest,
        known: &mut HashMap<ValueID, [ValueID; 2]>,
        holds: &mut ValueID,
        out: &mut Block,
    ) -> Option<[ValueID; 2]> {
        if let Some(span) = known.get(&id) {
            return Some(*span);
        }
        let span = if self.fixed(id, round) {
            // (A number below zero has the same 32 bits as a large one without a sign.)
            let id = self.values.before(out, id);
            let signed = self.values.cast(out, id, Scalar::I32);
            [self.values.cast(out, signed, Scalar::I64); 2]
        } else if let Some([start, end]) = nest.range(id) {
            // The loop itself compares 32 bits, so its ends must not have wrapped. (Numbers
            // below 2^31 are the same with a sign and without.)
            let is_signed = self.values.scalar(id) == Scalar::I32;
            let start = self.span(start, round, nest, known, holds, out)?;
            let end = self.span(end, round, nest, known, holds, out)?;
            for [least, most] in [start, end] {
                self.keep(holds, [least, most], [if is_signed { -(1 << 31) } else { 0 }, (1 << 31) - 1], out);
            }
            let ([least, _], [_, end]) = (start, end);
            // (A loop without a round has no index that matters.)
            let last = self.values.with(out, BinaryOp::Sub, end, 1);
            [least, self.values.binary(out, BinaryOp::Max, last, least)]
        } else {
            match self.values.definition(id)? {
                Op::Binary(BinaryOp::Add, a, b) => {
                    let a = self.span(a, round, nest, known, holds, out)?;
                    let b = self.span(b, round, nest, known, holds, out)?;
                    [0, 1].map(|i| self.values.binary(out, BinaryOp::Add, a[i], b[i]))
                }
                Op::Binary(BinaryOp::Sub, a, b) => {
                    let a = self.span(a, round, nest, known, holds, out)?;
                    let b = self.span(b, round, nest, known, holds, out)?;
                    [0, 1].map(|i| self.values.binary(out, BinaryOp::Sub, a[i], b[1 - i]))
                }
                Op::Binary(op @ (BinaryOp::Mul | BinaryOp::Shl), a, b) => {
                    let a = self.span(a, round, nest, known, holds, out)?;
                    let b = if op == BinaryOp::Shl {
                        let by = self.values.constant_of(b)?.bits as u32;
                        [self.values.integer(out, Scalar::I64, 1i64.wrapping_shl(by & 31)); 2]
                    } else {
                        self.span(b, round, nest, known, holds, out)?
                    };
                    // Of numbers from zero on that are not too large, and neither is the product:
                    // sums of a few such numbers are far from 2^63.
                    self.keep(holds, a, [0, 1 << 31], out);
                    self.keep(holds, b, [0, 1 << 31], out);
                    let product = [0, 1].map(|i| self.values.binary(out, BinaryOp::Mul, a[i], b[i]));
                    self.keep(holds, product, [0, 1 << 32], out);
                    product
                }
                Op::Cast(a) | Op::Bitcast(a) => self.span(a, round, nest, known, holds, out)?,
                _ => return None,
            }
        };
        known.insert(id, span);
        Some(span)
    }

    /// Takes the bounds out of a nest of loops that was copied, and for processors computes its
    /// indices with 64 bits. `names` are what the values of the loops became.
    pub(super) fn widen(&mut self, block: &mut Block, nest: &Nest, names: &HashMap<ValueID, ValueID>) {
        for mut statement in std::mem::take(block) {
            match &mut statement {
                Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => {
                    address.bound = None;
                    // (GPUs compute addresses in 32 bits where they can.)
                    if !self.is_vectors {
                        block.push(statement);
                        continue;
                    }
                    let mut index = self.wide(address.index, nest, names, block);
                    if let Some(base) = address.base {
                        index = self.values.binary(block, BinaryOp::Add, base, index);
                    }
                    address.base = Some(index);
                    address.index = self.values.integer(block, Scalar::U32, 0);
                }
                Statement::If { then, otherwise, .. } => {
                    self.widen(then, nest, names);
                    self.widen(otherwise, nest, names);
                }
                Statement::For { body, .. } => self.widen(body, nest, names),
                _ => {}
            }
            block.push(statement);
        }
    }

    /// An index of a nest with 64 bits, computed from the numbers of its loops.
    pub(super) fn wide(
        &mut self,
        id: ValueID,
        nest: &Nest,
        names: &HashMap<ValueID, ValueID>,
        out: &mut Block,
    ) -> ValueID {
        let is_round = nest.ranges.iter().any(|(old, _)| names.get(old) == Some(&id));
        let is_new = names.values().any(|new| *new == id);
        if let (true, false, Some(op)) = (is_new, is_round, self.values.definition(id)) {
            match op {
                Op::Binary(op @ (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul), a, b) => {
                    let [a, b] = [a, b].map(|id| self.wide(id, nest, names, out));
                    return self.values.binary(out, op, a, b);
                }
                Op::Binary(BinaryOp::Shl, a, by) => {
                    let by = self.values.constant_of(by).map_or(0, |by| by.bits as u32);
                    let a = self.wide(a, nest, names, out);
                    return self.values.with(out, BinaryOp::Mul, a, 1i64.wrapping_shl(by & 31));
                }
                Op::Cast(a) | Op::Bitcast(a) => return self.wide(a, nest, names, out),
                _ => {}
            }
        }
        if is_round {
            return self.values.cast(out, id, Scalar::U64);
        }
        // (As in `span`.)
        let signed = self.values.cast(out, id, Scalar::I32);
        let signed = self.values.cast(out, signed, Scalar::I64);
        self.values.cast(out, signed, Scalar::U64)
    }
}
