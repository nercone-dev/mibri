//! Loops with all loops inside of them, asked once whether all of their indices are inside.

use super::span::Spans;
use super::{Divider, Index, Loop, Values};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// A loop with all loops inside of it, whose indices all have a [`Span`](super::span::Span).
pub(super) struct Nest<'a> {
    pub(super) outermost: &'a Loop<'a>,
    /// The numbers of its loops, the outermost first, and where they start and end. (Not in a
    /// table, as the order has to be the same each time.)
    ranges: Vec<(ValueID, [ValueID; 2])>,
    pub(super) indices: Vec<Index>,
}

impl<'a> Nest<'a> {
    /// Values that an index is made of at most, each counted as often as it is used. This also
    /// keeps the numbers of a [`Span`](super::span::Span) small.
    const VALUES: u32 = 32;

    /// `None` if there is an index whose span cannot be told before the loop, or nothing to gain.
    fn of(values: &Values, outermost: &'a Loop<'a>) -> Option<Self> {
        let ranges = vec![(outermost.index, outermost.ends)];
        let mut nest = Self { outermost, ranges, indices: Vec::new() };
        let is_told = nest.block(values, outermost.body);
        nest.keep_extremes(values);
        (is_told && nest.indices.iter().any(|index| index.bound.is_some())).then_some(nest)
    }

    /// Notes the indices in a block and the ranges of its loops. `false` if there is one that
    /// cannot be told.
    fn block(&mut self, values: &Values, block: &Block) -> bool {
        block.iter().all(|statement| {
            let is_told = match statement {
                Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => {
                    let index = Index::of(address);
                    let is_told = index.bound.is_none_or(|bound| self.outermost.is_fixed(values, bound))
                        && self.has_span(values, index.value);
                    if is_told && !self.indices.contains(&index) {
                        self.indices.push(index);
                    }
                    is_told
                }
                Statement::For { index, start, end, body } => {
                    let ends = [*start, *end];
                    let is_told = !Loop::is_byte_fill(values, *index, body)
                        && ends.into_iter().all(|id| self.has_span(values, id));
                    self.ranges.push((*index, ends));
                    is_told
                }
                // How often it goes on, and what its variables are, nobody knows.
                Statement::While { .. } => false,
                _ => true,
            };
            is_told && statement.blocks().into_iter().flatten().all(|block| self.block(values, block))
        })
    }

    /// Of indices that only differ by constants, keeps the least and the largest: if these are inside,
    /// so are those between them.
    fn keep_extremes(&mut self, values: &Values) {
        // The indices with the least and the largest constant, for each number and bound.
        let mut kept: Vec<[(Index, i64); 2]> = Vec::new();
        let mut places: HashMap<(ValueID, Option<ValueID>), usize> = HashMap::new();
        for index in std::mem::take(&mut self.indices) {
            // (Only sums from inside of the nest are computed with 64 bits later. Those from outside have
            // wrapped already, if they do.)
            let (base, constant) = values.split(index.value, &|id| self.outermost.is_fixed(values, id));
            let new = (index, constant);
            let place = *places.entry((base, index.bound)).or_insert_with(|| {
                kept.push([new; 2]);
                kept.len() - 1
            });
            let [least, most] = &mut kept[place];
            // (Numbers further apart could be on both sides of where they wrap.)
            if constant.max(most.1) - constant.min(least.1) >= 1 << 31 {
                kept.push([new; 2]);
                continue;
            }
            if constant < least.1 {
                *least = new;
            }
            if constant > most.1 {
                *most = new;
            }
        }
        for [least, most] in kept {
            self.indices.push(least.0);
            if most.0 != least.0 {
                self.indices.push(most.0);
            }
        }
    }

    /// Where the loop with this number starts and ends, if it is one of the nest.
    pub(super) fn range(&self, index: ValueID) -> Option<[ValueID; 2]> {
        self.ranges.iter().find(|(id, _)| *id == index).map(|(_, range)| *range)
    }

    /// Whether [`Spans`] can tell the span of a value, which is made of few others.
    fn has_span(&self, values: &Values, id: ValueID) -> bool {
        self.has_span_within(values, id, &mut { Self::VALUES })
    }

    fn has_span_within(&self, values: &Values, id: ValueID, left: &mut u32) -> bool {
        if *left == 0 || !values.scalar(id).is_integer32() {
            return false;
        }
        *left -= 1;
        if self.outermost.is_fixed(values, id) || self.range(id).is_some() {
            return true;
        }
        match values.definition(id) {
            Some(Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul, a, b)) => {
                self.has_span_within(values, a, left) && self.has_span_within(values, b, left)
            }
            Some(Op::Binary(BinaryOp::Min | BinaryOp::Max | BinaryOp::Rem, a, b) | Op::Select(_, a, b)) => {
                self.has_span_within(values, a, left) && self.has_span_within(values, b, left)
            }
            Some(Op::Binary(BinaryOp::Shl | BinaryOp::Shr, a, b)) => {
                self.has_span_within(values, a, left) && values.constant_of(b).is_some()
            }
            Some(Op::Binary(BinaryOp::Div, a, b)) => {
                let divisor = values.constant_of(b).and_then(Constant::as_integer);
                self.has_span_within(values, a, left) && divisor.is_some_and(|divisor| divisor > 0)
            }
            Some(Op::Binary(BinaryOp::And, a, b)) => [a, b].into_iter().any(|id| values.constant_of(id).is_some()),
            Some(Op::Cast(a) | Op::Bitcast(a)) => self.has_span_within(values, a, left),
            _ => false,
        }
    }

    /// Whether a nest goes round often enough for a question before it.
    fn length(&self, values: &mut Values, out: &mut Block) -> Length {
        let mut known = 1u32;
        let mut others = Vec::new();
        for (_, ends) in &self.ranges {
            match ends.map(|id| values.constant_of(id).map(|constant| constant.bits as u32)) {
                [Some(start), Some(end)] => known = known.saturating_mul(end.wrapping_sub(start)),
                _ => others.push(*ends),
            }
        }
        if known >= Divider::LONG {
            return Length::Long;
        }
        // One loop alone has to go round often enough together with those that are known. (For
        // loops whose ends depend on another one, nobody can tell here.)
        let mut is_long = None;
        for ends in others {
            if !ends.into_iter().all(|id| self.outermost.is_fixed(values, id)) {
                return Length::Long;
            }
            let [start, end] = ends.map(|id| {
                let id = values.before(out, id);
                values.cast(out, id, Scalar::U32)
            });
            let rounds = values.binary(out, BinaryOp::Sub, end, start);
            let least = values.integer(out, Scalar::U32, Divider::LONG.div_ceil(known.max(1)) as i64);
            let is_enough = values.compare(out, CompareOp::Ge, rounds, least);
            is_long = Some(match is_long {
                Some(before) => values.binary(out, BinaryOp::Or, before, is_enough),
                None => is_enough,
            });
        }
        is_long.map_or(Length::Short, Length::LongIf)
    }
}

/// Whether a nest of loops has many rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Length {
    Short,
    Long,
    /// Long if this is true.
    LongIf(ValueID),
}

impl Divider {
    /// Rounds from which on it pays for a GPU to ask before a loop and not in it.
    pub(super) const LONG: u32 = 12;
    /// Statements for the span of an index, about.
    const PER_INDEX: usize = 16;

    /// Writes a loop, with all loops inside of it, once more for the case that every index in it
    /// is inside of its buffer. `false` if that cannot be told before, or is not worth it.
    pub(super) fn open_nest(&mut self, this: &Loop<'_>, out: &mut Block) -> bool {
        // Lanes that get different answers would not come together any more.
        if !self.is_for_processor && this.body.iter().any(|s| s.contains(&Statement::is_collective)) {
            return false;
        }
        let Some(nest) = Nest::of(&self.values, this) else { return false };
        // (A processor finds vectors in a loop without comparisons, however short it is.)
        let length = if self.is_for_processor { Length::Long } else { nest.length(&mut self.values, out) };
        let growth = Self::size(this.body) + nest.indices.len() * Self::PER_INDEX;
        if length == Length::Short || growth > self.room {
            return false;
        }
        let mut question = Block::new();
        let Some(mut are_inside) = Spans::are_inside(&mut self.values, &nest, &mut question) else { return false };
        self.room -= growth;
        if let Length::LongIf(is_long) = length {
            are_inside = self.ask_if(is_long, question, are_inside, out);
        } else {
            out.append(&mut question);
        }

        let mut names = HashMap::new();
        let then = self.copy_unchecked(&nest, &mut names);
        let [start, end] = this.ends;
        let otherwise = vec![Statement::For { index: this.index, start, end, body: this.body.clone() }];
        out.push(Statement::If { condition: are_inside, then, otherwise });
        true
    }

    /// Computes the `answer` to a question only if a condition holds, and takes `false` for it
    /// otherwise.
    fn ask_if(&mut self, condition: ValueID, mut question: Block, answer: ValueID, out: &mut Block) -> ValueID {
        self.locals.push(Local::variable(Scalar::Bool));
        let id = LocalID(self.locals.len() as u32 - 1);
        let no = self.values.bool(out, false);
        out.push(Statement::StoreLocal { id, index: None, value: no });
        question.push(Statement::StoreLocal { id, index: None, value: answer });
        out.push(Statement::If { condition, then: question, otherwise: Block::new() });
        self.values.emit(out, Scalar::Bool, Op::LoadLocal { id, index: None })
    }

    /// A copy of a nest whose indices are inside of their buffers.
    fn copy_unchecked(&mut self, nest: &Nest<'_>, names: &mut HashMap<ValueID, ValueID>) -> Block {
        let Loop { index, ends: [start, end], body, .. } = *nest.outermost;
        let new = self.values.new_value(self.values.scalar(index), None, false);
        names.insert(index, new);
        let mut copy = Block::new();
        self.values.copy(body, names, None, &mut copy);
        Self::remove_bounds(&mut copy);
        if self.is_for_processor {
            let loops = nest.ranges.iter().filter_map(|(index, _)| names.get(index).copied()).collect();
            let copied = names.values().copied().collect();
            Widener { values: &mut self.values, loops, copied }.block(&mut copy);
        }
        let copy = vec![Statement::For { index: new, start, end, body: copy }];
        // (GPUs compute addresses in 32 bits where they can.)
        if self.is_for_processor { copy } else { self.unroll_all(copy) }
    }

    fn remove_bounds(block: &mut Block) {
        for statement in block {
            if let Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } = statement {
                address.bound = None;
            }
            statement.blocks_mut().into_iter().flatten().for_each(Self::remove_bounds);
        }
    }
}

/// Computes the indices in the copy of a nest with 64 bits, so that compilers see how far the
/// rounds are apart.
pub(super) struct Widener<'a> {
    values: &'a mut Values,
    /// The numbers of the loops.
    loops: HashSet<ValueID>,
    /// All values that are computed in the copy.
    copied: HashSet<ValueID>,
}

impl Widener<'_> {
    /// Whether the result of an operation inside of the copy is computed anew, from its operands with 64
    /// bits. Those of others are taken as they are, with a sign ([`Spans`] relies on both).
    pub(super) fn follows(op: &Op) -> bool {
        matches!(
            op,
            Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Shl, ..)
                | Op::Cast(_)
                | Op::Bitcast(_)
        )
    }

    fn block(&mut self, block: &mut Block) {
        for mut statement in std::mem::take(block) {
            if let Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } = &mut statement {
                let mut index = self.widen(address.index, block);
                if let Some(base) = address.base {
                    index = self.values.binary(block, BinaryOp::Add, base, index);
                }
                address.base = Some(index);
                address.index = self.values.integer(block, Scalar::U32, 0);
            }
            statement.blocks_mut().into_iter().flatten().for_each(|block| self.block(block));
            block.push(statement);
        }
    }

    /// An index with 64 bits, computed from the numbers of the loops.
    fn widen(&mut self, id: ValueID, out: &mut Block) -> ValueID {
        if self.loops.contains(&id) {
            return self.values.cast(out, id, Scalar::U64);
        }
        if self.copied.contains(&id) && self.values.definition(id).is_some_and(|op| Self::follows(&op)) {
            match self.values.definition(id) {
                Some(Op::Binary(op @ (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul), a, b)) => {
                    let [a, b] = [a, b].map(|id| self.widen(id, out));
                    return self.values.binary(out, op, a, b);
                }
                Some(Op::Binary(BinaryOp::Shl, a, by)) => {
                    let by = self.values.constant_of(by).map_or(0, |by| by.bits as u32);
                    let a = self.widen(a, out);
                    return self.values.with(out, BinaryOp::Mul, a, 1i64.wrapping_shl(by & 31));
                }
                Some(Op::Cast(a) | Op::Bitcast(a)) => return self.widen(a, out),
                _ => {}
            }
        }
        // (With its sign, as `Spans` takes it.)
        let signed = self.values.sign_extend(out, id);
        self.values.cast(out, signed, Scalar::U64)
    }
}
