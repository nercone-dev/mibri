//! The part of a loop where nothing has to be compared.

use super::line::Line;
use super::{Divider, Round};
use crate::ir::*;
use std::collections::HashMap;

/// What a value is in the middle of a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Known {
    Flag(bool),
    Same(ValueID),
}

/// A limit for a [`Line`], as numbers without a limit of bits: from it on, or below it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Limit {
    pub(crate) line: Line,
    pub(crate) is_lower: bool,
    /// A value that does not change in the loop, if it is not zero, and what is added to it.
    pub(crate) by: Option<ValueID>,
    pub(crate) plus: i64,
}

/// What is known in the middle of a loop, and what has to hold there for that.
#[derive(Default)]
pub(crate) struct Middle {
    pub(crate) limits: Vec<Limit>,
    pub(crate) known: HashMap<ValueID, Known>,
    /// Indices of addresses with a bound that they are below.
    pub(crate) indices: HashMap<(ValueID, Option<ValueID>), Line>,
    /// Whether something need not be asked in the middle.
    pub(crate) is_worth_it: bool,
    /// Values that may still be looked at for the current index or condition.
    left: u32,
}

impl Middle {
    /// Values that an index or a condition is made of at most. Whatever is used twice is looked at
    /// twice, so that a long chain would never come to an end.
    const VALUES: u32 = 64;

    /// Starts with another index or condition.
    pub(super) fn start(&mut self) {
        self.left = Self::VALUES;
    }

    /// Counts a value. `None` if there were too many.
    pub(super) fn count(&mut self) -> Option<()> {
        self.left = self.left.checked_sub(1)?;
        Some(())
    }
}

impl Divider {
    /// Goes through what the middle of a loop does, and notes what has to hold there.
    pub(super) fn look(&self, block: &Block, round: &Round<'_>, middle: &mut Middle) {
        for statement in block {
            match statement {
                Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => {
                    self.look_at_address(address, round, middle);
                }
                Statement::If { condition, then, otherwise } => {
                    let is_asked = |block: &Block| {
                        block.iter().any(|s| {
                            s.contains(&|s| {
                                matches!(
                                    s,
                                    Statement::Let(_, Op::Load(_))
                                        | Statement::Store { .. }
                                        | Statement::For { .. }
                                        | Statement::While { .. }
                                )
                            })
                        })
                    };
                    let known = if is_asked(then) || is_asked(otherwise) {
                        middle.start();
                        self.decide(*condition, round, middle)
                    } else {
                        None
                    };
                    match known {
                        Some(Known::Flag(true)) => self.look(then, round, middle),
                        Some(Known::Flag(false)) => self.look(otherwise, round, middle),
                        _ => [then, otherwise].into_iter().for_each(|block| self.look(block, round, middle)),
                    }
                }
                _ => statement.blocks().into_iter().flatten().for_each(|block| self.look(block, round, middle)),
            }
        }
    }

    pub(super) fn look_at_address(&self, address: &Address, round: &Round<'_>, middle: &mut Middle) {
        let key = (address.index, address.bound);
        if middle.indices.contains_key(&key) {
            return;
        }
        // (What is asked for on the way holds whether or not the index is of use.)
        let (limits, known) = (middle.limits.len(), middle.known.clone());
        middle.start();
        let line = self.line(address.index, round, middle);
        let is_fixed = |id: ValueID| !round.inside.contains(&id) && !self.values.is_varying(id);
        let is_usable = |line: &Line| {
            let lane = line.lane as i32 as i64;
            line.terms.iter().all(|(term, _)| is_fixed(term.value))
                && (line.step as i32 as i64).abs() <= Self::MOST_STEP
                && (0..=Self::MOST_STEP).contains(&lane)
        };
        let Some(line) = line.filter(is_usable).filter(|_| address.bound.is_none_or(is_fixed)) else {
            middle.limits.truncate(limits);
            middle.known = known;
            return;
        };
        self.limit(middle, Limit { line: line.clone(), is_lower: true, by: None, plus: 0 });
        let plus = if address.bound.is_some() { 0 } else { 1 << 32 };
        self.limit(middle, Limit { line: line.clone(), is_lower: false, by: address.bound, plus });
        middle.is_worth_it |= address.bound.is_some();
        middle.indices.insert(key, line);
    }

    /// Notes a limit, together with a similar one if there is one.
    pub(super) fn limit(&self, middle: &mut Middle, limit: Limit) {
        let constant = |limit: &Limit| limit.line.constant as i32 as i64 - limit.plus;
        let shape = |limit: &Limit| Line { constant: 0, ..limit.line.clone() };
        let same = middle
            .limits
            .iter_mut()
            .find(|known| known.is_lower == limit.is_lower && known.by == limit.by && shape(known) == shape(&limit));
        match same {
            Some(known) => {
                let is_narrower = if limit.is_lower {
                    constant(&limit) < constant(known)
                } else {
                    constant(&limit) > constant(known)
                };
                if is_narrower {
                    *known = limit;
                }
            }
            None => middle.limits.push(limit),
        }
    }

    /// Notes that the middle is where a line, as a number of this type, is at least
    /// (`is_lower`) or at most as large as a fixed value.
    pub(super) fn stay(&self, line: &Line, scalar: Scalar, is_lower: bool, by: ValueID, middle: &mut Middle) {
        self.stay_within(line, scalar, middle);
        self.limit(middle, Limit { line: line.clone(), is_lower, by: Some(by), plus: i64::from(!is_lower) });
    }

    /// Notes that the numbers of a line are those of its type.
    pub(super) fn stay_within(&self, line: &Line, scalar: Scalar, middle: &mut Middle) {
        let (least, end) = if scalar == Scalar::I32 { (i32::MIN as i64, 1 << 31) } else { (0, 1 << 32) };
        self.limit(middle, Limit { line: line.clone(), is_lower: true, by: None, plus: least });
        self.limit(middle, Limit { line: line.clone(), is_lower: false, by: None, plus: end });
    }

    /// What a condition is in the middle, if it can be told: the ends of a loop are where
    /// it changes.
    pub(super) fn decide(&self, id: ValueID, round: &Round<'_>, middle: &mut Middle) -> Option<Known> {
        if let Some(known) = middle.known.get(&id) {
            return Some(*known);
        }
        middle.count()?;
        if self.values.scalar(id) != Scalar::Bool || self.fixed(id, round) {
            return None;
        }
        let known = match self.values.definition(id)? {
            Op::Compare(op, a, b) => {
                let scalar = self.values.scalar(a);
                if !matches!(scalar, Scalar::U32 | Scalar::I32) {
                    return None;
                }
                if let [Some(a), Some(b)] = [a, b].map(|id| self.line(id, round, middle).and_then(|line| line.number()))
                {
                    let [a, b] = [a, b].map(|n| Constant::integer(scalar, n as i128));
                    let known = Known::Flag(a.compare(op, b)?);
                    middle.is_worth_it = true;
                    middle.known.insert(id, known);
                    return Some(known);
                }
                let (line, limit) = self.line_and_limit(a, b, round, middle)?;
                let op = if self.fixed(b, round) {
                    op
                } else {
                    match op {
                        CompareOp::Lt => CompareOp::Gt,
                        CompareOp::Le => CompareOp::Ge,
                        CompareOp::Gt => CompareOp::Lt,
                        CompareOp::Ge => CompareOp::Le,
                        same => same,
                    }
                };
                let is_start = self.values.constant_of(limit).is_some_and(|limit| limit.bits < Self::START);
                // Whether it holds, on which side of the limit the middle is then, and what is
                // added to the limit.
                let (flag, is_lower, plus) = match op {
                    CompareOp::Lt if is_start => (false, true, 0),
                    CompareOp::Lt => (true, false, 0),
                    CompareOp::Le if is_start => (false, true, 1),
                    CompareOp::Le => (true, false, 1),
                    CompareOp::Gt => (true, true, 1),
                    CompareOp::Ge => (true, true, 0),
                    CompareOp::Eq if is_start => (false, true, 1),
                    CompareOp::Eq => (false, false, 0),
                    CompareOp::Ne if is_start => (true, true, 1),
                    CompareOp::Ne => (true, false, 0),
                };
                self.stay_within(&line, scalar, middle);
                self.limit(middle, Limit { line, is_lower, by: Some(limit), plus });
                Known::Flag(flag)
            }
            Op::Unary(UnaryOp::Not, a) => match self.decide(a, round, middle)? {
                Known::Flag(flag) => Known::Flag(!flag),
                Known::Same(_) => return None,
            },
            Op::Binary(op @ (BinaryOp::And | BinaryOp::Or), a, b) => {
                let nothing = op == BinaryOp::And;
                match [a, b].map(|id| self.decide(id, round, middle)) {
                    [Some(Known::Flag(flag)), _] | [_, Some(Known::Flag(flag))] if flag != nothing => Known::Flag(flag),
                    [Some(Known::Flag(_)), Some(Known::Flag(_))] => Known::Flag(nothing),
                    [Some(Known::Flag(_)), _] => Known::Same(b),
                    [_, Some(Known::Flag(_))] => Known::Same(a),
                    _ => return None,
                }
            }
            _ => return None,
        };
        middle.is_worth_it |= matches!(known, Known::Flag(_));
        middle.known.insert(id, known);
        Some(known)
    }

    /// Computes where the middle starts and ends, and where the rest starts, for the numbers
    /// of a loop.
    pub(super) fn limits(
        &mut self,
        middle: &Middle,
        index: ValueID,
        [start, end]: [ValueID; 2],
        out: &mut Block,
    ) -> (ValueID, ValueID, ValueID) {
        let scalar = self.values.scalar(index);
        let [start, end] = [start, end].map(|id| self.values.before(out, id));
        let last = self.values.cast(out, end, Scalar::I64);
        let first = self.values.cast(out, start, Scalar::I64);
        let mut to = last;
        let mut from = None;
        let is_below_zero = |c: Constant| (c.bits as i64) < 0;
        // (All that follows is about rounds from zero on.)
        if scalar == Scalar::I32 && self.values.constant_of(start).is_none_or(is_below_zero) {
            from = Some(self.values.with(out, BinaryOp::Max, first, 0));
        }
        for Limit { line, is_lower, by, plus } in &middle.limits {
            // The lane that comes closest to the limit decides.
            let last_lane = line.lane as i32 as i64 * (self.lanes as i64 - 1);
            let furthest = if *is_lower { last_lane.min(0) } else { last_lane.max(0) };
            let fixed = plus - line.constant as i32 as i64 - furthest;
            let mut left = match by {
                Some(by) => {
                    let by = self.values.before(out, *by);
                    self.values.cast(out, by, Scalar::I64)
                }
                None => self.values.integer(out, Scalar::I64, 0),
            };
            if let Some(terms) = self.values.terms(line, out) {
                left = self.values.binary(out, BinaryOp::Sub, left, terms);
            }
            let left = self.values.with(out, BinaryOp::Add, left, fixed);
            // From here on: `step * round >= left` for a lower limit, and `< left` for others.
            let step = line.step as i32 as i64;
            if step == 0 {
                let zero = self.values.integer(out, Scalar::I64, 0);
                let op = if *is_lower { CompareOp::Le } else { CompareOp::Gt };
                let holds = self.values.emit(out, Scalar::Bool, Op::Compare(op, left, zero));
                to = self.values.emit(out, Scalar::I64, Op::Select(holds, to, zero));
                continue;
            }
            // Rounded up, the first round that is not below a limit divided by the step.
            let (left, is_start) = if step > 0 {
                (left, *is_lower)
            } else {
                // `round <= -left / size`, or `round > -left / size`
                let zero = self.values.integer(out, Scalar::I64, 0);
                let other = self.values.binary(out, BinaryOp::Sub, zero, left);
                (self.values.with(out, BinaryOp::Add, other, 1), !*is_lower)
            };
            let size = step.abs();
            let raised = self.values.with(out, BinaryOp::Add, left, size - 1);
            let raised = self.values.with(out, BinaryOp::Max, raised, 0);
            let bound = self.values.with(out, BinaryOp::Div, raised, size);
            if is_start {
                let before = from.unwrap_or(first);
                from = Some(self.values.binary(out, BinaryOp::Max, before, bound));
            } else {
                to = self.values.binary(out, BinaryOp::Min, to, bound);
            }
        }
        // (Without a round at all, the zero of above can lie behind an end below zero.)
        let to = self.values.binary(out, BinaryOp::Min, to, last);
        let from = from.map(|from| self.values.binary(out, BinaryOp::Min, from, last));
        let rest = self.values.binary(out, BinaryOp::Max, from.unwrap_or(first), to);
        let from = from.map_or(start, |from| self.values.cast(out, from, scalar));
        (from, self.values.cast(out, to, scalar), self.values.cast(out, rest, scalar))
    }
}
