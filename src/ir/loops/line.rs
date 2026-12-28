//! Indices that move by the same distance in each round of a loop.

use super::middle::{Known, Middle};
use super::{Divider, Round};
use crate::ir::*;

/// A value that does not change in a loop, as a number with a sign and without so many of its
/// lowest bits, all of which are zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Term {
    pub(crate) value: ValueID,
    pub(crate) bits: u32,
}

/// `terms + constant + step * round + lane * number of the lane`, in 32 bits. The
/// terms do not change in the loop, and come with a factor.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Line {
    pub(crate) terms: Vec<(Term, u32)>,
    pub(crate) constant: u32,
    pub(crate) step: u32,
    pub(crate) lane: u32,
}

impl Line {
    pub(super) fn plus(mut self, other: &Self, times: u32) -> Self {
        for (id, factor) in &other.terms {
            let factor = factor.wrapping_mul(times);
            match self.terms.iter_mut().find(|(known, _)| known == id) {
                Some((_, known)) => *known = known.wrapping_add(factor),
                None => self.terms.push((*id, factor)),
            }
        }
        self.terms.retain(|(_, factor)| *factor != 0);
        self.terms.sort_unstable();
        self.constant = self.constant.wrapping_add(other.constant.wrapping_mul(times));
        self.step = self.step.wrapping_add(other.step.wrapping_mul(times));
        self.lane = self.lane.wrapping_add(other.lane.wrapping_mul(times));
        self
    }

    pub(super) fn times(&self, by: u32) -> Self {
        Self::default().plus(self, by)
    }

    /// The number, if it is one.
    pub(super) fn number(&self) -> Option<u32> {
        (self.terms.is_empty() && self.step == 0 && self.lane == 0).then_some(self.constant)
    }

    /// Whether it is the same in all rounds and lanes.
    pub(super) fn is_fixed(&self) -> bool {
        self.step == 0 && self.lane == 0
    }
}

impl Divider {
    /// A value of 32 bits as a line, if it is one in the middle.
    pub(super) fn line(&self, id: ValueID, round: &Round<'_>, middle: &mut Middle) -> Option<Line> {
        middle.count()?;
        let scalar = self.values.scalar(id);
        if !matches!(scalar, Scalar::U32 | Scalar::I32) {
            return None;
        }
        if let Some(constant) = self.values.constant_of(id) {
            return Some(Line { constant: constant.bits as u32, ..Line::default() });
        }
        if id == round.index {
            return Some(Line { step: 1, ..Line::default() });
        }
        if !round.inside.contains(&id) && !self.values.is_varying(id) {
            return Some(Line { terms: vec![(Term { value: id, bits: 0 }, 1)], ..Line::default() });
        }
        match self.values.definition(id)? {
            Op::Builtin(Builtin::Lane) => Some(Line { lane: 1, ..Line::default() }),
            Op::Binary(BinaryOp::Add, a, b) => {
                let a = self.line(a, round, middle)?;
                Some(a.plus(&self.line(b, round, middle)?, 1))
            }
            Op::Binary(BinaryOp::Sub, a, b) => {
                let a = self.line(a, round, middle)?;
                Some(a.plus(&self.line(b, round, middle)?, u32::MAX))
            }
            Op::Binary(BinaryOp::Mul, a, b) => {
                let (a, b) = (self.line(a, round, middle)?, self.line(b, round, middle)?);
                match (a.number(), b.number()) {
                    (_, Some(by)) => Some(a.times(by)),
                    (Some(by), _) => Some(b.times(by)),
                    _ => None,
                }
            }
            Op::Binary(BinaryOp::Shl, a, b) => {
                let by = self.values.constant_of(b)?.bits as u32;
                Some(self.line(a, round, middle)?.times(1u32.wrapping_shl(by)))
            }
            Op::Cast(a) | Op::Bitcast(a) if matches!(self.values.scalar(a), Scalar::U32 | Scalar::I32) => {
                self.line(a, round, middle)
            }
            // Of a line that moves by multiples of a power of two.
            Op::Binary(op @ (BinaryOp::Div | BinaryOp::Shr | BinaryOp::Rem | BinaryOp::And), a, by) => {
                let by = self.values.constant_of(by)?.bits as u32;
                let bits = match op {
                    BinaryOp::Shr => by & 31,
                    BinaryOp::And => by.checked_add(1).filter(|n| n.is_power_of_two())?.ilog2(),
                    _ => Some(by).filter(|n| n.is_power_of_two())?.ilog2(),
                };
                let line = self.line(a, round, middle)?;
                let divided = self.divided(&line, bits)?;
                // (Below zero a quotient is rounded in another way.)
                self.stay_within(&line, Scalar::U32, middle);
                self.stay_within(&line, scalar, middle);
                Some(match op {
                    BinaryOp::Div | BinaryOp::Shr => divided,
                    _ => Line { constant: line.constant & ((1 << bits) - 1), ..Line::default() },
                })
            }
            Op::Binary(op @ (BinaryOp::Min | BinaryOp::Max), a, b) => {
                let (line, limit) = self.line_and_limit(a, b, round, middle)?;
                // Below a least value or above a largest one is where the middle ends.
                let is_lower = op == BinaryOp::Max;
                self.stay(&line, scalar, is_lower, limit, middle);
                let chosen = if self.fixed(b, round) { a } else { b };
                middle.known.insert(id, Known::Same(chosen));
                Some(line)
            }
            Op::Select(condition, a, b) => {
                let Some(Known::Flag(flag)) = self.decide(condition, round, middle) else { return None };
                let chosen = if flag { a } else { b };
                let line = self.line(chosen, round, middle)?;
                middle.known.insert(id, Known::Same(chosen));
                Some(line)
            }
            _ => None,
        }
    }

    /// A line, whose numbers are from zero on, without so many of its lowest bits: another line
    /// if only its constant has any.
    pub(super) fn divided(&self, line: &Line, bits: u32) -> Option<Line> {
        let is_whole = |factor: u32| factor.trailing_zeros() >= bits;
        if !is_whole(line.step) || !is_whole(line.lane) {
            return None;
        }
        let terms = match line.terms.as_slice() {
            [] => Vec::new(),
            // (The bits of a sum that wrapped would not be those of its parts.)
            [(Term { value, bits: 0 }, 1)] if self.is_multiple(*value, bits) => {
                vec![(Term { value: *value, bits }, 1)]
            }
            _ => return None,
        };
        let divide = |n: u32| ((n as i32) >> bits) as u32;
        Some(Line { terms, constant: divide(line.constant), step: divide(line.step), lane: divide(line.lane) })
    }

    /// Whether so many of the lowest bits of a value are zero.
    pub(super) fn is_multiple(&self, id: ValueID, bits: u32) -> bool {
        let zeros = |id: ValueID| self.values.constant_of(id).map_or(0, |c| (c.bits as u32).trailing_zeros());
        match self.values.definition(id) {
            Some(Op::Binary(BinaryOp::Mul, a, b)) => zeros(a).max(zeros(b)) >= bits,
            Some(Op::Binary(BinaryOp::Shl, _, by)) => {
                self.values.constant_of(by).is_some_and(|by| by.bits as u32 & 31 >= bits)
            }
            _ => zeros(id) >= bits,
        }
    }

    /// Of two values the one that changes, as a line, and the one that does not.
    pub(super) fn line_and_limit(
        &self,
        a: ValueID,
        b: ValueID,
        round: &Round<'_>,
        middle: &mut Middle,
    ) -> Option<(Line, ValueID)> {
        let (changing, fixed) = match (self.fixed(a, round), self.fixed(b, round)) {
            (false, true) => (a, b),
            (true, false) => (b, a),
            _ => return None,
        };
        let line = self.line(changing, round, middle)?;
        let steps = [line.step, line.lane].map(|step| (step as i32 as i64).abs());
        (!line.is_fixed() && steps.into_iter().all(|step| step <= Self::MOST_STEP)).then_some((line, fixed))
    }
}
