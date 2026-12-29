//! Values that move by the same distance in each round of a loop.

use super::middle::{Fact, Limit, MiddleFinder};
use super::{Divider, Values};
use crate::ir::*;

/// `terms + constant + step * round + lane * number of the lane`, in 32 bits that wrap. Whether a
/// number has a sign makes no difference here: it says how the 32 bits are read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Line {
    /// Sorted, each value with the same shift only once.
    pub(super) terms: Vec<Term>,
    pub(super) constant: i32,
    pub(super) step: i32,
    pub(super) lane: i32,
}

/// `(value >> shift) * factor`, of a value that does not change in the loop. It is shifted as a
/// number with a sign, and the bits that are lost are zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Term {
    pub(super) value: ValueID,
    pub(super) shift: u32,
    pub(super) factor: i32,
}

impl Line {
    fn constant(constant: i32) -> Self {
        Self { constant, ..Self::default() }
    }

    /// `self + other * times`
    fn plus(mut self, other: &Self, times: i32) -> Self {
        for term in &other.terms {
            let factor = term.factor.wrapping_mul(times);
            match self.terms.iter_mut().find(|known| (known.value, known.shift) == (term.value, term.shift)) {
                Some(known) => known.factor = known.factor.wrapping_add(factor),
                None => self.terms.push(Term { factor, ..*term }),
            }
        }
        self.terms.retain(|term| term.factor != 0);
        self.terms.sort_unstable();
        self.constant = self.constant.wrapping_add(other.constant.wrapping_mul(times));
        self.step = self.step.wrapping_add(other.step.wrapping_mul(times));
        self.lane = self.lane.wrapping_add(other.lane.wrapping_mul(times));
        self
    }

    fn times(&self, by: i32) -> Self {
        Self::default().plus(self, by)
    }

    /// The number, if it is always the same one.
    pub(super) fn number(&self) -> Option<i32> {
        (self.terms.is_empty() && self.is_fixed()).then_some(self.constant)
    }

    /// Whether it is the same in all rounds and lanes.
    fn is_fixed(&self) -> bool {
        self.step == 0 && self.lane == 0
    }

    /// The line without so many of its lowest bits, for numbers from zero on. `None` if that is no
    /// line: only the constant may have any of these bits.
    fn shifted(&self, values: &Values, bits: u32) -> Option<Self> {
        let is_whole = |factor: i32| factor.trailing_zeros() >= bits;
        if !is_whole(self.step) || !is_whole(self.lane) {
            return None;
        }
        let terms = match self.terms.as_slice() {
            [] => Vec::new(),
            // (The bits of a sum that wrapped would not be those of its parts.)
            [term @ Term { value, shift: 0, factor: 1 }] if Self::is_multiple(values, *value, bits) => {
                vec![Term { shift: bits, ..*term }]
            }
            _ => return None,
        };
        Some(Self { terms, constant: self.constant >> bits, step: self.step >> bits, lane: self.lane >> bits })
    }

    /// Whether so many of the lowest bits of a value are zero.
    fn is_multiple(values: &Values, id: ValueID, bits: u32) -> bool {
        let zeros = |id: ValueID| values.constant_of(id).map_or(0, |c| (c.bits as u32).trailing_zeros());
        match values.definition(id) {
            Some(Op::Binary(BinaryOp::Mul, a, b)) => zeros(a).max(zeros(b)) >= bits,
            Some(Op::Binary(BinaryOp::Shl, _, by)) => {
                values.constant_of(by).is_some_and(|by| by.bits as u32 & 31 >= bits)
            }
            _ => zeros(id) >= bits,
        }
    }

    /// Computes the sum of the terms as a number of 64 bits.
    pub(super) fn sum_of_terms(&self, values: &mut Values, out: &mut Block) -> Option<ValueID> {
        let mut sum = None;
        for Term { value, shift, factor } in &self.terms {
            let mut word = *value;
            if *shift > 0 {
                word = values.cast(out, word, Scalar::I32);
                word = values.with(out, BinaryOp::Shr, word, *shift as i64);
            }
            let word = values.cast(out, word, Scalar::U32);
            let part = values.with(out, BinaryOp::Mul, word, *factor as i64);
            sum = Some(match sum {
                Some(sum) => values.binary(out, BinaryOp::Add, sum, part),
                None => part,
            });
        }
        // A sum that wrapped is most likely one below zero. Any number with the same 32 bits is
        // right: if it is inside of the limits, it is the index.
        sum.map(|sum| values.sign_extend(out, sum))
    }
}

/// How values become lines. What has to hold in the middle for that is noted as limits, and which
/// side a `min` or `select` takes there as facts.
impl MiddleFinder<'_> {
    /// An integer of 32 bits as a line, if it is one in the middle.
    pub(super) fn line(&mut self, id: ValueID) -> Option<Line> {
        self.count()?;
        if !self.values.scalar(id).is_integer32() {
            return None;
        }
        if let Some(constant) = self.values.constant_of(id) {
            return Some(Line::constant(constant.bits as i32));
        }
        if id == self.around.index {
            return Some(Line { step: 1, ..Line::default() });
        }
        if self.around.is_outside(self.values, id) {
            return Some(Line { terms: vec![Term { value: id, shift: 0, factor: 1 }], ..Line::default() });
        }
        match self.values.definition(id)? {
            Op::Builtin(Builtin::Lane) => Some(Line { lane: 1, ..Line::default() }),
            Op::Cast(a) | Op::Bitcast(a) if self.values.scalar(a).is_integer32() => self.line(a),
            Op::Binary(op, a, b) => match op {
                BinaryOp::Add => Some(self.line(a)?.plus(&self.line(b)?, 1)),
                BinaryOp::Sub => Some(self.line(a)?.plus(&self.line(b)?, -1)),
                BinaryOp::Mul => {
                    let (a, b) = (self.line(a)?, self.line(b)?);
                    match (a.number(), b.number()) {
                        (_, Some(by)) => Some(a.times(by)),
                        (Some(by), _) => Some(b.times(by)),
                        _ => None,
                    }
                }
                BinaryOp::Shl => {
                    let by = self.values.constant_of(b)?.bits as u32;
                    Some(self.line(a)?.times(1i32.wrapping_shl(by)))
                }
                BinaryOp::Div | BinaryOp::Shr | BinaryOp::Rem | BinaryOp::And => self.line_of_part(id, op, a, b),
                BinaryOp::Min | BinaryOp::Max => self.line_of_clamped(id, op, a, b),
                _ => None,
            },
            Op::Select(condition, a, b) => {
                let Some(Fact::Flag(flag)) = self.fact(condition) else { return None };
                let chosen = if flag { a } else { b };
                let line = self.line(chosen)?;
                self.middle.facts.insert(id, Fact::Same(chosen));
                Some(line)
            }
            _ => None,
        }
    }

    /// The quotient or remainder of a line that moves by multiples of a power of two, divided by
    /// that.
    fn line_of_part(&mut self, id: ValueID, op: BinaryOp, a: ValueID, by: ValueID) -> Option<Line> {
        let by = self.values.constant_of(by)?.bits as u32;
        let bits = match op {
            BinaryOp::Shr => by & 31,
            BinaryOp::And => by.checked_add(1).filter(|n| n.is_power_of_two())?.ilog2(),
            _ => Some(by).filter(|n| n.is_power_of_two())?.ilog2(),
        };
        let line = self.line(a)?;
        let quotient = line.shifted(self.values, bits)?;
        // (Below zero a quotient is rounded in another way.)
        self.stay_in_type(&line, Scalar::U32);
        self.stay_in_type(&line, self.values.scalar(id));
        Some(match op {
            BinaryOp::Div | BinaryOp::Shr => quotient,
            _ => Line::constant(line.constant & ((1u32 << bits) - 1) as i32),
        })
    }

    /// A `min` or `max` with a fixed value. The middle ends where that is taken.
    fn line_of_clamped(&mut self, id: ValueID, op: BinaryOp, a: ValueID, b: ValueID) -> Option<Line> {
        let (line, fixed) = self.line_and_fixed(a, b)?;
        self.stay_in_type(&line, self.values.scalar(id));
        let is_lower = op == BinaryOp::Max;
        self.limit(Limit { line: line.clone(), is_lower, base: Some(fixed), plus: i64::from(!is_lower) });
        let changing = if fixed == b { a } else { b };
        self.middle.facts.insert(id, Fact::Same(changing));
        Some(line)
    }

    /// Of two values the one that changes, as a line, and the one that does not.
    pub(super) fn line_and_fixed(&mut self, a: ValueID, b: ValueID) -> Option<(Line, ValueID)> {
        let (changing, fixed) = match [a, b].map(|id| self.around.is_fixed(self.values, id)) {
            [false, true] => (a, b),
            [true, false] => (b, a),
            _ => return None,
        };
        let line = self.line(changing)?;
        let is_small = |step: i32| (step as i64).abs() <= Divider::MOST_STEP;
        (!line.is_fixed() && is_small(line.step) && is_small(line.lane)).then_some((line, fixed))
    }
}
