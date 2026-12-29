//! In which rounds the middle of a loop starts and ends.

use super::middle::{Limit, Middle};
use super::{Loop, Values};
use crate::ir::*;

/// The three parts of a loop.
pub(super) struct Parts {
    /// Whether there can be rounds before the middle.
    pub(super) has_before: bool,
    /// Where the middle starts.
    pub(super) start: ValueID,
    /// Where it ends. That may be before its start: then there is none.
    pub(super) end: ValueID,
    /// Where the rounds after it start.
    pub(super) rest: ValueID,
}

/// The rounds in which a limit holds.
enum Rounds {
    /// From this one on.
    From(ValueID),
    /// All before this one.
    Below(ValueID),
    /// All of them or none, as this says.
    All(ValueID),
}

impl Limit {
    /// Computes in which rounds, from zero on, the limit holds.
    fn rounds(&self, values: &mut Values, lanes: u32, out: &mut Block) -> Rounds {
        // The lane that comes closest to the limit decides.
        let last_lane = self.line.lane as i64 * (lanes as i64 - 1);
        let furthest = if self.is_lower { last_lane.min(0) } else { last_lane.max(0) };
        let fixed = self.plus - self.line.constant as i64 - furthest;
        let mut left = match self.base {
            Some(base) => {
                let base = values.before(out, base);
                values.cast(out, base, Scalar::I64)
            }
            None => values.integer(out, Scalar::I64, 0),
        };
        if let Some(terms) = self.line.sum_of_terms(values, out) {
            left = values.binary(out, BinaryOp::Sub, left, terms);
        }
        let left = values.with(out, BinaryOp::Add, left, fixed);

        // From here on: `step * round >= left` for a lower limit, and `< left` for others.
        let step = self.line.step as i64;
        if step == 0 {
            let zero = values.integer(out, Scalar::I64, 0);
            let op = if self.is_lower { CompareOp::Le } else { CompareOp::Gt };
            return Rounds::All(values.compare(out, op, left, zero));
        }
        let (left, is_start) = if step > 0 {
            (left, self.is_lower)
        } else {
            // `round <= -left / size`, or `round > -left / size`
            let zero = values.integer(out, Scalar::I64, 0);
            let other = values.binary(out, BinaryOp::Sub, zero, left);
            (values.with(out, BinaryOp::Add, other, 1), !self.is_lower)
        };
        // Rounded up: the first round that is not below the limit divided by the step.
        let size = step.abs();
        let raised = values.with(out, BinaryOp::Add, left, size - 1);
        let raised = values.with(out, BinaryOp::Max, raised, 0);
        let round = values.with(out, BinaryOp::Div, raised, size);
        if is_start { Rounds::From(round) } else { Rounds::Below(round) }
    }
}

impl Middle {
    /// Computes where the middle of a loop starts and ends, before the loop.
    pub(super) fn parts(&self, values: &mut Values, around: &Loop<'_>, lanes: u32, out: &mut Block) -> Parts {
        let scalar = values.scalar(around.index);
        let [start, end] = around.ends.map(|id| values.before(out, id));
        let last = values.cast(out, end, Scalar::I64);
        let first = values.cast(out, start, Scalar::I64);
        let mut to = last;
        let mut from = None;
        let is_below_zero = |c: Constant| (c.bits as i64) < 0;
        // (Limits are only right for rounds from zero on.)
        if scalar == Scalar::I32 && values.constant_of(start).is_none_or(is_below_zero) {
            from = Some(values.with(out, BinaryOp::Max, first, 0));
        }
        for limit in &self.limits {
            match limit.rounds(values, lanes, out) {
                Rounds::From(round) => {
                    from = Some(values.binary(out, BinaryOp::Max, from.unwrap_or(first), round));
                }
                Rounds::Below(round) => to = values.binary(out, BinaryOp::Min, to, round),
                Rounds::All(holds) => {
                    let zero = values.integer(out, Scalar::I64, 0);
                    to = values.emit(out, Scalar::I64, Op::Select(holds, to, zero));
                }
            }
        }
        // (Without a round at all, the zero of above can lie behind an end below zero.)
        let to = values.binary(out, BinaryOp::Min, to, last);
        let from = from.map(|from| values.binary(out, BinaryOp::Min, from, last));
        let rest = values.binary(out, BinaryOp::Max, from.unwrap_or(first), to);
        Parts {
            has_before: from.is_some(),
            start: from.map_or(start, |from| values.cast(out, from, scalar)),
            end: values.cast(out, to, scalar),
            rest: values.cast(out, rest, scalar),
        }
    }
}
