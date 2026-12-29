//! The middle of a loop: the rounds in which nothing has to be compared.

use super::line::Line;
use super::{Divider, Index, Loop, Values};
use crate::ir::*;
use std::collections::HashMap;

/// What is known in the middle of a loop, and what has to hold there for that.
#[derive(Default)]
pub(crate) struct Middle {
    /// The middle is where all of these hold.
    pub(super) limits: Vec<Limit>,
    pub(super) facts: HashMap<ValueID, Fact>,
    /// The indices that are inside of their buffers.
    pub(super) indices: HashMap<Index, Line>,
}

/// Says that a line, as a number that does not wrap, is not below `base + plus` (`is_lower`), or
/// that it is below it.
#[derive(Clone, Debug)]
pub(super) struct Limit {
    pub(super) line: Line,
    pub(super) is_lower: bool,
    /// A value that does not change in the loop, or zero.
    pub(super) base: Option<ValueID>,
    pub(super) plus: i64,
}

impl Limit {
    /// Whether two limits only differ by a number.
    fn is_similar(&self, other: &Self) -> bool {
        let shape = |line: &Line| Line { constant: 0, ..line.clone() };
        (self.is_lower, self.base) == (other.is_lower, other.base) && shape(&self.line) == shape(&other.line)
    }

    /// Whether this one leaves less than a similar one.
    fn is_narrower(&self, other: &Self) -> bool {
        let [this, other] = [self, other].map(|limit| limit.line.constant as i64 - limit.plus);
        if self.is_lower { this < other } else { this > other }
    }
}

/// What a value is in the middle of a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fact {
    /// Always true, or always false.
    Flag(bool),
    /// The same as this value.
    Same(ValueID),
}

/// Goes through what a loop does and finds its middle. Lines and facts are only right for a value
/// if all limits hold that were noted on the way.
pub(super) struct MiddleFinder<'a> {
    pub(super) values: &'a Values,
    pub(super) around: &'a Loop<'a>,
    pub(super) middle: Middle,
    /// Whether something need not be compared in the middle.
    is_worth_it: bool,
    /// Values that may still be looked at for the current index or condition.
    left: u32,
}

impl<'a> MiddleFinder<'a> {
    /// Values that an index or a condition is made of at most. Whatever is used twice is looked at
    /// twice, so that a long chain would never come to an end.
    const VALUES: u32 = 64;
    /// Limits that are computed for one loop at most.
    const LIMITS: usize = 48;
    /// Comparisons with a smaller number are taken for a question about the start.
    const START: u64 = 64;

    pub(super) fn new(values: &'a Values, around: &'a Loop<'a>) -> Self {
        Self { values, around, middle: Middle::default(), is_worth_it: false, left: Self::VALUES }
    }

    /// The middle of a loop, if there is something to gain.
    pub(super) fn find(values: &'a Values, around: &'a Loop<'a>) -> Option<Middle> {
        let mut finder = Self::new(values, around);
        finder.block(around.body);
        (finder.is_worth_it && finder.middle.limits.len() <= Self::LIMITS).then_some(finder.middle)
    }

    /// Counts a value. `None` if there were too many.
    pub(super) fn count(&mut self) -> Option<()> {
        self.left = self.left.checked_sub(1)?;
        Some(())
    }

    fn block(&mut self, block: &Block) {
        for statement in block {
            match statement {
                Statement::Let(_, Op::Load(address)) | Statement::Store { address, .. } => self.address(address),
                Statement::If { condition, then, otherwise } => {
                    let fact = if [then, otherwise].into_iter().any(Self::is_worth_asking) {
                        self.left = Self::VALUES;
                        self.fact(*condition)
                    } else {
                        None
                    };
                    if fact != Some(Fact::Flag(false)) {
                        self.block(then);
                    }
                    if fact != Some(Fact::Flag(true)) {
                        self.block(otherwise);
                    }
                }
                _ => statement.blocks().into_iter().flatten().for_each(|block| self.block(block)),
            }
        }
    }

    /// Whether it helps to know that a branch is never taken.
    fn is_worth_asking(branch: &Block) -> bool {
        let is_slow = |s: &Statement| {
            matches!(
                s,
                Statement::Let(_, Op::Load(_))
                    | Statement::Store { .. }
                    | Statement::For { .. }
                    | Statement::While { .. }
            )
        };
        branch.iter().any(|s| s.contains(&is_slow))
    }

    fn address(&mut self, address: &Address) {
        let index = Index::of(address);
        if self.middle.indices.contains_key(&index) {
            return;
        }
        // An index that is of no use must not make the middle smaller.
        let (limits, facts) = (self.middle.limits.len(), self.middle.facts.clone());
        self.left = Self::VALUES;
        let line = self.line(index.value).filter(|line| self.is_usable(line, index.bound));
        let Some(line) = line else {
            self.middle.limits.truncate(limits);
            self.middle.facts = facts;
            return;
        };
        self.limit(Limit { line: line.clone(), is_lower: true, base: None, plus: 0 });
        let plus = if index.bound.is_some() { 0 } else { 1 << 32 };
        self.limit(Limit { line: line.clone(), is_lower: false, base: index.bound, plus });
        self.is_worth_it |= index.bound.is_some();
        self.middle.indices.insert(index, line);
    }

    /// Whether everything that an index depends on is there before the loop, and its steps are
    /// small enough.
    fn is_usable(&self, line: &Line, bound: Option<ValueID>) -> bool {
        let is_outside = |id: ValueID| self.around.is_outside(self.values, id);
        line.terms.iter().all(|term| is_outside(term.value))
            && (line.step as i64).abs() <= Divider::MOST_STEP
            && (0..=Divider::MOST_STEP).contains(&(line.lane as i64))
            && bound.is_none_or(is_outside)
    }

    /// Notes a limit. Of similar ones the narrowest is enough.
    pub(super) fn limit(&mut self, limit: Limit) {
        match self.middle.limits.iter_mut().find(|known| known.is_similar(&limit)) {
            Some(known) if limit.is_narrower(known) => *known = limit,
            Some(_) => {}
            None => self.middle.limits.push(limit),
        }
    }

    /// Notes that the numbers of a line are those of its type: that it does not wrap.
    pub(super) fn stay_in_type(&mut self, line: &Line, scalar: Scalar) {
        let (least, end) = if scalar == Scalar::I32 { (i32::MIN as i64, 1 << 31) } else { (0, 1 << 32) };
        self.limit(Limit { line: line.clone(), is_lower: true, base: None, plus: least });
        self.limit(Limit { line: line.clone(), is_lower: false, base: None, plus: end });
    }

    /// What a condition is in the middle, if it can be told: the middle ends where it changes.
    pub(super) fn fact(&mut self, id: ValueID) -> Option<Fact> {
        if let Some(fact) = self.middle.facts.get(&id) {
            return Some(*fact);
        }
        self.count()?;
        if self.values.scalar(id) != Scalar::Bool || self.around.is_fixed(self.values, id) {
            return None;
        }
        let fact = match self.values.definition(id)? {
            Op::Compare(op, a, b) => Fact::Flag(self.compare(op, a, b)?),
            Op::Unary(UnaryOp::Not, a) => match self.fact(a)? {
                Fact::Flag(flag) => Fact::Flag(!flag),
                Fact::Same(_) => return None,
            },
            Op::Binary(op @ (BinaryOp::And | BinaryOp::Or), a, b) => {
                // What decides nothing: `true` for `And`, `false` for `Or`.
                let neutral = op == BinaryOp::And;
                match [a, b].map(|id| self.fact(id)) {
                    [Some(Fact::Flag(flag)), _] | [_, Some(Fact::Flag(flag))] if flag != neutral => Fact::Flag(flag),
                    [Some(Fact::Flag(_)), Some(Fact::Flag(_))] => Fact::Flag(neutral),
                    [Some(Fact::Flag(_)), _] => Fact::Same(b),
                    [_, Some(Fact::Flag(_))] => Fact::Same(a),
                    _ => return None,
                }
            }
            _ => return None,
        };
        self.is_worth_it |= matches!(fact, Fact::Flag(_));
        self.middle.facts.insert(id, fact);
        Some(fact)
    }

    /// Whether a comparison holds in the middle.
    fn compare(&mut self, op: CompareOp, a: ValueID, b: ValueID) -> Option<bool> {
        let scalar = self.values.scalar(a);
        if !scalar.is_integer32() {
            return None;
        }
        if let [Some(a), Some(b)] = [a, b].map(|id| self.line(id)?.number()) {
            let [a, b] = [a, b].map(|n| Constant::integer(scalar, n as i128));
            return a.compare(op, b);
        }
        let (line, fixed) = self.line_and_fixed(a, b)?;
        let op = if fixed == b { op } else { op.swapped() };
        let is_start = self.values.constant_of(fixed).is_some_and(|fixed| fixed.bits < Self::START);
        // Whether the comparison holds in the middle, and the limit for that. Where there is a
        // choice, a small number is taken for the start of the loop and others for its end.
        let (holds, is_lower, plus) = match op {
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
        self.stay_in_type(&line, scalar);
        self.limit(Limit { line, is_lower, base: Some(fixed), plus });
        Some(holds)
    }
}
