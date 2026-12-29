//! The least and the largest number that a value has in a nest of loops.

use super::Values;
use super::nest::Nest;
use crate::ir::*;
use std::collections::HashMap;

/// Values of 64 bits that do not wrap.
#[derive(Clone, Copy)]
pub(super) struct Span {
    least: ValueID,
    most: ValueID,
}

/// Computes spans before a nest.
pub(super) struct Spans<'a> {
    values: &'a mut Values,
    nest: &'a Nest<'a>,
    known: HashMap<ValueID, Span>,
    /// Whether all is true that the spans depend on, as far as they were computed.
    holds: ValueID,
    out: &'a mut Block,
}

impl<'a> Spans<'a> {
    /// Computes whether all indices of a nest are inside of their buffers.
    pub(super) fn are_inside(values: &'a mut Values, nest: &'a Nest<'a>, out: &'a mut Block) -> Option<ValueID> {
        let holds = values.bool(out, true);
        let mut spans = Self { values, nest, known: HashMap::new(), holds, out };
        for index in &nest.indices {
            let Span { least, most } = spans.span(index.value)?;
            let end = match index.bound {
                Some(bound) => {
                    let bound = spans.values.before(spans.out, bound);
                    spans.values.cast(spans.out, bound, Scalar::I64)
                }
                None => spans.number(1 << 32),
            };
            let zero = spans.number(0);
            spans.require(CompareOp::Ge, least, zero);
            spans.require(CompareOp::Lt, most, end);
        }
        Some(spans.holds)
    }

    fn number(&mut self, value: i64) -> ValueID {
        self.values.integer(self.out, Scalar::I64, value)
    }

    fn binary(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        self.values.binary(self.out, op, a, b)
    }

    fn require(&mut self, op: CompareOp, a: ValueID, b: ValueID) {
        let is_true = self.values.compare(self.out, op, a, b);
        self.holds = self.binary(BinaryOp::And, self.holds, is_true);
    }

    /// Requires that all numbers of a span are at least `least` and at most `most`.
    fn require_within(&mut self, span: Span, least: i64, most: i64) {
        let [least, most] = [least, most].map(|n| self.number(n));
        self.require(CompareOp::Ge, span.least, least);
        self.require(CompareOp::Le, span.most, most);
    }

    /// Computes the span of a value that [has one](Nest).
    fn span(&mut self, id: ValueID) -> Option<Span> {
        if let Some(span) = self.known.get(&id) {
            return Some(*span);
        }
        let span = if self.nest.outermost.is_fixed(self.values, id) {
            // (A number below zero has the same 32 bits as a large one without a sign.)
            let id = self.values.before(self.out, id);
            let number = self.values.sign_extend(self.out, id);
            Span { least: number, most: number }
        } else if let Some(ends) = self.nest.range(id) {
            self.span_of_loop(self.values.scalar(id), ends)?
        } else {
            match self.values.definition(id)? {
                Op::Binary(BinaryOp::Add, a, b) => {
                    let (a, b) = (self.span(a)?, self.span(b)?);
                    let least = self.binary(BinaryOp::Add, a.least, b.least);
                    Span { least, most: self.binary(BinaryOp::Add, a.most, b.most) }
                }
                Op::Binary(BinaryOp::Sub, a, b) => {
                    let (a, b) = (self.span(a)?, self.span(b)?);
                    let least = self.binary(BinaryOp::Sub, a.least, b.most);
                    Span { least, most: self.binary(BinaryOp::Sub, a.most, b.least) }
                }
                Op::Binary(BinaryOp::Mul, a, b) => {
                    let (a, b) = (self.span(a)?, self.span(b)?);
                    self.product(a, b)
                }
                Op::Binary(BinaryOp::Shl, a, by) => {
                    let a = self.span(a)?;
                    let by = self.values.constant_of(by)?.bits as u32;
                    let factor = self.number(1i64.wrapping_shl(by & 31));
                    self.product(a, Span { least: factor, most: factor })
                }
                Op::Cast(a) | Op::Bitcast(a) => self.span(a)?,
                _ => return None,
            }
        };
        self.known.insert(id, span);
        Some(span)
    }

    /// The span of the number of a loop.
    fn span_of_loop(&mut self, scalar: Scalar, [start, end]: [ValueID; 2]) -> Option<Span> {
        let (start, end) = (self.span(start)?, self.span(end)?);
        // The loop itself compares 32 bits, so its ends must not have wrapped. (Numbers
        // below 2^31 are the same with a sign and without.)
        let least = if scalar == Scalar::I32 { -(1 << 31) } else { 0 };
        self.require_within(start, least, (1 << 31) - 1);
        self.require_within(end, least, (1 << 31) - 1);
        // (A loop without a round has no index that matters.)
        let last = self.values.with(self.out, BinaryOp::Sub, end.most, 1);
        Some(Span { least: start.least, most: self.binary(BinaryOp::Max, last, start.least) })
    }

    /// The span of a product of numbers from zero on that are not too large, and neither is the
    /// product: sums of a few such numbers are far from 2^63.
    fn product(&mut self, a: Span, b: Span) -> Span {
        self.require_within(a, 0, 1 << 31);
        self.require_within(b, 0, 1 << 31);
        let least = self.binary(BinaryOp::Mul, a.least, b.least);
        let product = Span { least, most: self.binary(BinaryOp::Mul, a.most, b.most) };
        self.require_within(product, 0, 1 << 32);
        product
    }
}
