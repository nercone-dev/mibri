//! Between which numbers a float is.

use super::Uses;
use crate::ir::*;
use std::collections::HashMap;

/// The least and the largest number that a float can be, which is never a NaN then.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub least: f64,
    pub most: f64,
}

impl Range {
    /// More than the rounding of an operation can add, compared with the result.
    const ROUNDING: f64 = 1e-6;

    /// The range of numbers between two results that were computed and rounded. `None` if one of them
    /// is not finite, as what is computed next could be a NaN then.
    fn around(numbers: &[f64]) -> Option<Self> {
        let least = numbers.iter().copied().fold(f64::INFINITY, f64::min);
        let most = numbers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let is_small = numbers.iter().all(|number| number.abs() < 1e30);
        let more = least.abs().max(most.abs()) * Self::ROUNDING;
        is_small.then_some(Self { least: least - more, most: most + more })
    }

    fn is_finite(self) -> bool {
        self.least.is_finite() && self.most.is_finite()
    }

    /// The numbers after each was rounded to the nearest half. `None` if one may become infinite.
    fn rounded_to_half(self) -> Option<Self> {
        let round = |number: f64, away: f64| number + away * (number.abs() * 1e-3 + 1e-6);
        let range = Self { least: round(self.least, -1.0), most: round(self.most, 1.0) };
        (range.least > -65000.0 && range.most < 65000.0).then_some(range)
    }

    /// Both ends after a function that never falls.
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Self { least: f(self.least), most: f(self.most) }
    }

    /// Whether the numbers become one of an integer of this type if their fraction is cut off.
    pub fn fits(self, scalar: Scalar) -> bool {
        let bits = scalar.bits() as i32;
        let (least, end) =
            if scalar.is_signed() { (-(2f64.powi(bits - 1)), 2f64.powi(bits - 1)) } else { (0.0, 2f64.powi(bits)) };
        self.least > least - 1.0 && self.most < end
    }
}

impl Uses<'_> {
    /// Between which numbers an `F32` or `F16` is, if that follows from how it is computed.
    pub fn range(&self, value: ValueID) -> Option<Range> {
        let find = || {
            // (Each is computed once, from those before it: a value may be used many times.)
            let mut known = HashMap::new();
            Statement::walk(&self.kernel().body, &mut |statement| {
                if let Statement::Let(id, op) = statement
                    && matches!(self.scalar(*id), Scalar::F32 | Scalar::F16)
                    && let Some(range) = self.range_of(self.scalar(*id), op, &known)
                {
                    known.insert(*id, range);
                }
            });
            known
        };
        self.ranges.get_or_init(find).get(&value).copied()
    }

    /// Whether a float becomes a number of an integer type if its fraction is cut off, so that nobody
    /// has to ask whether it is one of the type.
    pub fn fits(&self, value: ValueID, to: Scalar) -> bool {
        let range = self.range(value).filter(|range| range.is_finite());
        let range = if self.scalar(value) == Scalar::F16 { range.and_then(Range::rounded_to_half) } else { range };
        range.is_some_and(|range| range.fits(to))
    }

    fn range_of(&self, scalar: Scalar, op: &Op, known: &HashMap<ValueID, Range>) -> Option<Range> {
        let of = |id: &ValueID| known.get(id).copied();
        let finite = |id: &ValueID| of(id).filter(|range| range.is_finite());
        let products = |a: Range, b: Range| [a.least * b.least, a.least * b.most, a.most * b.least, a.most * b.most];
        match op {
            Op::Constant(constant) => {
                let number = constant.as_f64().filter(|number| !number.is_nan())?;
                Some(Range { least: number, most: number })
            }
            Op::Cast(a) => self.range_of_cast(*a, scalar, known),
            Op::Unary(op, a) => match op {
                UnaryOp::Floor => of(a).map(|a| a.map(f64::floor)),
                UnaryOp::Ceil => of(a).map(|a| a.map(f64::ceil)),
                UnaryOp::Round => of(a).map(|a| a.map(f64::round_ties_even)),
                UnaryOp::Trunc => of(a).map(|a| a.map(f64::trunc)),
                UnaryOp::Neg => of(a).map(|a| Range { least: -a.most, most: -a.least }),
                UnaryOp::Abs => of(a).map(|a| {
                    let least = if a.least <= 0.0 && a.most >= 0.0 { 0.0 } else { a.least.abs().min(a.most.abs()) };
                    Range { least, most: a.least.abs().max(a.most.abs()) }
                }),
                UnaryOp::Sqrt => {
                    let a = finite(a).filter(|a| a.least >= 0.0)?;
                    Range::around(&[a.least.sqrt(), a.most.sqrt()])
                }
                _ => None,
            },
            // (A NaN loses.)
            Op::Binary(op @ (BinaryOp::Min | BinaryOp::Max), a, b) => {
                let (a, b) = (of(a), of(b));
                a.or(b)?;
                let any = Range { least: f64::NEG_INFINITY, most: f64::INFINITY };
                let is_known = [a, b].map(|range| range.is_some());
                let [a, b] = [a, b].map(|range| range.unwrap_or(any));
                let mut range = if *op == BinaryOp::Min {
                    Range { least: a.least.min(b.least), most: a.most.min(b.most) }
                } else {
                    Range { least: a.least.max(b.least), most: a.most.max(b.most) }
                };
                // In place of a NaN there is the other one.
                for other in [(is_known[0], b), (is_known[1], a)].into_iter().filter(|(is_known, _)| !is_known) {
                    range = Range { least: range.least.min(other.1.least), most: range.most.max(other.1.most) };
                }
                Some(range)
            }
            Op::Binary(BinaryOp::Add, a, b) => {
                let (a, b) = (finite(a)?, finite(b)?);
                Range::around(&[a.least + b.least, a.most + b.most])
            }
            Op::Binary(BinaryOp::Sub, a, b) => {
                let (a, b) = (finite(a)?, finite(b)?);
                Range::around(&[a.least - b.most, a.most - b.least])
            }
            Op::Binary(BinaryOp::Mul, a, b) => Range::around(&products(finite(a)?, finite(b)?)),
            Op::Fma(a, b, c) => {
                let (products, c) = (products(finite(a)?, finite(b)?), finite(c)?);
                let sums = products.into_iter().flat_map(|product| [product + c.least, product + c.most]);
                Range::around(&sums.collect::<Vec<_>>())
            }
            Op::Select(_, a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                Some(Range { least: a.least.min(b.least), most: a.most.max(b.most) })
            }
            _ => None,
        }
    }

    fn range_of_cast(&self, a: ValueID, to: Scalar, known: &HashMap<ValueID, Range>) -> Option<Range> {
        let from = self.scalar(a);
        let has_halves = from == Scalar::F16 || to == Scalar::F16;
        let round = |range: Range| if has_halves { range.rounded_to_half() } else { Some(range) };
        if from.is_float() {
            let range = known.get(&a).copied().filter(|range| range.is_finite())?;
            return round(Range::around(&[range.least, range.most])?);
        }
        let bits = from.bits() as i32;
        let range = match from {
            Scalar::Bool => Range { least: 0.0, most: 1.0 },
            _ if from.is_signed() => Range { least: -(2f64.powi(bits - 1)), most: 2f64.powi(bits - 1) },
            Scalar::U32 if self.is_below_sign(a, 4) => Range { least: 0.0, most: 2f64.powi(31) },
            _ => Range { least: 0.0, most: 2f64.powi(bits) },
        };
        round(range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::processor::Processor;
    use crate::kernel::{Expr, Global, Language, Variable, View};

    /// The range of what a function makes of a number that nobody knows.
    fn range(f: impl Fn(Expr<f32>) -> Expr<f32>) -> Option<Range> {
        let target = Processor::of_host().target(Processor::LANES, true);
        let body = || {
            let out = View::<f32>::parameter(Access::ReadWrite);
            let i = Global::id().x();
            out.at(i).set(f(out.at(i).get()));
        };
        let kernel = Builder::build("range", Stage::Compute, [64, 1, 1], &target, body).unwrap();
        let mut stored = None;
        Statement::walk(&kernel.body, &mut |statement| {
            if let Statement::Store { value, .. } = statement {
                stored = Some(*value);
            }
        });
        Uses::of(&kernel).range(stored.unwrap())
    }

    #[test]
    fn what_is_not_known_has_no_range() {
        assert_eq!(range(|x| x), None);
        assert_eq!(range(|x| x + 1.0), None);
        assert_eq!(range(|x| x.min(1.0) * 2.0), None, "it may be infinite, and a NaN next");
    }

    #[test]
    fn a_nan_becomes_the_other_number() {
        let least = range(|x| x.max(3.0)).unwrap();
        assert_eq!((least.least, least.most), (3.0, f64::INFINITY));
        // The smaller one of a NaN and 9 is 9, whatever is known of others.
        let most = range(|x| x.min(9.0)).unwrap();
        assert_eq!((most.least, most.most), (f64::NEG_INFINITY, 9.0));
    }

    #[test]
    fn arithmetic_moves_the_ends() {
        let color = range(|x| x.max(0.0).min(1.0) * 255.0 + 0.5).unwrap();
        assert!(color.least <= 0.5 && color.least > 0.499 && color.most >= 255.5 && color.most < 255.501);
        assert!(color.fits(Scalar::U8) && !color.fits(Scalar::I8));
        let turned = range(|x| Language::precise(|| -(x.clamp(-2.0, 1.0)) * -3.0)).unwrap();
        assert!(turned.least <= -6.0 && turned.most >= 3.0 && turned.most < 3.1);
        assert!(!turned.fits(Scalar::U32) && turned.fits(Scalar::I8));
    }

    #[test]
    fn the_ends_of_types_are_no_part_of_them() {
        let range = |least: f64, most: f64| Range { least, most };
        assert!(range(-0.5, 255.99).fits(Scalar::U8));
        assert!(!range(0.0, 256.0).fits(Scalar::U8));
        assert!(!range(-1.0, 1.0).fits(Scalar::U8));
        assert!(!range(0.0, 2147483648.0).fits(Scalar::I32));
        assert!(!range(-2147483649.0, 0.0).fits(Scalar::I32));
    }
}
