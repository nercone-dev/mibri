//! Values, simplified while they are made.

use super::Builder;
use crate::ir::*;

impl Builder {
    pub fn constant(&mut self, constant: Constant) -> ValueID {
        self.emit(constant.scalar, Op::Constant(constant))
    }

    pub fn u32(&mut self, value: u32) -> ValueID {
        self.constant(Constant::u32(value))
    }

    pub fn unary(&mut self, op: UnaryOp, a: ValueID) -> ValueID {
        if !op.accepts(self.scalar(a)) {
            self.error(format!("{op:?} means nothing for {:?}", self.scalar(a)));
            return a;
        }
        if let Some(result) = self.constant_of(a).and_then(|a| a.unary(op)) {
            return self.constant(result);
        }
        if self.kernel.stage == Stage::Compute
            && let UnaryOp::DerivativeX | UnaryOp::DerivativeY = op
        {
            return self.lane_derivative(a, if op == UnaryOp::DerivativeX { 1 } else { 2 });
        }
        if let UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros | UnaryOp::ReverseBits = op {
            return self.bit_operation(op, a);
        }
        self.emit(self.scalar(a), Op::Unary(op, a))
    }

    /// Bit operations of every width, made of those on `U32`, which is all
    /// that targets have to offer.
    fn bit_operation(&mut self, op: UnaryOp, a: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        let unsigned = match scalar.size() {
            1 => Scalar::U8,
            2 => Scalar::U16,
            4 => Scalar::U32,
            _ => return self.wide_bit_operation(op, a),
        };
        let raw = self.bitcast(a, unsigned);
        let raw = self.cast(raw, Scalar::U32);
        let result = self.emit(Scalar::U32, Op::Unary(op, raw));
        let missing = self.u32(32 - scalar.bits());
        let width = self.u32(scalar.bits());
        let result = match op {
            UnaryOp::LeadingZeros => self.binary(BinaryOp::Sub, result, missing),
            UnaryOp::TrailingZeros => self.binary(BinaryOp::Min, result, width),
            UnaryOp::ReverseBits if scalar.size() < 4 => self.binary(BinaryOp::Shr, result, missing),
            _ => result,
        };
        if scalar == Scalar::I32 { self.bitcast(result, scalar) } else { self.cast(result, scalar) }
    }

    /// The same for 64 bits, of which each half is looked at by itself.
    fn wide_bit_operation(&mut self, op: UnaryOp, a: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        let (low, high) = self.halves(a);
        let (l, h) = (self.emit(Scalar::U32, Op::Unary(op, low)), self.emit(Scalar::U32, Op::Unary(op, high)));
        let (zero, width) = (self.u32(0), self.u32(32));
        let result = match op {
            UnaryOp::CountOnes => self.binary(BinaryOp::Add, l, h),
            UnaryOp::ReverseBits => {
                let whole = self.join(h, l);
                return self.bitcast(whole, scalar);
            }
            _ => {
                let (first, second, tested) = if op == UnaryOp::LeadingZeros { (h, l, high) } else { (l, h, low) };
                let empty = self.compare(CompareOp::Eq, tested, zero);
                let beyond = self.binary(BinaryOp::Add, second, width);
                self.select(empty, beyond, first)
            }
        };
        self.cast(result, scalar)
    }

    /// The low and high halves of a 64-bit value, as `U32`.
    pub(super) fn halves(&mut self, a: ValueID) -> (ValueID, ValueID) {
        let whole = self.bitcast(a, Scalar::U64);
        let shift = self.constant(Constant::integer(Scalar::U64, 32));
        let high = self.binary(BinaryOp::Shr, whole, shift);
        (self.cast(whole, Scalar::U32), self.cast(high, Scalar::U32))
    }

    /// The 64 bits, as `U64`, that have these halves.
    pub(super) fn join(&mut self, low: ValueID, high: ValueID) -> ValueID {
        let shift = self.constant(Constant::integer(Scalar::U64, 32));
        let (low, high) = (self.cast(low, Scalar::U64), self.cast(high, Scalar::U64));
        let high = self.binary(BinaryOp::Shl, high, shift);
        self.binary(BinaryOp::Or, low, high)
    }

    pub fn binary(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        if !op.accepts(scalar) {
            self.error(format!("{op:?} means nothing for {scalar:?}"));
            return a;
        }
        if let (Some(x), Some(y)) = (self.constant_of(a), self.constant_of(b))
            && let Some(result) = x.binary(op, y)
        {
            return self.constant(result);
        }
        if let Some(operand) = self.operand_as_result(op, a, b) {
            return operand;
        }
        match op {
            BinaryOp::Shl | BinaryOp::Shr => {
                let mask = self.constant(Constant::integer(scalar, scalar.bits() as i128 - 1));
                let amount = self.binary(BinaryOp::And, b, mask);
                return self.emit(scalar, Op::Binary(op, a, amount));
            }
            BinaryOp::Div | BinaryOp::Rem if scalar.is_integer() => return self.divide(op, a, b),
            BinaryOp::Add | BinaryOp::Sub if scalar.is_float() && self.target.fma && !self.precise => {
                if let Some(result) = self.contract(op, a, b) {
                    return result;
                }
            }
            _ => {}
        }
        let result = self.emit(scalar, Op::Binary(op, a, b));
        if self.precise && scalar.is_float() {
            // Not even a sum outside of the precise part fuses with it.
            self.definitions[result.0 as usize] = None;
        }
        result
    }

    /// The operand that is the result whatever the other one is, as `x` in `x * 1`.
    fn operand_as_result(&self, op: BinaryOp, a: ValueID, b: ValueID) -> Option<ValueID> {
        let scalar = self.scalar(a);
        let (x, y) = (self.constant_of(a), self.constant_of(b));
        if scalar == Scalar::Bool && matches!(op, BinaryOp::And | BinaryOp::Or) {
            let (constant, constant_value, other) = match (x, y) {
                (Some(x), _) => (x, a, b),
                (_, Some(y)) => (y, b, a),
                _ => return None,
            };
            let keeps_other = (constant.bits == 1) == (op == BinaryOp::And);
            return Some(if keeps_other { other } else { constant_value });
        }
        let integer = scalar.is_integer();
        let is = |c: Option<Constant>, v: i32| c.is_some_and(|c| c.is(v));
        match op {
            BinaryOp::Add if integer && is(y, 0) => Some(a),
            BinaryOp::Add if integer && is(x, 0) => Some(b),
            BinaryOp::Sub if is(y, 0) => Some(a),
            BinaryOp::Mul if is(y, 1) => Some(a),
            BinaryOp::Mul if is(x, 1) => Some(b),
            BinaryOp::Mul | BinaryOp::And if integer && is(y, 0) => Some(b),
            BinaryOp::Mul | BinaryOp::And if integer && is(x, 0) => Some(a),
            BinaryOp::Div if is(y, 1) => Some(a),
            // (Division by zero gives zero, too.)
            BinaryOp::Div | BinaryOp::Rem if integer && is(x, 0) => Some(a),
            BinaryOp::Or | BinaryOp::Xor | BinaryOp::Shl | BinaryOp::Shr if integer && is(y, 0) => Some(a),
            _ => None,
        }
    }

    /// Turns a sum with a product into a fused multiply-add.
    fn contract(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> Option<ValueID> {
        let subtract = op == BinaryOp::Sub;
        if let Some(Op::Binary(BinaryOp::Mul, x, y)) = self.definition(a) {
            let b = if subtract { self.unary(UnaryOp::Neg, b) } else { b };
            return Some(self.emit(self.scalar(a), Op::Fma(x, y, b)));
        }
        if let Some(Op::Binary(BinaryOp::Mul, x, y)) = self.definition(b) {
            let x = if subtract { self.unary(UnaryOp::Neg, x) } else { x };
            return Some(self.emit(self.scalar(a), Op::Fma(x, y, a)));
        }
        None
    }

    /// Integer division without undefined cases: a division by zero gives zero
    /// (and so does its remainder), the minimum divided by -1 wraps.
    fn divide(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        let number = |value: i128| Constant::integer(scalar, value);
        if let Some(divisor) = self.constant_of(b).and_then(|c| c.as_integer()) {
            return self.divide_by_constant(op, a, b, divisor);
        }
        let zero = self.constant(number(0));
        let one = self.constant(number(1));
        let by_zero = self.compare(CompareOp::Eq, b, zero);
        let mut undefined = by_zero;
        let mut negated = None;
        if scalar.is_signed() {
            // x / -1 is the wrapping negation, whatever x is.
            let minus_one = self.constant(number(-1));
            let by_minus_one = self.compare(CompareOp::Eq, b, minus_one);
            undefined = self.binary(BinaryOp::Or, by_zero, by_minus_one);
            let value = if op == BinaryOp::Div { self.unary(UnaryOp::Neg, a) } else { zero };
            negated = Some((by_minus_one, value));
        }
        let divisor = self.select(undefined, one, b);
        let mut result = self.emit(scalar, Op::Binary(op, a, divisor));
        if let Some((condition, value)) = negated {
            result = self.select(condition, value, result);
        }
        self.select(by_zero, zero, result)
    }

    /// The same where `b` is the constant `divisor`.
    fn divide_by_constant(&mut self, op: BinaryOp, a: ValueID, b: ValueID, divisor: i128) -> ValueID {
        let scalar = self.scalar(a);
        let is_division = op == BinaryOp::Div;
        match divisor {
            0 => b,
            -1 if is_division => self.unary(UnaryOp::Neg, a),
            -1 => self.constant(Constant::integer(scalar, 0)),
            _ if !scalar.is_signed() && divisor.count_ones() == 1 => {
                let (op, operand) = if is_division {
                    (BinaryOp::Shr, divisor.trailing_zeros() as i128)
                } else {
                    (BinaryOp::And, divisor - 1)
                };
                let operand = self.constant(Constant::integer(scalar, operand));
                self.binary(op, a, operand)
            }
            _ => self.emit(scalar, Op::Binary(op, a, b)),
        }
    }

    pub fn compare(&mut self, op: CompareOp, a: ValueID, b: ValueID) -> ValueID {
        if let (Some(x), Some(y)) = (self.constant_of(a), self.constant_of(b))
            && let Some(result) = x.compare(op, y)
        {
            return self.constant(Constant::bool(result));
        }
        // No target can tell which of two `bool`s is less.
        let ordered = match op {
            _ if self.scalar(a) != Scalar::Bool => None,
            CompareOp::Lt => Some((a, BinaryOp::And, b)),
            CompareOp::Le => Some((a, BinaryOp::Or, b)),
            CompareOp::Gt => Some((b, BinaryOp::And, a)),
            CompareOp::Ge => Some((b, BinaryOp::Or, a)),
            CompareOp::Eq | CompareOp::Ne => None,
        };
        if let Some((less, both, more)) = ordered {
            let is_false = self.unary(UnaryOp::Not, less);
            return self.binary(both, is_false, more);
        }
        self.emit(Scalar::Bool, Op::Compare(op, a, b))
    }

    pub fn select(&mut self, condition: ValueID, yes: ValueID, no: ValueID) -> ValueID {
        if yes == no {
            return yes;
        }
        match self.constant_of(condition) {
            Some(c) if c.bits == 1 => yes,
            Some(_) => no,
            None => self.emit(self.scalar(yes), Op::Select(condition, yes, no)),
        }
    }

    /// `f64` to `f16` by way of `f32`, which must keep in its last bit that
    /// something was lost: otherwise the second rounding could go wrong.
    fn narrow(&mut self, a: ValueID) -> ValueID {
        let near = self.emit(Scalar::F32, Op::Cast(a));
        let back = self.emit(Scalar::F64, Op::Cast(near));
        let (size, whole) = (self.unary(UnaryOp::Abs, back), self.unary(UnaryOp::Abs, a));
        let bits = self.bitcast(near, Scalar::U32);
        let one = self.u32(1);
        let below = self.binary(BinaryOp::Sub, bits, one);
        let too_large = self.compare(CompareOp::Gt, size, whole);
        let too_small = self.compare(CompareOp::Lt, size, whole);
        let toward_zero = self.select(too_large, below, bits);
        let odd = self.binary(BinaryOp::Or, toward_zero, one);
        let lost = self.binary(BinaryOp::Or, too_large, too_small);
        let bits = self.select(lost, odd, bits);
        let single = self.bitcast(bits, Scalar::F32);
        self.emit(Scalar::F16, Op::Cast(single))
    }

    pub fn cast(&mut self, a: ValueID, to: Scalar) -> ValueID {
        if self.scalar(a) == to {
            return a;
        }
        if let Some(result) = self.constant_of(a).and_then(|a| a.cast(to)) {
            return self.constant(result);
        }
        match (self.scalar(a), to, self.target.halves) {
            (Scalar::F64, Scalar::F16, HalfCast::Direct) => self.emit(to, Op::Cast(a)),
            (Scalar::F64, Scalar::F16, HalfCast::Limited) => {
                // Beyond 65520 all are infinite.
                let (low, high) = (Constant::float(Scalar::F64, -1.0e5), Constant::float(Scalar::F64, 1.0e5));
                let (low, high) = (self.constant(low), self.constant(high));
                let above = self.compare(CompareOp::Gt, a, high);
                let a = self.select(above, high, a);
                let below = self.compare(CompareOp::Lt, a, low);
                let a = self.select(below, low, a);
                self.emit(to, Op::Cast(a))
            }
            (Scalar::F64, Scalar::F16, _) => self.narrow(a),
            // Few targets know how to go all the way at once. What a half can
            // hold fits into an `f32` as it is.
            (Scalar::I64 | Scalar::U64, Scalar::F16, _) => {
                let single = self.emit(Scalar::F32, Op::Cast(a));
                self.emit(to, Op::Cast(single))
            }
            _ => self.emit(to, Op::Cast(a)),
        }
    }

    pub fn bitcast(&mut self, a: ValueID, to: Scalar) -> ValueID {
        if self.scalar(a) == to {
            return a;
        }
        if let Some(constant) = self.constant_of(a) {
            return self.constant(constant.bitcast(to));
        }
        self.emit(to, Op::Bitcast(a))
    }
}
