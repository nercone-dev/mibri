//! Values, simplified while they are made.

use super::super::*;
use super::Builder;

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
        let result = if scalar.size() == 8 {
            let (low, high) = self.halves(a);
            let (l, h) = (self.emit(Scalar::U32, Op::Unary(op, low)), self.emit(Scalar::U32, Op::Unary(op, high)));
            let (zero, width) = (self.u32(0), self.u32(32));
            match op {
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
            }
        } else {
            let unsigned = match scalar.size() {
                1 => Scalar::U8,
                2 => Scalar::U16,
                _ => Scalar::U32,
            };
            let raw = self.bitcast(a, unsigned);
            let raw = self.cast(raw, Scalar::U32);
            let result = self.emit(Scalar::U32, Op::Unary(op, raw));
            let missing = self.u32(32 - scalar.bits());
            let width = self.u32(scalar.bits());
            match op {
                UnaryOp::LeadingZeros => self.binary(BinaryOp::Sub, result, missing),
                UnaryOp::TrailingZeros => self.binary(BinaryOp::Min, result, width),
                UnaryOp::ReverseBits if scalar.size() < 4 => self.binary(BinaryOp::Shr, result, missing),
                _ => result,
            }
        };
        if scalar == Scalar::I32 { self.bitcast(result, scalar) } else { self.cast(result, scalar) }
    }

    /// The low and high halves of a 64-bit value, as `U32`.
    fn halves(&mut self, a: ValueID) -> (ValueID, ValueID) {
        let whole = self.bitcast(a, Scalar::U64);
        let shift = self.constant(Constant::integer(Scalar::U64, 32));
        let high = self.binary(BinaryOp::Shr, whole, shift);
        (self.cast(whole, Scalar::U32), self.cast(high, Scalar::U32))
    }

    fn join(&mut self, low: ValueID, high: ValueID) -> ValueID {
        let shift = self.constant(Constant::integer(Scalar::U64, 32));
        let (low, high) = (self.cast(low, Scalar::U64), self.cast(high, Scalar::U64));
        let high = self.binary(BinaryOp::Shl, high, shift);
        self.binary(BinaryOp::Or, low, high)
    }

    /// The value of another lane. Targets move 32 bits at a time; other sizes
    /// are made of that.
    pub fn shuffle(&mut self, a: ValueID, lane: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        match scalar {
            Scalar::Bool => {
                let (one, zero) = (self.u32(1), self.u32(0));
                let word = self.select(a, one, zero);
                let moved = self.emit(Scalar::U32, Op::Shuffle(word, lane));
                self.compare(CompareOp::Ne, moved, zero)
            }
            _ if scalar.size() == 4 => self.emit(scalar, Op::Shuffle(a, lane)),
            _ if scalar.size() == 8 => {
                let (low, high) = self.halves(a);
                let low = self.emit(Scalar::U32, Op::Shuffle(low, lane));
                let high = self.emit(Scalar::U32, Op::Shuffle(high, lane));
                let whole = self.join(low, high);
                self.bitcast(whole, scalar)
            }
            _ => {
                let raw = if scalar == Scalar::F16 { self.bitcast(a, Scalar::U16) } else { a };
                let narrow = self.scalar(raw);
                let word = self.cast(raw, Scalar::U32);
                let moved = self.emit(Scalar::U32, Op::Shuffle(word, lane));
                let raw = self.cast(moved, narrow);
                self.bitcast(raw, scalar)
            }
        }
    }

    /// The derivative in a fragment shader that runs inside a compute kernel,
    /// where four lanes hold a square of pixels: bit 0 of the lane is x, bit 1
    /// is y.
    fn lane_derivative(&mut self, a: ValueID, bit: u32) -> ValueID {
        let scalar = self.scalar(a);
        if scalar == Scalar::F16 {
            // (Some targets keep more digits of a half than its neighbour sees.)
            let single = self.cast(a, Scalar::F32);
            let derivative = self.lane_derivative(single, bit);
            return self.cast(derivative, scalar);
        }
        let lane = self.emit(Scalar::U32, Op::Builtin(Builtin::Lane));
        let bit = self.u32(bit);
        let zero = self.u32(0);
        let neighbour = self.binary(BinaryOp::Xor, lane, bit);
        let other = self.shuffle(a, neighbour);
        let side = self.binary(BinaryOp::And, lane, bit);
        let first = self.compare(CompareOp::Eq, side, zero);
        // Not fused with a product: where both lanes have the same, the derivative is zero.
        let forward = self.emit(scalar, Op::Binary(BinaryOp::Sub, other, a));
        let backward = self.emit(scalar, Op::Binary(BinaryOp::Sub, a, other));
        self.select(first, forward, backward)
    }

    pub fn binary(&mut self, op: BinaryOp, a: ValueID, b: ValueID) -> ValueID {
        let scalar = self.scalar(a);
        if !op.accepts(scalar) {
            self.error(format!("{op:?} means nothing for {scalar:?}"));
            return a;
        }
        let (x, y) = (self.constant_of(a), self.constant_of(b));
        let integer = scalar.is_integer();
        if let (Some(x), Some(y)) = (x, y)
            && let Some(result) = x.binary(op, y)
        {
            return self.constant(result);
        }
        let is = |c: Option<Constant>, v: i32| c.is_some_and(|c| c.is(v));
        match op {
            BinaryOp::Add if integer && is(y, 0) => return a,
            BinaryOp::Add if integer && is(x, 0) => return b,
            BinaryOp::Sub if is(y, 0) => return a,
            BinaryOp::Mul if is(y, 1) => return a,
            BinaryOp::Mul if is(x, 1) => return b,
            BinaryOp::Mul | BinaryOp::And if integer && is(y, 0) => return b,
            BinaryOp::Mul | BinaryOp::And if integer && is(x, 0) => return a,
            BinaryOp::Div if is(y, 1) => return a,
            // (Division by zero gives zero, too.)
            BinaryOp::Div | BinaryOp::Rem if integer && is(x, 0) => return a,
            BinaryOp::Or | BinaryOp::Xor | BinaryOp::Shl | BinaryOp::Shr if integer && is(y, 0) => return a,
            BinaryOp::Shl | BinaryOp::Shr if integer => {
                let mask = self.constant(Constant::integer(scalar, scalar.bits() as i128 - 1));
                let amount = self.binary(BinaryOp::And, b, mask);
                return self.emit(scalar, Op::Binary(op, a, amount));
            }
            BinaryOp::Div | BinaryOp::Rem if integer => return self.divide(op, a, b),
            BinaryOp::And | BinaryOp::Or if scalar == Scalar::Bool => {
                for (constant, constant_value, other) in [(x, a, b), (y, b, a)] {
                    if let Some(constant) = constant {
                        let keeps_other = (constant.bits == 1) == (op == BinaryOp::And);
                        return if keeps_other { other } else { constant_value };
                    }
                }
            }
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
            if divisor == 0 {
                return b;
            }
            if divisor == -1 {
                return match op {
                    BinaryOp::Div => self.unary(UnaryOp::Neg, a),
                    _ => self.constant(number(0)),
                };
            }
            if !scalar.is_signed() && divisor.count_ones() == 1 {
                let (op, operand) = match op {
                    BinaryOp::Div => (BinaryOp::Shr, divisor.trailing_zeros() as i128),
                    _ => (BinaryOp::And, divisor - 1),
                };
                let operand = self.constant(number(operand));
                return self.binary(op, a, operand);
            }
            return self.emit(scalar, Op::Binary(op, a, b));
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

    /// The largest value a `U32` value can have, as far as it follows from how
    /// it is computed.
    pub fn maximum(&self, value: ValueID) -> u32 {
        self.maximum_within(value, 8)
    }

    fn maximum_within(&self, value: ValueID, depth: u32) -> u32 {
        if let Some(maximum) = self.limits.get(&value) {
            return *maximum;
        }
        if depth == 0 || self.scalar(value) != Scalar::U32 {
            return u32::MAX;
        }
        let of = |v: ValueID| self.maximum_within(v, depth - 1);
        match self.definition(value) {
            Some(Op::Constant(constant)) => constant.bits as u32,
            Some(Op::Builtin(Builtin::LocalID(axis))) => self.kernel.workgroup[axis as usize] - 1,
            Some(Op::Builtin(Builtin::Lane)) => self.target.subgroup_size.max(1) - 1,
            Some(Op::Binary(op, a, b)) => match op {
                BinaryOp::Add => of(a).saturating_add(of(b)),
                BinaryOp::Mul => of(a).saturating_mul(of(b)),
                BinaryOp::Min | BinaryOp::And => of(a).min(of(b)),
                BinaryOp::Max => of(a).max(of(b)),
                // Every bit up to the highest one of both.
                BinaryOp::Or | BinaryOp::Xor => u32::MAX.checked_shr(of(a).max(of(b)).leading_zeros()).unwrap_or(0),
                BinaryOp::Shr | BinaryOp::Div => match self.constant_of(b) {
                    Some(c) if op == BinaryOp::Shr => of(a).wrapping_shr(c.bits as u32),
                    Some(c) => of(a).checked_div(c.bits as u32).unwrap_or(0),
                    None => of(a),
                },
                BinaryOp::Rem => of(a).min(of(b).max(1) - 1),
                BinaryOp::Shl => match self.constant_of(b) {
                    Some(c) => of(a).saturating_mul(1 << (c.bits as u32 & 31)),
                    None => u32::MAX,
                },
                _ => u32::MAX,
            },
            Some(Op::Select(_, a, b)) => of(a).max(of(b)),
            Some(Op::Cast(a)) => match self.scalar(a) {
                Scalar::Bool => 1,
                Scalar::U8 => u8::MAX.into(),
                Scalar::U16 => u16::MAX.into(),
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// Notes that `value` never exceeds `maximum`.
    pub fn limit(&mut self, value: ValueID, maximum: u32) {
        self.limits.insert(value, maximum);
    }

    /// The position of the workgroup in the whole dispatch.
    pub fn group_id(&mut self, axis: u8) -> ValueID {
        let id = self.emit(Scalar::U32, Op::Builtin(Builtin::GroupID(axis)));
        if self.target.max_groups[axis as usize] == u32::MAX {
            return id;
        }
        let first = self.emit(Scalar::U32, Op::Argument(16 + axis as u32 * 4));
        self.binary(BinaryOp::Add, first, id)
    }

    /// The number of workgroups in the whole dispatch.
    pub fn group_count(&mut self, axis: u8) -> ValueID {
        let count = self.emit(Scalar::U32, Op::Builtin(Builtin::GroupCount(axis)));
        if self.target.max_groups[axis as usize] == u32::MAX {
            return count;
        }
        // The device knows of a part only. Dispatches whose size it reads
        // itself are never split.
        let size = self.emit(Scalar::U32, Op::Argument(axis as u32 * 4));
        let indirect = self.emit(Scalar::U32, Op::Argument(12));
        let (zero, one, width) = (self.u32(0), self.u32(1), self.u32(self.kernel.workgroup[axis as usize]));
        let indirect = self.compare(CompareOp::Ne, indirect, zero);
        let before = self.binary(BinaryOp::Sub, size, one);
        let last = self.binary(BinaryOp::Div, before, width);
        let whole = self.binary(BinaryOp::Add, last, one);
        self.select(indirect, count, whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Expr, Flow, Global, Variable, View};
    use crate::precompile::Profile;

    /// What is known of indices, so that they need not be compared: `limits` are those of values.
    fn check(describe: impl Fn(&dyn Fn(ValueID, u32))) {
        let target = Profile::metal(false).target;
        let expect = |value: ValueID, limit: u32| {
            assert_eq!(Builder::with(|b| b.maximum(value)), limit);
        };
        Builder::build("limits", Stage::Compute, [1; 3], &target, || describe(&expect)).unwrap();
    }

    #[test]
    fn small_integers_and_loops_have_limits() {
        check(|expect| {
            let bytes = View::<u8>::parameter(Access::Read);
            expect(bytes.at(Global::id().x()).get().cast::<u32>().id(), 255);
            let ranges = [
                Flow::range::<u32>(0, 16),
                Flow::range::<u32>(3, 16).rev(),
                Flow::range::<u32>(0, 16).step_by(3),
                Flow::range::<u32>(0, 16).step_by(3).rev(),
            ];
            for range in ranges {
                Flow::for_each(range, |i: Expr<u32>| expect(i.id(), 15));
            }
            Flow::for_each(Flow::range::<u32>(0, Global::id().x()).rev(), |i| expect(i.id(), u32::MAX));
        });
    }
}
