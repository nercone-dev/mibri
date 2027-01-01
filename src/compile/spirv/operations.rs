use super::Writer;
use super::grammar::{Decoration, Library, Op};
use crate::error::Result;
use crate::ir::{Axis, BinaryOp, Operation, Scalar, UnaryOp, Value};

/// Operations that compute a value from others. SPIR-V leaves much undefined that
/// `ir::Arithmetic` defines: every such case is written out here.
impl Writer<'_> {
    /// Writes an operation, and gives the number of its result.
    pub(super) fn operation(&mut self, value: Value, operation: &Operation) -> Result<u32> {
        let scalar = self.kernel.scalar(value);
        match *operation {
            Operation::Constant(scalar, bits) => Ok(self.constant(scalar, bits)),
            Operation::Parameter(parameter) => self.parameter(parameter, scalar),
            Operation::Length(buffer) => match self.slots.get(buffer as usize).copied() {
                Some(slot) => Ok(self.half(slot + 1, false)),
                None => Self::refuse("a parameter does not exist"),
            },
            Operation::Size(axis) => Ok(self.size(axis)),
            Operation::Id(axis) => {
                let (base, position, word) = (self.base(axis), self.position(axis), self.scalar(Scalar::U32));
                Ok(self.result(Op::IAdd, word, &[base, position]))
            }
            Operation::Bound(_) => Self::refuse("only kernels for rows have the ends of one"),
            Operation::Unary(op, a) => self.unary(op, self.kernel.scalar(a), self.value(a)?),
            Operation::Binary(BinaryOp::Div, a, b)
                if self.kernel.scalar(a).is_float()
                    && (self.known_zero(a).is_some() || self.known_zero(b).is_some()) =>
            {
                self.divide_zero(self.kernel.scalar(a), a, b)
            }
            Operation::Binary(op, a, b) => self.binary(op, self.kernel.scalar(a), self.value(a)?, self.value(b)?),
            Operation::Select(condition, a, b) => {
                let operands = [self.value(condition)?, self.value(a)?, self.value(b)?];
                let ty = self.scalar(scalar);
                Ok(self.result(Op::Select, ty, &operands))
            }
            Operation::Cast(a, to) => self.cast(self.kernel.scalar(a), to, self.value(a)?),
            Operation::Bitcast(a, to) => {
                let from = self.kernel.scalar(a);
                if from.bytes() != to.bytes() || from == Scalar::Bool || to == Scalar::Bool {
                    return Self::refuse("a value has not the bits of that type");
                }
                Ok(self.bitcast(from, to, self.value(a)?))
            }
            Operation::Load { access, scalar, volatile } => {
                let (address, alignment) = self.place(&access, scalar)?;
                Ok(self.load_at(address, scalar, alignment, volatile))
            }
            Operation::LoadLocal(local) => self.load_local(local),
            Operation::LoadElement { array, index, checked } => self.load_element(array, index, checked),
            Operation::Atomic { op, access, value } => self.atomic(op, &access, value),
            Operation::CompareExchange { access, expected, new } => self.compare_exchange(&access, expected, new),
        }
    }

    /// The number of invocations along an axis.
    pub(super) fn size(&mut self, axis: Axis) -> u32 {
        match axis {
            Axis::X => self.half(0, false),
            Axis::Y => self.half(0, true),
            Axis::Z => self.half(1, false),
        }
    }

    /// The position that the device counts from along an axis.
    pub(super) fn base(&mut self, axis: Axis) -> u32 {
        match axis {
            Axis::X => self.half(2, false),
            Axis::Y => self.half(2, true),
            Axis::Z => self.half(3, false),
        }
    }

    fn unary(&mut self, op: UnaryOp, scalar: Scalar, a: u32) -> Result<u32> {
        let ty = self.scalar(scalar);
        let (float, integer) = (scalar.is_float(), scalar.is_integer());
        Ok(match op {
            UnaryOp::Neg if float => self.result(Op::FNegate, ty, &[a]),
            UnaryOp::Neg if integer => self.result(Op::SNegate, ty, &[a]),
            UnaryOp::Not if integer => self.result(Op::Not, ty, &[a]),
            UnaryOp::Not if scalar == Scalar::Bool => self.result(Op::LogicalNot, ty, &[a]),
            UnaryOp::Abs if float => self.call(Library::FAbs, ty, &[a]),
            UnaryOp::Abs if scalar.is_signed() => {
                let (bool, zero) = (self.scalar(Scalar::Bool), self.constant(scalar, 0));
                let negative = self.result(Op::SLessThan, bool, &[a, zero]);
                let negated = self.result(Op::SNegate, ty, &[a]);
                self.result(Op::Select, ty, &[negative, negated, a])
            }
            UnaryOp::Sqrt if scalar == Scalar::F64 => {
                // RADV's root of an `f64` below zero is an infinity (Mesa 26.3).
                let (bool, zero, nan) =
                    (self.scalar(Scalar::Bool), self.constant(scalar, 0), self.float(scalar, f64::NAN));
                let negative = self.result(Op::FOrdLessThan, bool, &[a, zero]);
                let root = self.call(Library::Sqrt, ty, &[a]);
                self.result(Op::Select, ty, &[negative, nan, root])
            }
            UnaryOp::Sqrt if float => self.call(Library::Sqrt, ty, &[a]),
            UnaryOp::Floor if float => self.call(Library::Floor, ty, &[a]),
            UnaryOp::Ceil if float => self.call(Library::Ceil, ty, &[a]),
            UnaryOp::Trunc if scalar == Scalar::F64 => self.trunc(a),
            UnaryOp::Trunc if float => self.call(Library::Trunc, ty, &[a]),
            UnaryOp::RoundEven if scalar == Scalar::F64 => self.round_even(a),
            UnaryOp::RoundEven if float => self.call(Library::RoundEven, ty, &[a]),
            UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros if integer => self.count(op, scalar, a),
            _ => return Self::refuse(&format!("{op:?} does not exist for {}", scalar.name())),
        })
    }

    /// The integer part of an `f64`: the integer below a positive number and the
    /// one above a negative number. llvmpipe's own leaves a half above 2^51 where it
    /// is (Mesa 26.3).
    fn trunc(&mut self, a: u32) -> u32 {
        let (ty, bool, zero) = (self.scalar(Scalar::F64), self.scalar(Scalar::Bool), self.constant(Scalar::F64, 0));
        let (below, above) = (self.call(Library::Floor, ty, &[a]), self.call(Library::Ceil, ty, &[a]));
        let negative = self.result(Op::FOrdLessThan, bool, &[a, zero]);
        self.result(Op::Select, ty, &[negative, above, below])
    }

    /// An `f64` rounded to the nearest integer, and to the even one of two that are
    /// as near, from operations that are exact. llvmpipe's own gives the lower one
    /// for every half (Mesa 26.3).
    fn round_even(&mut self, a: u32) -> u32 {
        let (ty, bool) = (self.scalar(Scalar::F64), self.scalar(Scalar::Bool));
        let [zero, half, one] = [0.0, 0.5, 1.0].map(|number| self.float(Scalar::F64, number));
        // The integer towards zero, and how far the number is beyond it. (For
        // numbers without a fraction, infinities and NaN the rest changes nothing.)
        let whole = self.trunc(a);
        let rest = self.result(Op::FSub, ty, &[a, whole]);
        let rest = self.call(Library::FAbs, ty, &[rest]);
        // Whether the integer is odd: its half has a fraction then.
        let halved = self.result(Op::FMul, ty, &[whole, half]);
        let even = self.trunc(halved);
        let odd = self.result(Op::FUnordNotEqual, bool, &[halved, even]);
        let more = self.result(Op::FOrdGreaterThan, bool, &[rest, half]);
        let tie = self.result(Op::FOrdEqual, bool, &[rest, half]);
        let away = self.result(Op::LogicalAnd, bool, &[tie, odd]);
        let away = self.result(Op::LogicalOr, bool, &[more, away]);
        // One further from zero, with the sign of the number.
        let negative = self.result(Op::FOrdLessThan, bool, &[a, zero]);
        let minus = self.float(Scalar::F64, -1.0);
        let step = self.result(Op::Select, ty, &[negative, minus, one]);
        let further = self.result(Op::FAdd, ty, &[whole, step]);
        self.result(Op::Select, ty, &[away, further, whole])
    }

    /// Counts bits. Vulkan has the instructions for 32 bits only, so other widths
    /// are made of them.
    fn count(&mut self, op: UnaryOp, scalar: Scalar, a: u32) -> u32 {
        let (ty, word, bool) = (self.scalar(scalar), self.scalar(Scalar::U32), self.scalar(Scalar::Bool));
        let bits = scalar.bits();
        let (low, high) = match bits {
            64 => {
                let distance = self.constant(scalar, 32);
                let high = self.result(Op::ShiftRightLogical, ty, &[a, distance]);
                (self.result(Op::UConvert, word, &[a]), Some(self.result(Op::UConvert, word, &[high])))
            }
            32 => (a, None),
            _ => (self.result(Op::UConvert, word, &[a]), None),
        };
        let zero = self.constant(Scalar::U32, 0);
        let count = match (op, high) {
            (UnaryOp::CountOnes, None) => self.result(Op::BitCount, word, &[low]),
            (UnaryOp::CountOnes, Some(high)) => {
                let counts = [low, high].map(|half| self.result(Op::BitCount, word, &[half]));
                self.result(Op::IAdd, word, &counts)
            }
            // The highest bit that is set is -1 for zero, which gives the width.
            (UnaryOp::LeadingZeros, None) => self.above_highest(low, bits - 1),
            (UnaryOp::LeadingZeros, Some(high)) => {
                let counts = [self.above_highest(low, 63), self.above_highest(high, 31)];
                let empty = self.result(Op::IEqual, bool, &[high, zero]);
                self.result(Op::Select, word, &[empty, counts[0], counts[1]])
            }
            (_, None) => self.below_lowest(low, bits),
            (_, Some(high)) => {
                let (in_low, in_high, half) =
                    (self.below_lowest(low, 32), self.below_lowest(high, 32), self.constant(Scalar::U32, 32));
                let in_high = self.result(Op::IAdd, word, &[in_high, half]);
                let empty = self.result(Op::IEqual, bool, &[low, zero]);
                self.result(Op::Select, word, &[empty, in_high, in_low])
            }
        };
        if bits == 32 { count } else { self.result(Op::UConvert, ty, &[count]) }
    }

    /// `top` minus the position of the highest bit of a `u32` that is set, which
    /// is -1 for zero.
    fn above_highest(&mut self, a: u32, top: u32) -> u32 {
        let (word, top) = (self.scalar(Scalar::U32), self.constant(Scalar::U32, top as u64));
        let highest = self.call(Library::FindUMsb, word, &[a]);
        self.result(Op::ISub, word, &[top, highest])
    }

    /// The position of the lowest bit of a `u32` that is set, and `width` for zero.
    fn below_lowest(&mut self, a: u32, width: u32) -> u32 {
        let (word, width) = (self.scalar(Scalar::U32), self.constant(Scalar::U32, width as u64));
        // -1 for zero, which is the largest number without a sign.
        let lowest = self.call(Library::FindILsb, word, &[a]);
        self.call(Library::UMin, word, &[lowest, width])
    }

    fn binary(&mut self, op: BinaryOp, scalar: Scalar, a: u32, b: u32) -> Result<u32> {
        let ty = self.scalar(scalar);
        let (float, signed) = (scalar.is_float(), scalar.is_signed());
        let code = match op {
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le => return self.compare(op, scalar, a, b),
            BinaryOp::And if scalar == Scalar::Bool => Op::LogicalAnd,
            BinaryOp::Or if scalar == Scalar::Bool => Op::LogicalOr,
            BinaryOp::Xor if scalar == Scalar::Bool => Op::LogicalNotEqual,
            _ if scalar == Scalar::Bool => return Self::refuse(&format!("{op:?} does not exist for bool")),
            BinaryOp::Add if float => Op::FAdd,
            BinaryOp::Sub if float => Op::FSub,
            BinaryOp::Mul if float => Op::FMul,
            BinaryOp::Div if float => Op::FDiv,
            BinaryOp::Min | BinaryOp::Max => return Ok(self.extreme(op, scalar, a, b)),
            _ if float => return Self::refuse(&format!("{op:?} does not exist for floats")),
            BinaryOp::Add => Op::IAdd,
            BinaryOp::Sub => Op::ISub,
            BinaryOp::Mul => Op::IMul,
            BinaryOp::Div | BinaryOp::Rem => return Ok(self.divide(op, scalar, a, b)),
            BinaryOp::And => Op::BitwiseAnd,
            BinaryOp::Or => Op::BitwiseOr,
            BinaryOp::Xor => Op::BitwiseXor,
            BinaryOp::Shl | BinaryOp::Shr => {
                // A distance of the width or more is undefined.
                let mask = self.constant(scalar, scalar.bits() as u64 - 1);
                let distance = self.result(Op::BitwiseAnd, ty, &[b, mask]);
                let code = match op {
                    BinaryOp::Shl => Op::ShiftLeftLogical,
                    _ if signed => Op::ShiftRightArithmetic,
                    _ => Op::ShiftRightLogical,
                };
                return Ok(self.result(code, ty, &[a, distance]));
            }
        };
        let result = self.result(code, ty, &[a, b]);
        if float {
            // A product and a sum must not become one instruction that rounds once.
            self.module.decorate(result, Decoration::NoContraction, &[]);
        }
        Ok(result)
    }

    fn compare(&mut self, op: BinaryOp, scalar: Scalar, a: u32, b: u32) -> Result<u32> {
        let code = match (op, scalar) {
            (BinaryOp::Eq, Scalar::Bool) => Op::LogicalEqual,
            (BinaryOp::Ne, Scalar::Bool) => Op::LogicalNotEqual,
            (_, Scalar::Bool) => return Self::refuse("bool has no order"),
            (BinaryOp::Eq, _) if scalar.is_float() => Op::FOrdEqual,
            (BinaryOp::Ne, _) if scalar.is_float() => Op::FUnordNotEqual,
            (BinaryOp::Lt, _) if scalar.is_float() => Op::FOrdLessThan,
            (_, _) if scalar.is_float() => Op::FOrdLessThanEqual,
            (BinaryOp::Eq, _) => Op::IEqual,
            (BinaryOp::Ne, _) => Op::INotEqual,
            (BinaryOp::Lt, _) if scalar.is_signed() => Op::SLessThan,
            (BinaryOp::Lt, _) => Op::ULessThan,
            (_, _) if scalar.is_signed() => Op::SLessThanEqual,
            (_, _) => Op::ULessThanEqual,
        };
        let bool = self.scalar(Scalar::Bool);
        Ok(self.result(code, bool, &[a, b]))
    }

    /// `Min` or `Max`: the second operand if it is beyond the first or the first is
    /// a NaN, else the first. The library's own leave the zeros open.
    fn extreme(&mut self, op: BinaryOp, scalar: Scalar, a: u32, b: u32) -> u32 {
        let (ty, bool) = (self.scalar(scalar), self.scalar(Scalar::Bool));
        let less = match (scalar.is_float(), scalar.is_signed()) {
            (true, _) => Op::FOrdLessThan,
            (_, true) => Op::SLessThan,
            _ => Op::ULessThan,
        };
        let operands = if op == BinaryOp::Min { [b, a] } else { [a, b] };
        let mut second = self.result(less, bool, &operands);
        if scalar.is_float() {
            let nan = self.result(Op::FUnordNotEqual, bool, &[a, a]);
            second = self.result(Op::LogicalOr, bool, &[second, nan]);
        }
        self.result(Op::Select, ty, &[second, b, a])
    }

    /// `Div` or `Rem` of integers. SPIR-V leaves a divisor of zero and the least
    /// number by -1 undefined, and the remainder of negative numbers too: those
    /// divide by one, and the remainder is what the quotient leaves.
    fn divide(&mut self, op: BinaryOp, scalar: Scalar, a: u32, b: u32) -> u32 {
        let (ty, bool) = (self.scalar(scalar), self.scalar(Scalar::Bool));
        if scalar.bits() < 32 {
            // Small integers are divided as 32 bits, which gives the same. RADV
            // takes the quotient of an `i16` and its least number, as a constant,
            // for something else than zero when it compares it (Mesa 26.3).
            let (wide, word) = (if scalar.is_signed() { Scalar::I32 } else { Scalar::U32 }, self.scalar(Scalar::U32));
            let widen = if scalar.is_signed() { Op::SConvert } else { Op::UConvert };
            let [a, b] = [a, b].map(|operand| self.result(widen, word, &[operand]));
            let result = self.divide(op, wide, a, b);
            return self.result(Op::UConvert, ty, &[result]);
        }
        let (zero, one) = (self.constant(scalar, 0), self.constant(scalar, 1));
        let by_zero = self.result(Op::IEqual, bool, &[b, zero]);
        let mut undefined = by_zero;
        if scalar.is_signed() {
            let (least, minus) = (self.constant(scalar, 1 << (scalar.bits() - 1)), self.constant(scalar, u64::MAX));
            let is = [self.result(Op::IEqual, bool, &[a, least]), self.result(Op::IEqual, bool, &[b, minus])];
            let overflows = self.result(Op::LogicalAnd, bool, &is);
            undefined = self.result(Op::LogicalOr, bool, &[by_zero, overflows]);
        }
        let divisor = self.result(Op::Select, ty, &[undefined, one, b]);
        match (op, scalar.is_signed()) {
            // (What one divides leaves nothing.)
            (BinaryOp::Rem, false) => self.result(Op::UMod, ty, &[a, divisor]),
            (BinaryOp::Rem, true) => {
                let quotient = self.result(Op::SDiv, ty, &[a, divisor]);
                let product = self.result(Op::IMul, ty, &[quotient, divisor]);
                self.result(Op::ISub, ty, &[a, product])
            }
            (_, signed) => {
                let quotient = self.result(if signed { Op::SDiv } else { Op::UDiv }, ty, &[a, divisor]);
                self.result(Op::Select, ty, &[by_zero, zero, quotient])
            }
        }
    }

    /// The bits of a float if it is a zero that the kernel knows.
    fn known_zero(&self, value: Value) -> Option<u64> {
        let sign = 1 << (self.kernel.scalar(value).bits() - 1);
        self.constants.get(&value).copied().filter(|bits| bits & !sign == 0)
    }

    /// The quotient of two floats of which one is a zero that the kernel knows,
    /// made of what it has to be: llvmpipe gives zero for every quotient of a known
    /// zero, and nothing that is defined for a quotient by one (Mesa 26.3).
    fn divide_zero(&mut self, scalar: Scalar, a: Value, b: Value) -> Result<u32> {
        let (ty, bool, unsigned) = (self.scalar(scalar), self.scalar(Scalar::Bool), scalar.unsigned());
        let bits = self.scalar(unsigned);
        let infinity = if scalar == Scalar::F32 { f32::INFINITY.to_bits() as u64 } else { f64::INFINITY.to_bits() };
        // A zero over a number is a zero, and a number over a zero an infinity,
        // with the signs of both. Zero over zero, and whatever has a NaN, is a NaN.
        let (zero, other, magnitude) = match (self.known_zero(a), self.known_zero(b)) {
            (Some(zero), _) => (zero, self.value(b)?, 0),
            (None, zero) => (zero.unwrap_or(0), self.value(a)?, infinity),
        };
        let (sign, null) = (self.constant(unsigned, 1 << (scalar.bits() - 1)), self.constant(scalar, 0));
        let other_bits = self.result(Op::Bitcast, bits, &[other]);
        let other_sign = self.result(Op::BitwiseAnd, bits, &[other_bits, sign]);
        // (The bits of the zero are its sign.)
        let rest = self.constant(unsigned, zero | magnitude);
        let quotient = self.result(Op::BitwiseXor, bits, &[other_sign, rest]);
        let quotient = self.result(Op::Bitcast, ty, &[quotient]);
        let undefined = self.result(Op::FUnordEqual, bool, &[other, null]);
        let nan = self.float(scalar, f64::NAN);
        Ok(self.result(Op::Select, ty, &[undefined, nan, quotient]))
    }

    /// A conversion as Rust's `as`.
    fn cast(&mut self, from: Scalar, to: Scalar, a: u32) -> Result<u32> {
        let ty = self.scalar(to);
        if to == Scalar::Bool {
            return Self::refuse("nothing is converted to bool");
        }
        if from == Scalar::Bool {
            let one = if to.is_float() { self.float(to, 1.0) } else { self.constant(to, 1) };
            let zero = self.constant(to, 0);
            return Ok(self.result(Op::Select, ty, &[a, one, zero]));
        }
        Ok(match (from.is_float(), to.is_float()) {
            (true, true) if from == to => a,
            (true, true) => self.result(Op::FConvert, ty, &[a]),
            (false, true) if from.is_signed() => self.result(Op::ConvertSToF, ty, &[a]),
            (false, true) => self.result(Op::ConvertUToF, ty, &[a]),
            (true, false) => self.saturate(from, to, a),
            (false, false) if from.bits() == to.bits() => a,
            (false, false) if from.is_signed() => self.result(Op::SConvert, ty, &[a]),
            (false, false) => self.result(Op::UConvert, ty, &[a]),
        })
    }

    /// A float as an integer: beyond the limits it gives the limit, and zero for a
    /// NaN. The instruction itself is undefined there, so it only gets numbers
    /// inside.
    fn saturate(&mut self, from: Scalar, to: Scalar, a: u32) -> u32 {
        let (ty, float, bool) = (self.scalar(to), self.scalar(from), self.scalar(Scalar::Bool));
        let (bits, signed) = (to.bits(), to.is_signed());
        // Both limits are powers of two, which every float type holds exactly.
        let beyond = 2f64.powi(if signed { bits as i32 - 1 } else { bits as i32 });
        let (least, beyond) = (self.float(from, if signed { -beyond } else { 0.0 }), self.float(from, beyond));
        let not_below = self.result(Op::FOrdGreaterThanEqual, bool, &[a, least]);
        let below_end = self.result(Op::FOrdLessThan, bool, &[a, beyond]);
        let inside = self.result(Op::LogicalAnd, bool, &[not_below, below_end]);
        let zero = self.constant(from, 0);
        let inside_or_zero = self.result(Op::Select, float, &[inside, a, zero]);
        // Narrow integers come by way of 32 bits, which every driver converts to.
        let wide = if bits < 32 { self.scalar(Scalar::U32) } else { ty };
        let convert = if signed { Op::ConvertFToS } else { Op::ConvertFToU };
        let mut number = self.result(convert, wide, &[inside_or_zero]);
        if bits < 32 {
            number = self.result(Op::UConvert, ty, &[number]);
        }
        let highest = self.constant(to, if signed { to.mask() >> 1 } else { to.mask() });
        let above = self.result(Op::FOrdGreaterThanEqual, bool, &[a, beyond]);
        number = self.result(Op::Select, ty, &[above, highest, number]);
        if signed {
            let lowest = self.constant(to, 1 << (bits - 1));
            let below = self.result(Op::FOrdLessThan, bool, &[a, least]);
            number = self.result(Op::Select, ty, &[below, lowest, number]);
        }
        number
    }

    /// The same bits as another type of the same size.
    pub(super) fn bitcast(&mut self, from: Scalar, to: Scalar, a: u32) -> u32 {
        if from.is_float() == to.is_float() {
            return a;
        }
        let ty = self.scalar(to);
        self.result(Op::Bitcast, ty, &[a])
    }
}
