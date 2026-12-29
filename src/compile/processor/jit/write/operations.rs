//! Operations that compute a value from others.

use super::library::Library;
use super::{CraneliftWriter, Data, Width};
use crate::compile::processor::analysis::Shape;
use crate::compile::processor::jit::JITCode;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{InstBuilder, Value, types};

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    pub(super) fn operation(&mut self, id: ValueID, op: &Op) -> Data {
        let scalar = self.kernel.scalar(id);
        match op {
            Op::Load(address) => self.load(address, scalar),
            Op::LoadLocal { id, index } => self.load_local(*id, *index),
            Op::LoadShared { id, index } => self.load_shared(*id, *index),
            Op::Atomic { op, place, value } => self.atomic(id, *op, place, *value),
            Op::CompareExchange { place, expected, value } => self.compare_exchange(id, place, *expected, *value),
            Op::Builtin(builtin) => self.builtin(id, *builtin),
            Op::Argument(offset) => self.argument(*offset, scalar),
            Op::Subgroup(op @ (SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd), a) => {
                let row = self.row(*a);
                Data::Varying(self.scan(*op, scalar, &row))
            }
            Op::Subgroup(op, a) => {
                let row = self.row(*a);
                Data::Uniform(self.reduce(*op, scalar, &row))
            }
            Op::Shuffle(a, lane) => self.shuffle(*a, *lane),
            Op::Any(a) => self.vote(true, *a),
            Op::All(a) => self.vote(false, *a),
            _ => match self.divergence.shape(id) {
                Shape::Uniform => Data::Uniform(self.compute(Width::Scalar, scalar, op)[0]),
                Shape::Linear(step) => Data::Linear(self.compute(Width::Scalar, scalar, op)[0], step),
                Shape::Varying => Data::Varying(self.compute(Width::Vector, scalar, op)),
            },
        }
    }

    /// Computes a pure operation for one lane or a row.
    fn compute(&mut self, width: Width, scalar: Scalar, op: &Op) -> Vec<Value> {
        match op {
            Op::Unary(op, a) => {
                let a = self.operand(width, *a);
                self.unary(width, scalar, *op, &a)
            }
            Op::Binary(op, a, b) => self.binary(width, scalar, *op, *a, *b),
            Op::Compare(op, a, b) => {
                let of = self.kernel.scalar(*a);
                let (a, b) = (self.operand(width, *a), self.operand(width, *b));
                match width {
                    Width::Scalar => vec![self.compare_scalars(of, *op, a[0], b[0])],
                    Width::Vector => self.compare_rows(of, *op, &a, &b),
                }
            }
            Op::Select(condition, a, b) => {
                let [condition, a, b] = [condition, a, b].map(|id| self.operand(width, *id));
                match width {
                    Width::Scalar => vec![self.b.ins().select(condition[0], a[0], b[0])],
                    Width::Vector => self.select(scalar, &condition, &a, &b),
                }
            }
            Op::Fma(a, b, c) => {
                let [a, b, c] = [a, b, c].map(|id| self.operand(width, *id));
                if JITCode::has_fma() {
                    return (0..a.len()).map(|i| self.b.ins().fma(a[i], b[i], c[i])).collect();
                }
                let is_double = scalar == Scalar::F64;
                let function = if is_double { Library::fma64 as *const () } else { Library::fma32 as *const () };
                self.call_lanes(width, scalar, function, &[&a, &b, &c])
            }
            Op::Cast(a) => self.cast(width, scalar, *a),
            Op::Bitcast(a) => {
                let from = self.kernel.scalar(*a);
                let a = self.operand(width, *a);
                a.iter().map(|a| self.bitcast(width, from, scalar, *a)).collect()
            }
            Op::Dot4 { signed, a, b } => {
                let row = self.dot4(*signed, *a, *b);
                match width {
                    Width::Scalar => vec![self.b.ins().extractlane(row[0], 0)],
                    Width::Vector => row,
                }
            }
            _ => unreachable!("not a pure operation"),
        }
    }

    /// Brings a 32-bit result back to the range of a smaller integer.
    pub(super) fn wrap(&mut self, scalar: Scalar, value: Value) -> Value {
        if !scalar.is_integer() || scalar.size() >= 4 {
            return value;
        }
        let missing = 32 - scalar.bits() as i64;
        let high = self.b.ins().ishl_imm_s(value, missing);
        if scalar.is_signed() { self.b.ins().sshr_imm_s(high, missing) } else { self.b.ins().ushr_imm_s(high, missing) }
    }

    fn unary(&mut self, width: Width, scalar: Scalar, op: UnaryOp, a: &[Value]) -> Vec<Value> {
        if let Some(function) = Library::unary(op) {
            return self.call_lanes(width, scalar, function as *const (), &[a]);
        }
        let on_bits =
            matches!(op, UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros | UnaryOp::ReverseBits);
        if on_bits && width == Width::Vector {
            return self.lane_by_lane(scalar, &[(scalar, a)], |this, a| this.unary_value(width, scalar, op, a[0]));
        }
        a.iter().map(|a| self.unary_value(width, scalar, op, *a)).collect()
    }

    /// One scalar or one vector of [`unary`](Self::unary).
    fn unary_value(&mut self, width: Width, scalar: Scalar, op: UnaryOp, a: Value) -> Value {
        let is_float = scalar.is_float();
        let result = match op {
            UnaryOp::CountOnes => return self.b.ins().popcnt(a),
            UnaryOp::LeadingZeros => return self.b.ins().clz(a),
            UnaryOp::TrailingZeros => return self.b.ins().ctz(a),
            UnaryOp::ReverseBits => return self.b.ins().bitrev(a),
            UnaryOp::Neg if is_float => return self.b.ins().fneg(a),
            UnaryOp::Abs if is_float => return self.b.ins().fabs(a),
            UnaryOp::Neg => self.b.ins().ineg(a),
            UnaryOp::Abs if scalar.is_signed() => self.b.ins().iabs(a),
            UnaryOp::Abs => return a,
            UnaryOp::Not if scalar == Scalar::Bool && width == Width::Scalar => return self.b.ins().bxor_imm_s(a, 1),
            UnaryOp::Not => self.b.ins().bnot(a),
            UnaryOp::Floor => return self.b.ins().floor(a),
            UnaryOp::Ceil => return self.b.ins().ceil(a),
            UnaryOp::Round => return self.b.ins().nearest(a),
            UnaryOp::Trunc => return self.b.ins().trunc(a),
            UnaryOp::Sqrt => return self.b.ins().sqrt(a),
            UnaryOp::Rsqrt => {
                let root = self.b.ins().sqrt(a);
                let mut one = self.constant(Constant::float(scalar, 1.0));
                if width == Width::Vector {
                    one = self.b.ins().splat(Self::vector_type(scalar), one);
                }
                return self.b.ins().fdiv(one, root);
            }
            UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                unreachable!("derivatives of kernels are made of shuffles")
            }
            UnaryOp::Exp
            | UnaryOp::Exp2
            | UnaryOp::Ln
            | UnaryOp::Log2
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Tanh => unreachable!("a function of the library"),
        };
        self.wrap(scalar, result)
    }

    fn binary(&mut self, width: Width, scalar: Scalar, op: BinaryOp, a: ValueID, b: ValueID) -> Vec<Value> {
        let is_shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
        if let (true, Width::Vector, Some(amount)) = (is_shift, width, self.uniform(b)) {
            // Vectors are shifted by one amount for all lanes.
            let a = self.row(a);
            return a.iter().map(|a| self.shift(scalar, op, *a, amount)).collect();
        }
        let is_division = matches!(op, BinaryOp::Div | BinaryOp::Rem);
        if is_division
            && scalar == Scalar::U32
            && width == Width::Vector
            && let Some(divisor) = self.uses.constant(b).map(|divisor| divisor.bits as u32)
            && divisor > 1
        {
            let a = self.row(a);
            return a.iter().map(|a| self.divide_by(*a, divisor, op == BinaryOp::Rem)).collect();
        }
        let (a, b) = (self.operand(width, a), self.operand(width, b));
        let function = match (op, scalar) {
            (BinaryOp::Rem, Scalar::F64) => Some(Library::rem64 as *const ()),
            (BinaryOp::Rem, _) if scalar.is_float() => Some(Library::rem32 as *const ()),
            (BinaryOp::Atan2, _) => Some(Library::atan2 as *const ()),
            _ => None,
        };
        if let Some(function) = function {
            return self.call_lanes(width, scalar, function, &[&a, &b]);
        }
        // There are no vector instructions for these.
        if width == Width::Vector && (is_shift || (is_division && scalar.is_integer())) {
            return self.lane_by_lane(scalar, &[(scalar, &a), (scalar, &b)], |this, lane| {
                this.binary_value(Width::Scalar, scalar, op, lane[0], lane[1])
            });
        }
        a.iter().zip(&b).map(|(a, b)| self.binary_value(width, scalar, op, *a, *b)).collect()
    }

    /// One scalar or one vector of [`binary`](Self::binary).
    pub(super) fn binary_value(&mut self, width: Width, scalar: Scalar, op: BinaryOp, a: Value, b: Value) -> Value {
        let (is_float, is_signed) = (scalar.is_float(), scalar.is_signed());
        let result = match op {
            BinaryOp::Add if is_float => return self.b.ins().fadd(a, b),
            BinaryOp::Sub if is_float => return self.b.ins().fsub(a, b),
            BinaryOp::Mul if is_float => return self.b.ins().fmul(a, b),
            BinaryOp::Div if is_float => return self.b.ins().fdiv(a, b),
            BinaryOp::Min if is_float => return self.nearer(width, scalar, FloatCC::LessThan, a, b),
            BinaryOp::Max if is_float => return self.nearer(width, scalar, FloatCC::GreaterThan, a, b),
            BinaryOp::Add => self.b.ins().iadd(a, b),
            BinaryOp::Sub => self.b.ins().isub(a, b),
            BinaryOp::Mul => self.b.ins().imul(a, b),
            BinaryOp::Div if is_signed => self.b.ins().sdiv(a, b),
            BinaryOp::Div => self.b.ins().udiv(a, b),
            BinaryOp::Rem if is_signed => self.b.ins().srem(a, b),
            BinaryOp::Rem => self.b.ins().urem(a, b),
            BinaryOp::Min if is_signed => self.b.ins().smin(a, b),
            BinaryOp::Min => self.b.ins().umin(a, b),
            BinaryOp::Max if is_signed => self.b.ins().smax(a, b),
            BinaryOp::Max => self.b.ins().umax(a, b),
            BinaryOp::And => self.b.ins().band(a, b),
            BinaryOp::Or => self.b.ins().bor(a, b),
            BinaryOp::Xor => self.b.ins().bxor(a, b),
            BinaryOp::Shl | BinaryOp::Shr => return self.shift(scalar, op, a, b),
            BinaryOp::MulHigh => self.mul_high(width, is_signed, a, b),
            BinaryOp::Atan2 => unreachable!("a function of the library"),
        };
        self.wrap(scalar, result)
    }

    /// `a` if it stands in this order to `b`, or if `b` is no number, and otherwise `b`.
    fn nearer(&mut self, width: Width, scalar: Scalar, order: FloatCC, a: Value, b: Value) -> Value {
        let is_before = self.b.ins().fcmp(order, a, b);
        let is_nan = self.b.ins().fcmp(FloatCC::Unordered, b, b);
        let is_first = self.b.ins().bor(is_before, is_nan);
        if width == Width::Scalar {
            return self.b.ins().select(is_first, a, b);
        }
        let mask = self.retype(is_first, Self::vector_type(scalar));
        self.b.ins().bitselect(mask, a, b)
    }

    fn shift(&mut self, scalar: Scalar, op: BinaryOp, a: Value, amount: Value) -> Value {
        match op {
            BinaryOp::Shl => {
                let shifted = self.b.ins().ishl(a, amount);
                self.wrap(scalar, shifted)
            }
            _ if scalar.is_signed() => self.b.ins().sshr(a, amount),
            _ => self.b.ins().ushr(a, amount),
        }
    }

    /// The upper halves of products of 32 bits.
    fn mul_high(&mut self, width: Width, is_signed: bool, a: Value, b: Value) -> Value {
        if width == Width::Scalar {
            let [a, b] = [a, b].map(|value| {
                if is_signed {
                    self.b.ins().sextend(types::I64, value)
                } else {
                    self.b.ins().uextend(types::I64, value)
                }
            });
            let product = self.b.ins().imul(a, b);
            let high = self.b.ins().ushr_imm_s(product, 32);
            return self.b.ins().ireduce(types::I32, high);
        }
        let [a, b] = [a, b].map(|vector| self.widen(is_signed, vector));
        let [low, high] = [0, 1].map(|half| self.b.ins().imul(a[half], b[half]));
        let high = self.shuffle_bytes(low, high, &[4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]);
        self.retype(high, types::I32X4)
    }

    /// Divides a vector of `u32` by a number from 2 on, or gives what is left. There
    /// are no vector instructions for this: it is multiplied by the inverse
    /// (Granlund and Montgomery, Division by Invariant Integers using
    /// Multiplication, 1994).
    fn divide_by(&mut self, value: Value, divisor: u32, is_rest: bool) -> Value {
        // 2^shift < divisor <= 2^(shift+1), so the inverse fits.
        let shift = (divisor - 1).ilog2();
        let scale = 1u64 << (32 + shift);
        let inverse = scale.div_ceil(divisor as u64);
        // Rounding the inverse up adds x * excess / (d * scale) to x/d. If excess <= 2^shift
        // this is less than 1/d for every u32, so even the largest remainder cannot carry.
        let is_exact = inverse * divisor as u64 - scale <= 1u64 << shift;
        let multiplier = if is_exact {
            inverse
        } else {
            // One more bit of precision. The leading bit is implicit in the average below, which
            // cannot overflow.
            (((1u64 << (shift + 1)) - divisor as u64) << 32) / divisor as u64 + 1
        };
        let multiplier = self.splat_number(multiplier as u32 as i64);
        let product = self.mul_high(Width::Vector, false, multiplier, value);
        let scaled = if is_exact {
            product
        } else {
            let rest = self.b.ins().isub(value, product);
            let half = self.b.ins().ushr_imm_s(rest, 1);
            self.b.ins().iadd(product, half)
        };
        let quotient = self.b.ins().ushr_imm_s(scaled, shift as i64);
        if !is_rest {
            return quotient;
        }
        let divisor = self.splat_number(divisor as i64);
        let whole = self.b.ins().imul(quotient, divisor);
        self.b.ins().isub(value, whole)
    }

    const fn float_order(op: CompareOp) -> FloatCC {
        match op {
            CompareOp::Eq => FloatCC::Equal,
            CompareOp::Ne => FloatCC::NotEqual,
            CompareOp::Lt => FloatCC::LessThan,
            CompareOp::Le => FloatCC::LessThanOrEqual,
            CompareOp::Gt => FloatCC::GreaterThan,
            CompareOp::Ge => FloatCC::GreaterThanOrEqual,
        }
    }

    const fn integer_order(op: CompareOp, is_signed: bool) -> IntCC {
        match (op, is_signed) {
            (CompareOp::Eq, _) => IntCC::Equal,
            (CompareOp::Ne, _) => IntCC::NotEqual,
            (CompareOp::Lt, true) => IntCC::SignedLessThan,
            (CompareOp::Le, true) => IntCC::SignedLessThanOrEqual,
            (CompareOp::Gt, true) => IntCC::SignedGreaterThan,
            (CompareOp::Ge, true) => IntCC::SignedGreaterThanOrEqual,
            (CompareOp::Lt, false) => IntCC::UnsignedLessThan,
            (CompareOp::Le, false) => IntCC::UnsignedLessThanOrEqual,
            (CompareOp::Gt, false) => IntCC::UnsignedGreaterThan,
            (CompareOp::Ge, false) => IntCC::UnsignedGreaterThanOrEqual,
        }
    }

    pub(super) fn compare_scalars(&mut self, scalar: Scalar, op: CompareOp, a: Value, b: Value) -> Value {
        if scalar.is_float() {
            self.b.ins().fcmp(Self::float_order(op), a, b)
        } else {
            self.b.ins().icmp(Self::integer_order(op, scalar.is_signed()), a, b)
        }
    }

    /// Gives a mask.
    pub(super) fn compare_rows(&mut self, scalar: Scalar, op: CompareOp, a: &[Value], b: &[Value]) -> Vec<Value> {
        let mask: Vec<_> = a.iter().zip(b).map(|(a, b)| self.compare_vectors(scalar, op, *a, *b)).collect();
        if Self::is_wide(scalar) { self.narrow(&mask) } else { mask }
    }

    fn compare_vectors(&mut self, scalar: Scalar, op: CompareOp, a: Value, b: Value) -> Value {
        if scalar != Scalar::U64 || matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return self.compare_scalars(scalar, op, a, b);
        }
        // Processors compare 64-bit lanes as signed numbers.
        let sign = self.b.ins().iconst(types::I64, i64::MIN);
        let sign = self.b.ins().splat(types::I64X2, sign);
        let (a, b) = (self.b.ins().bxor(a, sign), self.b.ins().bxor(b, sign));
        self.b.ins().icmp(Self::integer_order(op, true), a, b)
    }

    /// Sums of the products of four bytes in each lane.
    fn dot4(&mut self, is_signed: bool, a: ValueID, b: ValueID) -> Vec<Value> {
        // The product is the same with the small bytes first.
        let (a, b) = if self.has_small_bytes(b, 4) { (b, a) } else { (a, b) };
        let is_small = self.has_small_bytes(a, 4);
        let (a, b) = (self.row(a), self.row(b));
        a.iter().zip(&b).map(|(a, b)| self.dot4_vectors(is_signed, is_small, *a, *b)).collect()
    }

    /// `is_small` says that all bytes of `a` are below 128.
    fn dot4_vectors(&mut self, is_signed: bool, is_small: bool, a: Value, b: Value) -> Value {
        let [a, b] = [a, b].map(|vector| self.retype(vector, types::I8X16));
        if cfg!(target_arch = "x86_64") && is_signed && is_small {
            // Two products of these cannot saturate the sum of 16 bits.
            let pairs = self.b.ins().x86_pmaddubsw(b, a);
            let [low, high] = self.widen(true, pairs);
            return self.b.ins().iadd_pairwise(low, high);
        }
        let [a, b] = [a, b].map(|vector| self.widen(is_signed, vector));
        let [low, high] = [0, 1].map(|half| {
            let [low, high] = if cfg!(target_arch = "x86_64") {
                // What `pmaddwd` does. Bytes are positive in 16 bits, too.
                let low = [a[half], b[half]].map(|words| self.widen_low(true, words));
                let low = self.b.ins().imul(low[0], low[1]);
                let high = [a[half], b[half]].map(|words| self.widen_high(true, words));
                [low, self.b.ins().imul(high[0], high[1])]
            } else {
                let products = self.b.ins().imul(a[half], b[half]);
                self.widen(is_signed, products)
            };
            self.b.ins().iadd_pairwise(low, high)
        });
        self.b.ins().iadd_pairwise(low, high)
    }

    /// Whether all bytes of a `U32` are known to be below 128. `depth` says how many operations
    /// deep to look.
    fn has_small_bytes(&self, id: ValueID, depth: u32) -> bool {
        match self.uses.definition(id).copied() {
            Some(Op::Constant(constant)) => constant.bits as u32 & 0x8080_8080 == 0,
            Some(Op::Binary(BinaryOp::And, a, b)) if depth > 0 => {
                self.has_small_bytes(a, depth - 1) || self.has_small_bytes(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Or, a, b)) if depth > 0 => {
                self.has_small_bytes(a, depth - 1) && self.has_small_bytes(b, depth - 1)
            }
            _ => false,
        }
    }
}
