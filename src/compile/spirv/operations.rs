//! Operations that compute a value from others.

use super::grammar::{Capability, Decoration, GlslStd450Op as GLOp, Op as Code};
use super::types::TypeKey;
use super::{ID, SPIRVWriter, grammar};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    pub(super) fn assign(&mut self, id: ValueID, op: &Op) {
        let value = self.operation(self.kernel.scalar(id), op);
        self.values[id.0 as usize] = Some(value);
    }

    fn operation(&mut self, scalar: Scalar, op: &Op) -> ID {
        let ty = self.scalar_type(scalar);
        match op {
            Op::Constant(constant) => self.constant(*constant),
            Op::Builtin(builtin) => self.builtin(*builtin),
            Op::Argument(offset) => self.argument(*offset, scalar),
            Op::Unary(op, a) => self.unary(scalar, *op, self.value(*a)),
            Op::Binary(op, a, b) => self.binary(scalar, *op, self.value(*a), self.value(*b)),
            Op::Compare(op, a, b) => self.compare(self.kernel.scalar(*a), *op, self.value(*a), self.value(*b)),
            Op::Select(condition, a, b) => {
                let operands = [self.value(*condition), self.value(*a), self.value(*b)];
                self.result(Code::Select, ty, &operands)
            }
            Op::Fma(a, b, c) => self.fma(scalar, *a, *b, *c),
            Op::Cast(a) => self.cast(self.kernel.scalar(*a), scalar, self.value(*a)),
            Op::Bitcast(a) => self.bitcast(self.kernel.scalar(*a), scalar, self.value(*a)),
            Op::Dot4 { signed, a, b } => self.dot4(*signed, *a, *b),
            Op::Load(address) => self.load(scalar, address),
            Op::LoadLocal { id, index } => self.load_local(scalar, *id, *index),
            Op::LoadShared { id, index } => self.load_shared(scalar, *id, *index),
            Op::Subgroup(op, a) => self.reduce(scalar, *op, *a),
            Op::Shuffle(a, lane) => self.shuffle(scalar, *a, *lane),
            Op::Any(a) => self.vote(true, *a),
            Op::All(a) => self.vote(false, *a),
            Op::Atomic { op, place, value } => self.atomic(scalar, *op, place, *value),
            Op::CompareExchange { place, expected, value } => self.compare_exchange(scalar, place, *expected, *value),
        }
    }

    fn unary(&mut self, scalar: Scalar, op: UnaryOp, a: ID) -> ID {
        let ty = self.scalar_type(scalar);
        let word = self.scalar_type(Scalar::U32);
        match op {
            UnaryOp::Neg if scalar.is_float() => self.result(Code::FNegate, ty, &[a]),
            UnaryOp::Neg => self.result(Code::SNegate, ty, &[a]),
            UnaryOp::Not if scalar == Scalar::Bool => self.result(Code::LogicalNot, ty, &[a]),
            UnaryOp::Not => self.result(Code::Not, ty, &[a]),
            UnaryOp::Abs if scalar.is_float() => self.library_call(GLOp::FAbs, ty, &[a]),
            UnaryOp::Abs if scalar.is_signed() => {
                let (bool, zero) = (self.scalar_type(Scalar::Bool), self.integer(scalar, 0));
                let below = self.result(Code::SLessThan, bool, &[a, zero]);
                let negative = self.result(Code::SNegate, ty, &[a]);
                self.result(Code::Select, ty, &[below, negative, a])
            }
            UnaryOp::Abs => a,
            UnaryOp::Floor => self.library_call(GLOp::Floor, ty, &[a]),
            UnaryOp::Ceil => self.library_call(GLOp::Ceil, ty, &[a]),
            UnaryOp::Round => self.library_call(GLOp::RoundEven, ty, &[a]),
            UnaryOp::Trunc => self.library_call(GLOp::Trunc, ty, &[a]),
            UnaryOp::Sqrt => self.library_call(GLOp::Sqrt, ty, &[a]),
            UnaryOp::Rsqrt => self.library_call(GLOp::InverseSqrt, ty, &[a]),
            UnaryOp::CountOnes => self.result(Code::BitCount, word, &[a]),
            UnaryOp::ReverseBits => self.result(Code::BitReverse, word, &[a]),
            UnaryOp::LeadingZeros => {
                // Minus one for zero, which makes 32.
                let highest = self.library_call(GLOp::FindUMsb, word, &[a]);
                let last = self.word(31);
                self.result(Code::ISub, word, &[last, highest])
            }
            UnaryOp::TrailingZeros => {
                let lowest = self.library_call(GLOp::FindILsb, word, &[a]);
                // Minus one for zero, which is more than any position.
                let width = self.word(32);
                self.library_call(GLOp::UMin, word, &[lowest, width])
            }
            UnaryOp::DerivativeX => self.derivative(Code::DPdx, scalar, a),
            UnaryOp::DerivativeY => self.derivative(Code::DPdy, scalar, a),
            UnaryOp::Exp
            | UnaryOp::Exp2
            | UnaryOp::Ln
            | UnaryOp::Log2
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Tanh => unreachable!("this target uses Mibri's own functions"),
        }
    }

    /// Vulkan derives `f32` only.
    fn derivative(&mut self, code: Code, scalar: Scalar, a: ID) -> ID {
        let ty = self.scalar_type(Scalar::F32);
        let a = self.convert_float(scalar, Scalar::F32, a);
        let result = self.result(code, ty, &[a]);
        self.convert_float(Scalar::F32, scalar, result)
    }

    fn binary(&mut self, scalar: Scalar, op: BinaryOp, a: ID, b: ID) -> ID {
        let ty = self.scalar_type(scalar);
        let (float, signed, bool) = (scalar.is_float(), scalar.is_signed(), scalar == Scalar::Bool);
        let code = match op {
            BinaryOp::Add if float => Code::FAdd,
            BinaryOp::Sub if float => Code::FSub,
            BinaryOp::Mul if float => Code::FMul,
            BinaryOp::Div if float => Code::FDiv,
            BinaryOp::Add => Code::IAdd,
            BinaryOp::Sub => Code::ISub,
            BinaryOp::Mul => Code::IMul,
            BinaryOp::Div if signed => Code::SDiv,
            BinaryOp::Div => Code::UDiv,
            BinaryOp::Rem if signed => {
                // The remainder of negative numbers is undefined in Vulkan.
                let quotient = self.result(Code::SDiv, ty, &[a, b]);
                let product = self.result(Code::IMul, ty, &[quotient, b]);
                return self.result(Code::ISub, ty, &[a, product]);
            }
            BinaryOp::Rem if !float => Code::UMod,
            BinaryOp::Min if float => return self.library_call(GLOp::NMin, ty, &[a, b]),
            BinaryOp::Max if float => return self.library_call(GLOp::NMax, ty, &[a, b]),
            BinaryOp::Min | BinaryOp::Max => {
                let order = if op == BinaryOp::Min { CompareOp::Lt } else { CompareOp::Gt };
                let first = self.compare(scalar, order, a, b);
                return self.result(Code::Select, ty, &[first, a, b]);
            }
            BinaryOp::And if bool => Code::LogicalAnd,
            BinaryOp::Or if bool => Code::LogicalOr,
            BinaryOp::Xor if bool => Code::LogicalNotEqual,
            BinaryOp::And => Code::BitwiseAnd,
            BinaryOp::Or => Code::BitwiseOr,
            BinaryOp::Xor => Code::BitwiseXor,
            BinaryOp::Shl => Code::ShiftLeftLogical,
            BinaryOp::Shr if signed => Code::ShiftRightArithmetic,
            BinaryOp::Shr => Code::ShiftRightLogical,
            BinaryOp::MulHigh => {
                let pair = self.type_id(TypeKey::WordPair);
                let code = if signed { Code::SMulExtended } else { Code::UMulExtended };
                let product = self.result(code, pair, &[a, b]);
                return self.result(Code::CompositeExtract, ty, &[product, 1]);
            }
            BinaryOp::Rem | BinaryOp::Atan2 => unreachable!("this target uses Mibri's own functions"),
        };
        let result = self.result(code, ty, &[a, b]);
        if float {
            // Kernels say themselves what may be contracted.
            self.decorate(result, Decoration::NoContraction, &[]);
        }
        result
    }

    pub(super) fn compare(&mut self, of: Scalar, op: CompareOp, a: ID, b: ID) -> ID {
        let code = match (op, of.is_float(), of.is_signed()) {
            (CompareOp::Eq, true, _) => Code::FOrdEqual,
            (CompareOp::Ne, true, _) => Code::FUnordNotEqual,
            (CompareOp::Lt, true, _) => Code::FOrdLessThan,
            (CompareOp::Le, true, _) => Code::FOrdLessThanEqual,
            (CompareOp::Gt, true, _) => Code::FOrdGreaterThan,
            (CompareOp::Ge, true, _) => Code::FOrdGreaterThanEqual,
            (CompareOp::Eq, ..) if of == Scalar::Bool => Code::LogicalEqual,
            (CompareOp::Ne, ..) if of == Scalar::Bool => Code::LogicalNotEqual,
            (CompareOp::Eq, ..) => Code::IEqual,
            (CompareOp::Ne, ..) => Code::INotEqual,
            (CompareOp::Lt, _, true) => Code::SLessThan,
            (CompareOp::Le, _, true) => Code::SLessThanEqual,
            (CompareOp::Gt, _, true) => Code::SGreaterThan,
            (CompareOp::Ge, _, true) => Code::SGreaterThanEqual,
            (CompareOp::Lt, ..) => Code::ULessThan,
            (CompareOp::Le, ..) => Code::ULessThanEqual,
            (CompareOp::Gt, ..) => Code::UGreaterThan,
            (CompareOp::Ge, ..) => Code::UGreaterThanEqual,
        };
        let bool = self.scalar_type(Scalar::Bool);
        self.result(code, bool, &[a, b])
    }

    fn fma(&mut self, scalar: Scalar, a: ValueID, b: ValueID, c: ValueID) -> ID {
        let ty = self.scalar_type(scalar);
        let operands = [self.value(a), self.value(b), self.value(c)];
        let [f16, f32, f64] = self.options.fma;
        let has_instruction = match self.held(scalar) {
            Scalar::F16 => f16,
            Scalar::F64 => f64,
            _ => f32,
        };
        if has_instruction {
            self.capability(Capability::FMAKHR);
            self.extensions.insert("SPV_KHR_fma");
            self.result(Code::FmaKHR, ty, &operands)
        } else {
            self.library_call(GLOp::Fma, ty, &operands)
        }
    }

    fn dot4(&mut self, signed: bool, a: ValueID, b: ValueID) -> ID {
        let ty = self.scalar_type(Scalar::U32);
        if !self.options.dot_products {
            let code = if signed { Code::BitFieldSExtract } else { Code::BitFieldUExtract };
            let (a, b, size) = (self.value(a), self.value(b), self.word(8));
            let mut sum = self.word(0);
            for start in [0, 8, 16, 24] {
                let start = self.word(start);
                let [a, b] = [a, b].map(|bytes| self.result(code, ty, &[bytes, start, size]));
                let product = self.result(Code::IMul, ty, &[a, b]);
                sum = self.result(Code::IAdd, ty, &[sum, product]);
            }
            return sum;
        }
        self.before_1_6("SPV_KHR_integer_dot_product");
        self.capability(Capability::DotProduct);
        self.capability(Capability::DotProductInput4x8BitPacked);
        let code = if signed { Code::SDot } else { Code::UDot };
        let format = grammar::PackedVectorFormat::PackedVectorFormat4x8Bit as u32;
        let operands = [self.value(a), self.value(b), format];
        self.result(code, ty, &operands)
    }
}
