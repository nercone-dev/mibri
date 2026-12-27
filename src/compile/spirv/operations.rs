//! Operations that compute a value from others.

use super::grammar::{
    BuiltIn, Capability, Decoration, GlslStd450Op as GLOp, GroupOperation, Op as Code, Scope, StorageClass,
};
use super::{ID, SPIRVWriter, TypeKey, grammar};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    /// The low 16 bits of a word as a half.
    pub(super) fn half_from_word(&mut self, word: ID) -> ID {
        let pair = self.vector_type(Scalar::F32, 2);
        let float = self.scalar_type(Scalar::F32);
        let pair = self.library_call(GLOp::UnpackHalf2x16, pair, &[word]);
        let value = self.result(Code::CompositeExtract, float, &[pair, 0]);
        self.convert_float(Scalar::F32, Scalar::F16, value)
    }

    /// The bits of the nearest half in the low 16 of a word.
    pub(super) fn word_from_half(&mut self, value: ID) -> ID {
        let value = self.convert_float(Scalar::F16, Scalar::F32, value);
        let (pair, zero) = (self.vector_type(Scalar::F32, 2), self.float(Scalar::F32, 0.0));
        let pair = self.result(Code::CompositeConstruct, pair, &[value, zero]);
        let word = self.scalar_type(Scalar::U32);
        self.library_call(GLOp::PackHalf2x16, word, &[pair])
    }

    /// The nearest half of an `f32` that stands for one.
    fn round_half(&mut self, value: ID) -> ID {
        let word = self.word_from_half(value);
        self.half_from_word(word)
    }

    /// Converts between float types as they are held.
    pub(super) fn convert_float(&mut self, from: Scalar, to: Scalar, value: ID) -> ID {
        if self.held(from) == self.held(to) {
            return value;
        }
        let ty = self.scalar_type(to);
        self.result(Code::FConvert, ty, &[value])
    }

    pub(super) fn operation(&mut self, id: ValueID, op: &Op) -> ID {
        let scalar = self.kernel.scalar(id);
        let ty = self.scalar_type(scalar);
        match op {
            Op::Constant(constant) => self.constant(*constant),
            Op::Builtin(builtin) => self.builtin(*builtin),
            Op::Argument(offset) => self.argument(*offset, scalar),
            Op::AddressOf(index) => match self.parameters[*index as usize] {
                Some(root) => root,
                None => unreachable!("the parameter is a buffer"),
            },
            Op::Unary(op, a) => {
                let a = self.value(*a);
                self.unary(scalar, *op, a)
            }
            Op::Binary(op, a, b) => {
                let (a, b) = (self.value(*a), self.value(*b));
                self.binary(scalar, *op, a, b)
            }
            Op::Compare(op, a, b) => {
                let of = self.kernel.scalar(*a);
                let (a, b) = (self.value(*a), self.value(*b));
                self.compare(of, *op, a, b)
            }
            Op::Select(c, a, b) => {
                let operands = [self.value(*c), self.value(*a), self.value(*b)];
                self.result(Code::Select, ty, &operands)
            }
            Op::Fma(a, b, c) => {
                let operands = [self.value(*a), self.value(*b), self.value(*c)];
                let own = match self.held(scalar) {
                    Scalar::F16 => self.options.fma[0],
                    Scalar::F64 => self.options.fma[2],
                    _ => self.options.fma[1],
                };
                if own {
                    self.capability(Capability::FMAKHR);
                    self.extensions.insert("SPV_KHR_fma");
                    self.result(Code::FmaKHR, ty, &operands)
                } else {
                    self.library_call(GLOp::Fma, ty, &operands)
                }
            }
            Op::Cast(a) => {
                let from = self.kernel.scalar(*a);
                let a = self.value(*a);
                self.cast(from, scalar, a)
            }
            Op::Bitcast(a) => {
                let from = self.kernel.scalar(*a);
                let a = self.value(*a);
                self.bitcast(from, scalar, a)
            }
            Op::Dot4 { signed, a, b } => self.dot4(*signed, *a, *b),
            Op::Load(address) => self.load(address, scalar),
            Op::LoadLocal { id, index } => {
                let place = self.element(StorageClass::Function, self.locals[id.0 as usize], *index, scalar);
                self.result(Code::Load, ty, &[place])
            }
            Op::LoadShared { id, index } => {
                let (held, array) = self.shared[id.0 as usize];
                let place = self.element(StorageClass::Workgroup, array, Some(*index), held);
                let ty = self.scalar_type(held);
                let value = self.result(Code::Load, ty, &[vec![place], self.visible(None)].concat());
                self.bitcast(held, scalar, value)
            }
            Op::Subgroup(op, a) => self.reduce(scalar, *op, *a),
            Op::Shuffle(a, lane) => {
                self.capability(Capability::GroupNonUniformShuffle);
                let operands = [self.word(Scope::Subgroup as u32), self.value(*a), self.value(*lane)];
                self.result(Code::GroupNonUniformShuffle, ty, &operands)
            }
            Op::Any(a) | Op::All(a) => {
                self.capability(Capability::GroupNonUniformVote);
                let code = if matches!(op, Op::Any(_)) { Code::GroupNonUniformAny } else { Code::GroupNonUniformAll };
                let operands = [self.word(Scope::Subgroup as u32), self.value(*a)];
                self.result(code, ty, &operands)
            }
            Op::Atomic { .. } | Op::CompareExchange { .. } => self.atomic(op, id),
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

    fn load(&mut self, address: &Address, scalar: Scalar) -> ID {
        let ty = self.scalar_type(scalar);
        match address.bound {
            None => {
                let place = self.place(address);
                self.load_from(place, scalar, address.stride)
            }
            Some(bound) => {
                // Without a branch, so that loads need not wait for each
                // other: outside, element 0 is read and not used.
                let (bool, word) = (self.scalar_type(Scalar::Bool), self.scalar_type(Scalar::U32));
                let (index, bound, zero) = (self.value(address.index), self.value(bound), self.word(0));
                let inside = self.result(Code::ULessThan, bool, &[index, bound]);
                let index = self.result(Code::Select, word, &[inside, index, zero]);
                let place = self.place_of(address, index);
                let value = self.load_from(place, scalar, address.stride);
                let zero = self.null(ty);
                self.result(Code::Select, ty, &[inside, value, zero])
            }
        }
    }

    /// What the lanes of a subgroup make of their values together.
    fn reduce(&mut self, scalar: Scalar, op: SubgroupOp, a: ValueID) -> ID {
        let ty = self.scalar_type(scalar);
        self.capability(Capability::GroupNonUniformArithmetic);
        let (float, signed) = (scalar.is_float(), scalar.is_signed());
        let code = match op {
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd if float => Code::GroupNonUniformFAdd,
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => Code::GroupNonUniformIAdd,
            SubgroupOp::Mul if float => Code::GroupNonUniformFMul,
            SubgroupOp::Mul => Code::GroupNonUniformIMul,
            SubgroupOp::Min if float => Code::GroupNonUniformFMin,
            SubgroupOp::Min if signed => Code::GroupNonUniformSMin,
            SubgroupOp::Min => Code::GroupNonUniformUMin,
            SubgroupOp::Max if float => Code::GroupNonUniformFMax,
            SubgroupOp::Max if signed => Code::GroupNonUniformSMax,
            SubgroupOp::Max => Code::GroupNonUniformUMax,
            SubgroupOp::And => Code::GroupNonUniformBitwiseAnd,
            SubgroupOp::Or => Code::GroupNonUniformBitwiseOr,
            SubgroupOp::Xor => Code::GroupNonUniformBitwiseXor,
        };
        let operation = match op {
            SubgroupOp::ExclusiveAdd => GroupOperation::ExclusiveScan,
            SubgroupOp::InclusiveAdd => GroupOperation::InclusiveScan,
            _ => GroupOperation::Reduce,
        };
        let operands = [self.word(Scope::Subgroup as u32), operation as u32, self.value(a)];
        self.result(code, ty, &operands)
    }

    fn builtin(&mut self, builtin: Builtin) -> ID {
        let word = self.scalar_type(Scalar::U32);
        let size = self.kernel.workgroup;
        match builtin {
            Builtin::LocalID(axis) => match self.local_index {
                None => self.builtin_input(BuiltIn::LocalInvocationId, Some(axis)),
                Some(index) => {
                    let below = self.word(size[..axis as usize].iter().product());
                    let width = self.word(size[axis as usize]);
                    let index = self.result(Code::UDiv, word, &[index, below]);
                    self.result(Code::UMod, word, &[index, width])
                }
            },
            Builtin::GroupID(axis) => self.builtin_input(BuiltIn::WorkgroupId, Some(axis)),
            Builtin::GroupCount(axis) => self.builtin_input(BuiltIn::NumWorkgroups, Some(axis)),
            Builtin::Lane => self.builtin_input(BuiltIn::SubgroupLocalInvocationId, None),
            Builtin::SubgroupSize => self.builtin_input(BuiltIn::SubgroupSize, None),
            Builtin::SubgroupID => self.builtin_input(BuiltIn::SubgroupId, None),
            Builtin::SubgroupCount => self.builtin_input(BuiltIn::NumSubgroups, None),
            Builtin::VertexIndex => self.builtin_input(BuiltIn::VertexIndex, None),
            Builtin::InstanceIndex => self.builtin_input(BuiltIn::InstanceIndex, None),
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
            BinaryOp::Rem | BinaryOp::Pow | BinaryOp::Atan2 => unreachable!("this target uses Mibri's own functions"),
        };
        let result = self.result(code, ty, &[a, b]);
        if float {
            // Kernels say themselves what may be contracted.
            self.decorate(result, Decoration::NoContraction, &[]);
        }
        result
    }

    fn compare(&mut self, of: Scalar, op: CompareOp, a: ID, b: ID) -> ID {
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

    fn cast(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let ty = self.scalar_type(to);
        if from == Scalar::Bool {
            let (one, zero) = if to.is_float() {
                (self.float(to, 1.0), self.float(to, 0.0))
            } else {
                (self.integer(to, 1), self.integer(to, 0))
            };
            return self.result(Code::Select, ty, &[a, one, zero]);
        }
        if self.held(Scalar::F16) == Scalar::F32 {
            // Halves have more digits here until they are converted.
            if from == Scalar::F16 {
                let single = self.round_half(a);
                return if to == Scalar::F32 { single } else { self.cast(Scalar::F32, to, single) };
            }
            if to == Scalar::F16 {
                let single = if from == Scalar::F32 { a } else { self.cast(from, Scalar::F32, a) };
                return self.round_half(single);
            }
        }
        match (from.is_float(), to.is_float()) {
            (true, true) => self.convert_float(from, to, a),
            (false, true) if from.is_signed() => self.result(Code::ConvertSToF, ty, &[a]),
            (false, true) => self.result(Code::ConvertUToF, ty, &[a]),
            (true, false) if from == Scalar::F16 => {
                let single = self.convert_float(from, Scalar::F32, a);
                self.cast(Scalar::F32, to, single)
            }
            (true, false) => self.saturate(from, to, a),
            (false, false) if from.size() == to.size() => a,
            (false, false) if from.is_signed() => self.result(Code::SConvert, ty, &[a]),
            (false, false) => self.result(Code::UConvert, ty, &[a]),
        }
    }

    /// Converts as Rust's `as`: beyond the limits it gives the limit, for NaN
    /// zero. The conversion itself is undefined there.
    fn saturate(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let (ty, float) = (self.scalar_type(to), self.scalar_type(from));
        let (low, high) = if to.is_signed() {
            (-(1i128 << (to.bits() - 1)), (1i128 << (to.bits() - 1)) - 1)
        } else {
            (0, (1i128 << to.bits()) - 1)
        };
        // The first float beyond the limit, and the last one before.
        let beyond = (high + 1) as f64;
        let digits = if from == Scalar::F64 { 53 } else { 24 };
        let last = if to.bits() > digits { beyond - beyond / 2f64.powi(digits as i32) } else { high as f64 };
        let (least, last) = (self.float(from, low as f64), self.float(from, last));
        let bounded = self.library_call(GLOp::NMax, float, &[a, least]);
        let bounded = self.library_call(GLOp::NMin, float, &[bounded, last]);
        let code = if to.is_signed() { Code::ConvertFToS } else { Code::ConvertFToU };
        let number = self.result(code, ty, &[bounded]);
        let (beyond, highest) = (self.float(from, beyond), self.integer(to, high));
        let too_large = self.compare(from, CompareOp::Ge, a, beyond);
        let number = self.result(Code::Select, ty, &[too_large, highest, number]);
        let (is_nan, zero) = (self.compare(from, CompareOp::Ne, a, a), self.integer(to, 0));
        self.result(Code::Select, ty, &[is_nan, zero, number])
    }

    pub(super) fn bitcast(&mut self, from: Scalar, to: Scalar, a: ID) -> ID {
        let (held_from, held_to) = (self.held(from), self.held(to));
        if held_from == held_to {
            return a;
        }
        let ty = self.scalar_type(to);
        if from == Scalar::F16 && held_from == Scalar::F32 {
            let word = self.word_from_half(a);
            return self.result(Code::UConvert, ty, &[word]);
        }
        if to == Scalar::F16 && held_to == Scalar::F32 {
            let word = self.scalar_type(Scalar::U32);
            let word = self.result(Code::UConvert, word, &[a]);
            return self.half_from_word(word);
        }
        self.result(Code::Bitcast, ty, &[a])
    }
}
