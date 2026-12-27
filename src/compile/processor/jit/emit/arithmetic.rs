//! Operations that compute a value from others.

use super::super::super::analysis::Shape;
use super::super::super::{Frame, JITCode};
use super::host::Host;
use super::{Data, Emitter, Width};
use crate::ir::*;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::V128Imm;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Signature, Type, Value, types};
use std::mem::offset_of;

impl<'a, 'b> Emitter<'a, 'b> {
    /// Calls a function of the library whose arguments have one type, and which
    /// gives a `result`.
    pub(super) fn call_host(&mut self, address: usize, arguments: &[Value], result: Type) -> Value {
        let ty = self.b.func.dfg.value_type(arguments[0]);
        let mut signature = Signature::new(self.call);
        signature.params.extend(arguments.iter().map(|_| AbiParam::new(ty)));
        signature.returns.push(AbiParam::new(result));
        let signature = self.b.import_signature(signature);
        let address = self.b.ins().iconst(types::I64, address as i64);
        let call = self.b.ins().call_indirect(signature, address, arguments);
        self.b.inst_results(call)[0]
    }

    /// Bytes of `a` (0 to 15) and `b` (16 to 31), as a vector like `a`.
    pub(super) fn shuffle_bytes(&mut self, a: Value, b: Value, bytes: &[u8]) -> Value {
        let ty = self.b.func.dfg.value_type(a);
        let (a, b) = (self.retype(a, types::I8X16), self.retype(b, types::I8X16));
        let mask = self.b.func.dfg.immediates.push(V128Imm::from(bytes).into());
        let out = self.b.ins().shuffle(a, b, mask);
        self.retype(out, ty)
    }

    pub(super) fn operation(&mut self, id: ValueID, op: &Op) -> Data {
        let scalar = self.kernel.scalar(id);
        match op {
            Op::Load(address) => return self.load(address, scalar),
            Op::LoadLocal { id, index } => return self.load_local(*id, *index),
            Op::LoadShared { id, index } => return self.load_shared(*id, *index),
            Op::Atomic { op, place, value } => return self.atomic(id, *op, place, *value),
            Op::CompareExchange { place, expected, value } => {
                return self.compare_exchange(id, place, *expected, *value);
            }
            Op::Builtin(builtin) => return self.builtin(id, *builtin),
            Op::Argument(offset) => {
                let place = self.b.ins().iadd_imm_s(self.arguments, *offset as i64);
                return Data::Uniform(self.load_scalar(scalar, place));
            }
            Op::AddressOf(index) => {
                return match self.parameters[*index as usize] {
                    Some(pointer) => Data::Uniform(pointer),
                    None => unreachable!("the parameter is a buffer"),
                };
            }
            Op::Subgroup(op @ (SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd), a) => {
                let parts = self.varying(*a);
                return Data::Varying(self.scan(*op, scalar, &parts));
            }
            Op::Subgroup(op, a) => {
                let parts = self.varying(*a);
                return Data::Uniform(self.reduce(*op, scalar, &parts));
            }
            Op::Shuffle(a, lane) => return self.shuffle(scalar, *a, *lane),
            Op::Any(a) | Op::All(a) => {
                let is_any = matches!(op, Op::Any(_));
                let mask = self.varying(*a);
                let active = self.active_mask();
                let selected = if is_any { self.both(&active, &mask) } else { self.without(&active, &mask) };
                let any = self.any(&selected);
                return Data::Uniform(if is_any { any } else { self.b.ins().bxor_imm_s(any, 1) });
            }
            _ => {}
        }
        match self.analysis.shape(id) {
            Shape::Uniform => Data::Uniform(self.compute(Width::Scalar, scalar, op)[0]),
            Shape::Linear(step) => Data::Linear(self.compute(Width::Scalar, scalar, op)[0], step),
            Shape::Varying => Data::Varying(self.compute(Width::Vector, scalar, op)),
        }
    }

    fn builtin(&mut self, id: ValueID, builtin: Builtin) -> Data {
        let load = |this: &mut Self, offset: usize, axis: u8| {
            let flags = MemFlagsData::trusted();
            let offset = offset + axis as usize * 4;
            Data::Uniform(this.b.ins().load(types::I32, flags, this.frame, offset as i32))
        };
        let size = self.kernel.workgroup;
        match builtin {
            Builtin::GroupID(axis) => load(self, offset_of!(Frame, group), axis),
            Builtin::GroupCount(axis) => load(self, offset_of!(Frame, count), axis),
            Builtin::SubgroupID => load(self, offset_of!(Frame, subgroup), 0),
            Builtin::Lane => Data::Linear(self.b.ins().iconst(types::I32, 0), 1),
            Builtin::SubgroupSize => Data::Uniform(self.b.ins().iconst(types::I32, self.lanes as i64)),
            Builtin::SubgroupCount => {
                let count = size.iter().product::<u32>().div_ceil(self.lanes);
                Data::Uniform(self.b.ins().iconst(types::I32, count as i64))
            }
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
            Builtin::LocalID(axis) => {
                let below: u32 = size[..axis as usize].iter().product();
                let width = size[axis as usize];
                let position = |this: &mut Self, index: Value| {
                    let index = this.b.ins().udiv_imm_u(index, below as i64);
                    this.b.ins().urem_imm_u(index, width as i64)
                };
                match self.analysis.shape(id) {
                    Shape::Uniform => Data::Uniform(position(self, self.first)),
                    Shape::Linear(step) => Data::Linear(position(self, self.first), step),
                    Shape::Varying => {
                        let index = self.lane_numbers(self.first, 1);
                        if below.is_power_of_two() && width.is_power_of_two() {
                            let mask = self.b.ins().iconst(types::I32, width as i64 - 1);
                            let mask = self.b.ins().splat(types::I32X4, mask);
                            let parts = index.iter().map(|index| {
                                let index = self.b.ins().ushr_imm_s(*index, below.trailing_zeros() as i64);
                                self.b.ins().band(index, mask)
                            });
                            return Data::Varying(parts.collect());
                        }
                        let operands: &[(Scalar, &[Value])] = &[(Scalar::U32, &index)];
                        Data::Varying(self.lane_by_lane(Scalar::U32, operands, |this, i| position(this, i[0])))
                    }
                }
            }
        }
    }

    /// Computes a pure operation with scalars or with vectors.
    fn compute(&mut self, width: Width, scalar: Scalar, op: &Op) -> Vec<Value> {
        match op {
            Op::Unary(op, a) => {
                let a = self.operand(width, *a);
                self.unary(width, scalar, *op, &a)
            }
            Op::Binary(op, a, b) => {
                let shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
                if let (true, Width::Vector, Some(amount)) = (shift, width, self.uniform(*b)) {
                    // Vectors are shifted by one amount for all lanes.
                    let a = self.varying(*a);
                    return a.iter().map(|a| self.shift(scalar, *op, *a, amount)).collect();
                }
                let is_division = matches!(op, BinaryOp::Div | BinaryOp::Rem) && scalar == Scalar::U32;
                if is_division
                    && width == Width::Vector
                    && let Some(divisor) = self.analysis.constant(*b).map(|b| b.bits as u32)
                    && divisor > 1
                {
                    let a = self.varying(*a);
                    return a.iter().map(|a| self.divide_by(*a, divisor, *op == BinaryOp::Rem)).collect();
                }
                let (a, b) = (self.operand(width, *a), self.operand(width, *b));
                self.binary(width, scalar, *op, &a, &b)
            }
            Op::Compare(op, a, b) => {
                let of = self.kernel.scalar(*a);
                let (a, b) = (self.operand(width, *a), self.operand(width, *b));
                match width {
                    Width::Scalar => vec![self.compare_scalars(of, *op, a[0], b[0])],
                    Width::Vector => self.compare_vectors(of, *op, &a, &b),
                }
            }
            Op::Select(condition, a, b) => {
                if width == Width::Scalar {
                    let condition = self.leading(*condition);
                    let (a, b) = (self.leading(*a), self.leading(*b));
                    return vec![self.b.ins().select(condition, a, b)];
                }
                let mask = self.varying(*condition);
                let (a, b) = (self.varying(*a), self.varying(*b));
                self.blend(scalar, &mask, &a, &b)
            }
            Op::Fma(a, b, c) => {
                let [a, b, c] = [a, b, c].map(|v| self.operand(width, *v));
                if JITCode::has_fma() {
                    return (0..a.len()).map(|i| self.b.ins().fma(a[i], b[i], c[i])).collect();
                }
                let address =
                    if scalar == Scalar::F64 { Host::fma64 as *const () } else { Host::fma32 as *const () } as usize;
                self.on_host(width, scalar, address, &[&a, &b, &c])
            }
            Op::Cast(a) => {
                let from = self.kernel.scalar(*a);
                let mut operand = self.operand(width, *a);
                if from == Scalar::F16 && !self.is_rounded(*a) {
                    operand = operand.iter().map(|value| self.round_half(width, *value)).collect();
                }
                // Numbers with a sign become floats at once on every processor,
                // those without in eight steps on x86.
                let from = if from == Scalar::U32 && self.is_below_sign(*a, 4) { Scalar::I32 } else { from };
                self.cast(width, from, scalar, &operand)
            }
            Op::Bitcast(a) => {
                let from = self.kernel.scalar(*a);
                let a = self.operand(width, *a);
                a.iter().map(|a| self.reinterpret(width, from, scalar, *a)).collect()
            }
            Op::Dot4 { signed, a, b } => {
                // The product is the same with the small bytes first.
                let (small, other) = if self.has_small_bytes(*b, 4) { (*b, *a) } else { (*a, *b) };
                let is_small = self.has_small_bytes(small, 4);
                let (a, b) = (self.varying(small), self.varying(other));
                let parts: Vec<_> = a.iter().zip(&b).map(|(a, b)| self.dot4(*signed, is_small, *a, *b)).collect();
                match width {
                    Width::Scalar => vec![self.b.ins().extractlane(parts[0], 0)],
                    Width::Vector => parts,
                }
            }
            _ => unreachable!("not a pure operation"),
        }
    }

    /// Divides a vector of `u32` by a number from 2 on, or gives what is left. There
    /// are no vector instructions for this: it is multiplied by the inverse
    /// (Granlund and Montgomery, Division by Invariant Integers using
    /// Multiplication, 1994).
    fn divide_by(&mut self, value: Value, divisor: u32, is_rest: bool) -> Value {
        // The divisor lies above 2^(bits - 1), and at or below 2^bits. The inverse has a
        // bit more than fits, which stands for the sum below.
        let bits = u32::BITS - (divisor - 1).leading_zeros();
        let inverse = ((((1u64 << bits) - divisor as u64) << 32) / divisor as u64 + 1) as u32;
        let inverse = self.b.ins().iconst(types::I32, inverse as i64);
        let inverse = self.b.ins().splat(types::I32X4, inverse);
        let product = self.binary_part(Width::Vector, Scalar::U32, BinaryOp::MulHigh, inverse, value);
        let rest = self.b.ins().isub(value, product);
        let half = self.b.ins().ushr_imm_s(rest, 1);
        let sum = self.b.ins().iadd(product, half);
        let quotient = self.b.ins().ushr_imm_s(sum, bits as i64 - 1);
        if !is_rest {
            return quotient;
        }
        let divisor = self.b.ins().iconst(types::I32, divisor as i64);
        let divisor = self.b.ins().splat(types::I32X4, divisor);
        let whole = self.b.ins().imul(quotient, divisor);
        self.b.ins().isub(value, whole)
    }

    fn on_host(&mut self, width: Width, scalar: Scalar, address: usize, operands: &[&[Value]]) -> Vec<Value> {
        let result = Self::scalar_type(scalar);
        if width == Width::Scalar {
            let operands: Vec<_> = operands.iter().map(|o| o[0]).collect();
            return vec![self.call_host(address, &operands, result)];
        }
        let operands: Vec<_> = operands.iter().map(|o| (scalar, *o)).collect();
        self.lane_by_lane(scalar, &operands, |this, operands| this.call_host(address, operands, result))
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
        let on_bits =
            matches!(op, UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros | UnaryOp::ReverseBits);
        if on_bits {
            let compute = |this: &mut Self, a: Value| match op {
                UnaryOp::CountOnes => this.b.ins().popcnt(a),
                UnaryOp::LeadingZeros => this.b.ins().clz(a),
                UnaryOp::TrailingZeros => this.b.ins().ctz(a),
                _ => this.b.ins().bitrev(a),
            };
            return match width {
                Width::Scalar => vec![compute(self, a[0])],
                Width::Vector => self.lane_by_lane(scalar, &[(scalar, a)], |this, a| compute(this, a[0])),
            };
        }
        if let Some(function) = Host::unary(op) {
            return self.on_host(width, scalar, function as *const () as usize, &[a]);
        }
        let float = scalar.is_float();
        a.iter()
            .map(|a| {
                let a = *a;
                match op {
                    UnaryOp::Neg if float => self.b.ins().fneg(a),
                    UnaryOp::Neg => {
                        let negated = self.b.ins().ineg(a);
                        self.wrap(scalar, negated)
                    }
                    UnaryOp::Not if scalar == Scalar::Bool && width == Width::Scalar => self.b.ins().bxor_imm_s(a, 1),
                    UnaryOp::Not => {
                        let inverted = self.b.ins().bnot(a);
                        self.wrap(scalar, inverted)
                    }
                    UnaryOp::Abs if float => self.b.ins().fabs(a),
                    UnaryOp::Abs if scalar.is_signed() => {
                        let size = self.b.ins().iabs(a);
                        self.wrap(scalar, size)
                    }
                    UnaryOp::Abs => a,
                    UnaryOp::Floor => self.b.ins().floor(a),
                    UnaryOp::Ceil => self.b.ins().ceil(a),
                    UnaryOp::Round => self.b.ins().nearest(a),
                    UnaryOp::Trunc => self.b.ins().trunc(a),
                    UnaryOp::Sqrt => self.b.ins().sqrt(a),
                    UnaryOp::Rsqrt => {
                        let root = self.b.ins().sqrt(a);
                        let one = self.constant(Constant::float(scalar, 1.0));
                        let one = if width == Width::Vector {
                            self.b.ins().splat(Self::vector_type(scalar), one)
                        } else {
                            one
                        };
                        self.b.ins().fdiv(one, root)
                    }
                    UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                        unreachable!("derivatives of kernels are made of shuffles")
                    }
                    _ => unreachable!("handled above"),
                }
            })
            .collect()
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

    pub(super) fn binary(
        &mut self,
        width: Width,
        scalar: Scalar,
        op: BinaryOp,
        a: &[Value],
        b: &[Value],
    ) -> Vec<Value> {
        let host = match (op, scalar) {
            (BinaryOp::Rem, Scalar::F64) => Some(Host::rem64 as *const ()),
            (BinaryOp::Rem, s) if s.is_float() => Some(Host::rem32 as *const ()),
            (BinaryOp::Pow, _) => Some(Host::pow as *const ()),
            (BinaryOp::Atan2, _) => Some(Host::atan2 as *const ()),
            _ => None,
        };
        if let Some(address) = host {
            return self.on_host(width, scalar, address as usize, &[a, b]);
        }
        let one_by_one = match op {
            BinaryOp::Div | BinaryOp::Rem => scalar.is_integer(),
            BinaryOp::Shl | BinaryOp::Shr => true,
            BinaryOp::Min | BinaryOp::Max => scalar.is_integer() && Self::is_wide(scalar),
            _ => false,
        };
        if one_by_one && width == Width::Vector {
            let operands: &[(Scalar, &[Value])] = &[(scalar, a), (scalar, b)];
            return self
                .lane_by_lane(scalar, operands, |this, v| this.binary_part(Width::Scalar, scalar, op, v[0], v[1]));
        }
        a.iter().zip(b).map(|(a, b)| self.binary_part(width, scalar, op, *a, *b)).collect()
    }

    /// One scalar or one vector of an operation.
    pub(super) fn binary_part(&mut self, width: Width, scalar: Scalar, op: BinaryOp, a: Value, b: Value) -> Value {
        let float = scalar.is_float();
        let signed = scalar.is_signed();
        let result = match op {
            BinaryOp::Add if float => return self.b.ins().fadd(a, b),
            BinaryOp::Sub if float => return self.b.ins().fsub(a, b),
            BinaryOp::Mul if float => return self.b.ins().fmul(a, b),
            BinaryOp::Div if float => return self.b.ins().fdiv(a, b),
            BinaryOp::Min | BinaryOp::Max if float => {
                let order = if op == BinaryOp::Min { FloatCC::LessThan } else { FloatCC::GreaterThan };
                let mut first = self.b.ins().fcmp(order, a, b);
                let unordered = self.b.ins().fcmp(FloatCC::Unordered, b, b);
                first = self.b.ins().bor(first, unordered);
                if width == Width::Scalar {
                    return self.b.ins().select(first, a, b);
                }
                let mask = self.retype(first, Self::vector_type(scalar));
                return self.b.ins().bitselect(mask, a, b);
            }
            BinaryOp::Add => self.b.ins().iadd(a, b),
            BinaryOp::Sub => self.b.ins().isub(a, b),
            BinaryOp::Mul => self.b.ins().imul(a, b),
            BinaryOp::Div if signed => self.b.ins().sdiv(a, b),
            BinaryOp::Div => self.b.ins().udiv(a, b),
            BinaryOp::Rem if signed => self.b.ins().srem(a, b),
            BinaryOp::Rem => self.b.ins().urem(a, b),
            BinaryOp::Min if signed => self.b.ins().smin(a, b),
            BinaryOp::Min => self.b.ins().umin(a, b),
            BinaryOp::Max if signed => self.b.ins().smax(a, b),
            BinaryOp::Max => self.b.ins().umax(a, b),
            BinaryOp::And => self.b.ins().band(a, b),
            BinaryOp::Or => self.b.ins().bor(a, b),
            BinaryOp::Xor => self.b.ins().bxor(a, b),
            BinaryOp::Shl | BinaryOp::Shr => return self.shift(scalar, op, a, b),
            BinaryOp::MulHigh if width == Width::Scalar => {
                let wide = |this: &mut Self, v: Value| {
                    if signed { this.b.ins().sextend(types::I64, v) } else { this.b.ins().uextend(types::I64, v) }
                };
                let (a, b) = (wide(self, a), wide(self, b));
                let product = self.b.ins().imul(a, b);
                let high = self.b.ins().ushr_imm_s(product, 32);
                self.b.ins().ireduce(types::I32, high)
            }
            BinaryOp::MulHigh => {
                let mut halves = [a, b].map(|v| {
                    if signed {
                        [self.b.ins().swiden_low(v), self.b.ins().swiden_high(v)]
                    } else {
                        [self.b.ins().uwiden_low(v), self.b.ins().uwiden_high(v)]
                    }
                });
                for i in 0..2 {
                    halves[0][i] = self.b.ins().imul(halves[0][i], halves[1][i]);
                }
                let bytes = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31];
                let high = self.shuffle_bytes(halves[0][0], halves[0][1], &bytes);
                self.retype(high, types::I32X4)
            }
            BinaryOp::Pow | BinaryOp::Atan2 => unreachable!("these are functions of the host"),
        };
        self.wrap(scalar, result)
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

    const fn integer_order(op: CompareOp, signed: bool) -> IntCC {
        match (op, signed) {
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

    pub(super) fn compare_vectors(&mut self, scalar: Scalar, op: CompareOp, a: &[Value], b: &[Value]) -> Vec<Value> {
        let masks: Vec<_> = a.iter().zip(b).map(|(a, b)| self.compare_part(scalar, op, *a, *b)).collect();
        if !Self::is_wide(scalar) {
            return masks;
        }
        self.narrow(&masks)
    }

    fn compare_part(&mut self, scalar: Scalar, op: CompareOp, a: Value, b: Value) -> Value {
        if scalar.is_float() {
            return self.b.ins().fcmp(Self::float_order(op), a, b);
        }
        if !matches!(scalar, Scalar::U64) || matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return self.b.ins().icmp(Self::integer_order(op, scalar.is_signed()), a, b);
        }
        // Processors compare 64-bit lanes as signed numbers.
        let sign = self.b.ins().iconst(types::I64, i64::MIN);
        let sign = self.b.ins().splat(types::I64X2, sign);
        let (a, b) = (self.b.ins().bxor(a, sign), self.b.ins().bxor(b, sign));
        self.b.ins().icmp(Self::integer_order(op, true), a, b)
    }

    /// The low halves of 64-bit lanes.
    pub(super) fn narrow(&mut self, parts: &[Value]) -> Vec<Value> {
        let bytes = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
        let narrowed = parts.chunks(2).map(|pair| {
            let both = self.shuffle_bytes(pair[0], pair[1], &bytes);
            self.retype(both, types::I32X4)
        });
        narrowed.collect()
    }

    /// Whether a `U32` is known to be the same number as an `I32`.
    fn is_below_sign(&self, id: ValueID, depth: u32) -> bool {
        match self.definitions[id.0 as usize] {
            Some(Op::Constant(constant)) => constant.bits as u32 <= i32::MAX as u32,
            Some(Op::Cast(a)) => matches!(self.kernel.scalar(a), Scalar::Bool | Scalar::U8 | Scalar::U16),
            Some(Op::Binary(BinaryOp::And, a, b)) if depth > 0 => {
                self.is_below_sign(a, depth - 1) || self.is_below_sign(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Or, a, b)) if depth > 0 => {
                self.is_below_sign(a, depth - 1) && self.is_below_sign(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Shr, _, by)) => {
                matches!(self.definitions[by.0 as usize], Some(Op::Constant(by)) if !(by.bits as u32).is_multiple_of(32))
            }
            _ => false,
        }
    }

    /// Whether all bytes of a `U32` are known to be below 128.
    fn has_small_bytes(&self, id: ValueID, depth: u32) -> bool {
        match self.definitions[id.0 as usize] {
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

    /// `is_small` says that all bytes of `a` are below 128.
    fn dot4(&mut self, signed: bool, is_small: bool, a: Value, b: Value) -> Value {
        let [a, b] = [a, b].map(|v| self.retype(v, types::I8X16));
        if cfg!(target_arch = "x86_64") && signed && is_small {
            // Two products of these cannot saturate the sum of 16 bits.
            let pairs = self.b.ins().x86_pmaddubsw(b, a);
            let (low, high) = (self.b.ins().swiden_low(pairs), self.b.ins().swiden_high(pairs));
            return self.b.ins().iadd_pairwise(low, high);
        }
        let [a, b] = [a, b].map(|v| {
            if signed {
                [self.b.ins().swiden_low(v), self.b.ins().swiden_high(v)]
            } else {
                [self.b.ins().uwiden_low(v), self.b.ins().uwiden_high(v)]
            }
        });
        let sums = std::array::from_fn::<_, 2, _>(|i| {
            if cfg!(target_arch = "x86_64") {
                // What `pmaddwd` does. Bytes are positive in 16 bits, too.
                let [low, high] = [false, true].map(|is_high| {
                    let [a, b] = [a[i], b[i]]
                        .map(|v| if is_high { self.b.ins().swiden_high(v) } else { self.b.ins().swiden_low(v) });
                    self.b.ins().imul(a, b)
                });
                return self.b.ins().iadd_pairwise(low, high);
            }
            let products = self.b.ins().imul(a[i], b[i]);
            let (low, high) = if signed {
                (self.b.ins().swiden_low(products), self.b.ins().swiden_high(products))
            } else {
                (self.b.ins().uwiden_low(products), self.b.ins().uwiden_high(products))
            };
            self.b.ins().iadd_pairwise(low, high)
        });
        self.b.ins().iadd_pairwise(sums[0], sums[1])
    }
}
