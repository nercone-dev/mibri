//! Operations that compute a value from others.

use super::{CWriter, Dialect};
use crate::ir::*;

impl<'a> CWriter<'a> {
    pub(super) fn assign(&mut self, id: ValueID, op: &Op) {
        let scalar = self.kernel.scalar(id);
        let name = self.type_name(scalar);
        match op {
            Op::Atomic { op, place, value } => {
                let operation = self.atomic(*op, place, scalar, *value);
                self.guarded_atomic(id, scalar, place, &operation);
            }
            Op::CompareExchange { place, expected, value } => {
                let (space, pointer) = self.atomic_pointer(place, scalar);
                let (expected, value) = (self.value(*expected), self.value(*value));
                let operation = if self.metal() {
                    format!("mibri_compare_exchange(({space} atomic_{name}*){pointer}, {expected}, {value})")
                } else {
                    format!("mibri_compare_exchange({pointer}, {expected}, {value})")
                };
                self.guarded_atomic(id, scalar, place, &operation);
            }
            Op::Load(address) => self.load(id, scalar, address),
            _ => {
                let expression = self.expression(scalar, op);
                self.line(format!("const {name} v{} = {expression};", id.0));
            }
        }
    }

    /// Calls a function of the standard library, in `float` for `half`, which
    /// HIP's library does not take.
    fn function(&self, scalar: Scalar, name: &str, arguments: &[String]) -> String {
        if self.metal() {
            return format!("{name}({})", arguments.join(", "));
        }
        let name = match name {
            "rsqrt" if scalar != Scalar::F64 => "rsqrtf".to_owned(),
            name if scalar == Scalar::F64 => name.to_owned(),
            name => format!("{name}f"),
        };
        if scalar == Scalar::F16 {
            let arguments: Vec<_> = arguments.iter().map(|a| format!("(float){a}")).collect();
            return format!("(mibri_half){name}({})", arguments.join(", "));
        }
        format!("{name}({})", arguments.join(", "))
    }

    fn expression(&self, scalar: Scalar, op: &Op) -> String {
        let name = self.type_name(scalar);
        match op {
            Op::Constant(constant) => self.literal(*constant),
            Op::Builtin(builtin) => self.builtin(*builtin).to_owned(),
            Op::Argument(offset) => self.argument(*offset, scalar),
            Op::Unary(op, a) => self.unary(scalar, *op, &self.value(*a)),
            Op::Binary(op, a, b) => self.binary(scalar, *op, &self.value(*a), &self.value(*b)),
            Op::Compare(op, a, b) => {
                let symbol = match op {
                    CompareOp::Eq => "==",
                    CompareOp::Ne => "!=",
                    CompareOp::Lt => "<",
                    CompareOp::Le => "<=",
                    CompareOp::Gt => ">",
                    CompareOp::Ge => ">=",
                };
                format!("{} {symbol} {}", self.value(*a), self.value(*b))
            }
            Op::Select(c, a, b) => format!("{} ? {} : {}", self.value(*c), self.value(*a), self.value(*b)),
            Op::Fma(a, b, c) => {
                let (a, b, c) = (self.value(*a), self.value(*b), self.value(*c));
                let function = match (self.dialect, scalar) {
                    (Dialect::Metal, _) => "fma",
                    (_, Scalar::F16) => "__builtin_fmaf16",
                    (_, Scalar::F64) => "__builtin_fma",
                    _ => "__builtin_fmaf",
                };
                format!("{function}({a}, {b}, {c})")
            }
            Op::Cast(a) => {
                let from = self.kernel.scalar(*a);
                if from.is_float() && scalar.is_integer() {
                    format!("mibri_saturate<{name}>({})", self.value(*a))
                } else if self.metal() && from == Scalar::F32 && scalar == Scalar::F16 {
                    format!("mibri_narrow({})", self.value(*a))
                } else {
                    format!("({name}){}", self.value(*a))
                }
            }
            Op::Bitcast(a) => self.bitcast(scalar, &self.value(*a)),
            Op::Dot4 { signed, a, b } => {
                let function = if *signed { "mibri_dot4_signed" } else { "mibri_dot4_unsigned" };
                format!("{function}({}, {})", self.value(*a), self.value(*b))
            }
            Op::LoadLocal { id, index: None } => format!("l{}", id.0),
            Op::LoadLocal { id, index: Some(index) } => format!("l{}[{}]", id.0, self.value(*index)),
            Op::LoadShared { id, index } if scalar == Scalar::Bool => {
                format!("s{}[{}] != 0", id.0, self.value(*index))
            }
            Op::LoadShared { id, index } => format!("s{}[{}]", id.0, self.value(*index)),
            Op::Subgroup(op, a) => {
                let function = match op {
                    SubgroupOp::Add => "simd_sum",
                    SubgroupOp::Mul => "simd_product",
                    SubgroupOp::Min => "simd_min",
                    SubgroupOp::Max => "simd_max",
                    SubgroupOp::And => "simd_and",
                    SubgroupOp::Or => "simd_or",
                    SubgroupOp::Xor => "simd_xor",
                    SubgroupOp::ExclusiveAdd => "simd_prefix_exclusive_sum",
                    SubgroupOp::InclusiveAdd => "simd_prefix_inclusive_sum",
                };
                // The empty sum of the first lane is zero, not its negative.
                let zero = if *op == SubgroupOp::ExclusiveAdd && scalar.is_float() { " + 0" } else { "" };
                format!("{function}({}){zero}", self.value(*a))
            }
            Op::Shuffle(a, lane) if self.metal() => {
                format!("simd_shuffle({}, (ushort){})", self.value(*a), self.value(*lane))
            }
            // One lane for all, which the hardware reads at once. The other way
            // goes through the memory of the workgroup.
            Op::Shuffle(a, lane) if self.constants[lane.0 as usize].is_some() => {
                let word = self.bitcast(Scalar::I32, &self.value(*a));
                self.bitcast(scalar, &format!("__builtin_amdgcn_readlane({word}, {} % MIBRI_LANES)", self.value(*lane)))
            }
            Op::Shuffle(a, lane) => {
                let word = self.bitcast(Scalar::I32, &self.value(*a));
                self.bitcast(scalar, &format!("__shfl({word}, (int){})", self.value(*lane)))
            }
            Op::Any(a) if self.metal() => format!("simd_any({})", self.value(*a)),
            Op::All(a) if self.metal() => format!("simd_all({})", self.value(*a)),
            Op::Any(a) => format!("__ballot({}) != 0", self.value(*a)),
            Op::All(a) => format!("__ballot(!{}) == 0", self.value(*a)),
            Op::Load(_) | Op::Atomic { .. } | Op::CompareExchange { .. } => {
                unreachable!("these are statements of their own")
            }
        }
    }

    fn builtin(&self, builtin: Builtin) -> &'static str {
        if self.metal() {
            return match builtin {
                Builtin::LocalID(0) => "local_id.x",
                Builtin::LocalID(1) => "local_id.y",
                Builtin::LocalID(_) => "local_id.z",
                Builtin::GroupID(0) => "group_id.x",
                Builtin::GroupID(1) => "group_id.y",
                Builtin::GroupID(_) => "group_id.z",
                Builtin::GroupCount(0) => "group_count.x",
                Builtin::GroupCount(1) => "group_count.y",
                Builtin::GroupCount(_) => "group_count.z",
                Builtin::Lane => "lane",
                Builtin::SubgroupSize => "subgroup_size",
                Builtin::SubgroupID => "subgroup_id",
                Builtin::SubgroupCount => "subgroup_count",
                Builtin::GroupsInRow => "1u",
                Builtin::VertexIndex => "vertex_index",
                Builtin::InstanceIndex => "instance_index",
            };
        }
        match builtin {
            Builtin::LocalID(0) => "threadIdx.x",
            Builtin::LocalID(1) => "threadIdx.y",
            Builtin::LocalID(_) => "threadIdx.z",
            Builtin::GroupID(0) => "blockIdx.x",
            Builtin::GroupID(1) => "blockIdx.y",
            Builtin::GroupID(_) => "blockIdx.z",
            Builtin::GroupCount(0) => "gridDim.x",
            Builtin::GroupCount(1) => "gridDim.y",
            Builtin::GroupCount(_) => "gridDim.z",
            Builtin::Lane => "mibri_lane()",
            Builtin::SubgroupSize => "MIBRI_LANES",
            Builtin::SubgroupID => "mibri_local_index() / MIBRI_LANES",
            Builtin::SubgroupCount => "(blockDim.x * blockDim.y * blockDim.z + MIBRI_LANES - 1) / MIBRI_LANES",
            Builtin::GroupsInRow => "1u",
            Builtin::VertexIndex | Builtin::InstanceIndex => "0",
        }
    }

    fn unary(&self, scalar: Scalar, op: UnaryOp, a: &str) -> String {
        let name = self.type_name(scalar);
        let call = |function: &str| self.function(scalar, function, &[a.to_owned()]);
        match op {
            UnaryOp::Neg if scalar.is_integer() => {
                format!("({name})(({})0 - ({0}){a})", self.type_name(scalar.unsigned()))
            }
            UnaryOp::Neg => format!("-({a})"),
            UnaryOp::Not if scalar == Scalar::Bool => format!("!{a}"),
            UnaryOp::Not => format!("({name})~{a}"),
            UnaryOp::Abs if scalar.is_signed() => {
                let negative = self.unary(scalar, UnaryOp::Neg, a);
                format!("{a} < 0 ? {negative} : {a}")
            }
            UnaryOp::Abs if scalar.is_integer() => a.to_owned(),
            UnaryOp::Abs => call("fabs"),
            UnaryOp::Floor => call("floor"),
            UnaryOp::Ceil => call("ceil"),
            UnaryOp::Round => call("rint"),
            UnaryOp::Trunc => call("trunc"),
            UnaryOp::Sqrt => call("sqrt"),
            UnaryOp::Rsqrt => call("rsqrt"),
            UnaryOp::Exp => call("exp"),
            UnaryOp::Exp2 => call("exp2"),
            UnaryOp::Ln => call("log"),
            UnaryOp::Log2 => call("log2"),
            UnaryOp::Sin => call("sin"),
            UnaryOp::Cos => call("cos"),
            UnaryOp::Tanh => call("tanh"),
            UnaryOp::CountOnes => format!("mibri_count_ones({a})"),
            UnaryOp::LeadingZeros => format!("mibri_leading_zeros({a})"),
            UnaryOp::TrailingZeros => format!("mibri_trailing_zeros({a})"),
            UnaryOp::ReverseBits => format!("mibri_reverse_bits({a})"),
            UnaryOp::DerivativeX => format!("dfdx({a})"),
            UnaryOp::DerivativeY => format!("dfdy({a})"),
        }
    }

    fn binary(&self, scalar: Scalar, op: BinaryOp, a: &str, b: &str) -> String {
        let name = self.type_name(scalar);
        // Signed overflow is undefined in C; ours wraps, as unsigned does.
        let wrapping = |symbol: &str| {
            let unsigned = self.type_name(scalar.unsigned());
            format!("({name})(({unsigned}){a} {symbol} ({unsigned}){b})")
        };
        let plain = |symbol: &str| match scalar.size() {
            // C computes with small integers as `int`.
            1 | 2 if scalar.is_integer() => format!("({name})({a} {symbol} {b})"),
            _ => format!("{a} {symbol} {b}"),
        };
        let call = |function: &str| self.function(scalar, function, &[a.to_owned(), b.to_owned()]);
        match op {
            BinaryOp::Add if scalar.is_integer() => wrapping("+"),
            BinaryOp::Sub if scalar.is_integer() => wrapping("-"),
            // Two large `ushort` overflow the `int` they become.
            BinaryOp::Mul if scalar.is_integer() && scalar.size() < 4 => format!("({name})((uint){a} * (uint){b})"),
            BinaryOp::Mul if scalar.is_integer() => wrapping("*"),
            BinaryOp::Add => plain("+"),
            BinaryOp::Sub => plain("-"),
            BinaryOp::Mul => plain("*"),
            // Apple's compiler divides numbers from 2^32 - 128 on wrongly if it
            // knows them, also when it finds that out by itself. By a literal it
            // divides in another way.
            BinaryOp::Div | BinaryOp::Rem
                if self.metal()
                    && matches!(scalar, Scalar::U32 | Scalar::U64 | Scalar::I64)
                    && !b.starts_with(|first: char| first.is_ascii_digit()) =>
            {
                format!("mibri_{}({a}, {b})", if op == BinaryOp::Div { "divide" } else { "remainder" })
            }
            BinaryOp::Div => plain("/"),
            BinaryOp::Rem if scalar.is_float() => call("fmod"),
            BinaryOp::Rem => plain("%"),
            BinaryOp::Min if scalar.is_float() => call("fmin"),
            BinaryOp::Max if scalar.is_float() => call("fmax"),
            BinaryOp::Min => format!("{b} < {a} ? {b} : {a}"),
            BinaryOp::Max => format!("{a} < {b} ? {b} : {a}"),
            BinaryOp::And if scalar == Scalar::Bool => format!("{a} && {b}"),
            BinaryOp::Or if scalar == Scalar::Bool => format!("{a} || {b}"),
            BinaryOp::Xor if scalar == Scalar::Bool => format!("{a} != {b}"),
            BinaryOp::And => plain("&"),
            BinaryOp::Or => plain("|"),
            BinaryOp::Xor => plain("^"),
            BinaryOp::Shl => wrapping("<<"),
            BinaryOp::Shr => plain(">>"),
            BinaryOp::Atan2 => call("atan2"),
            BinaryOp::MulHigh if self.metal() => format!("mulhi({a}, {b})"),
            BinaryOp::MulHigh if scalar.is_signed() => format!("(int)(((mibri_long){a} * (mibri_long){b}) >> 32)"),
            BinaryOp::MulHigh => format!("(uint)(((mibri_ulong){a} * (mibri_ulong){b}) >> 32)"),
        }
    }
}
