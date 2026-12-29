//! Operations that compute a value from others.

use super::{CWriter, Dialect};
use crate::ir::*;

impl<'a> CWriter<'a> {
    /// Writes an operation and gives its value a name.
    pub(super) fn assign(&mut self, id: ValueID, op: &Op) {
        match op {
            // Constants are literals where they are used.
            Op::Constant(_) => {}
            Op::Load(address) => self.load(id, address),
            Op::Atomic { op, place, value } => self.atomic(id, *op, place, *value),
            Op::CompareExchange { place, expected, value } => self.compare_exchange(id, place, *expected, *value),
            _ => {
                let scalar = self.kernel.scalar(id);
                let expression = self.operation(scalar, op);
                self.line(format!("const {} v{} = {expression};", self.type_name(scalar), id.0));
            }
        }
    }

    /// An operation as an expression.
    fn operation(&self, scalar: Scalar, op: &Op) -> String {
        match op {
            Op::Builtin(builtin) => self.dialect.builtin(*builtin).to_owned(),
            Op::Argument(offset) => self.dialect.argument(*offset, scalar),
            Op::Unary(op, a) => self.unary(scalar, *op, &self.value(*a)),
            Op::Binary(op, a, b) => self.binary(scalar, *op, &self.value(*a), &self.value(*b)),
            Op::Compare(op, a, b) => self.compare(*op, *a, *b),
            Op::Select(condition, a, b) => {
                format!("{} ? {} : {}", self.value(*condition), self.value(*a), self.value(*b))
            }
            Op::Fma(a, b, c) => {
                let function = self.dialect.fma(scalar);
                format!("{function}({}, {}, {})", self.value(*a), self.value(*b), self.value(*c))
            }
            Op::Cast(a) => self.cast(scalar, *a),
            Op::Bitcast(a) => self.bitcast(scalar, *a),
            Op::Dot4 { signed, a, b } => {
                let function = if *signed { "mibri_dot4_signed" } else { "mibri_dot4_unsigned" };
                format!("{function}({}, {})", self.value(*a), self.value(*b))
            }
            Op::LoadLocal { id, index } => self.load_local(*id, *index),
            Op::LoadShared { id, index } => self.load_shared(scalar, *id, *index),
            Op::Subgroup(op, a) => self.reduce(scalar, *op, *a),
            Op::Shuffle(a, lane) => self.shuffle(scalar, *a, *lane),
            Op::Any(a) => self.vote(true, *a),
            Op::All(a) => self.vote(false, *a),
            Op::Constant(_) | Op::Load(_) | Op::Atomic { .. } | Op::CompareExchange { .. } => {
                unreachable!("these are no expressions")
            }
        }
    }

    fn unary(&self, scalar: Scalar, op: UnaryOp, a: &str) -> String {
        let name = self.type_name(scalar);
        let call = |function: &str| self.dialect.call(scalar, function, &[a]);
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
        let call = |function: &str| self.dialect.call(scalar, function, &[a, b]);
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
            // knows them, also when it finds that out by itself. Division by a
            // literal works in another way and is right.
            BinaryOp::Div | BinaryOp::Rem
                if self.dialect == Dialect::Metal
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
            BinaryOp::MulHigh if self.dialect == Dialect::Metal => format!("mulhi({a}, {b})"),
            BinaryOp::MulHigh if scalar.is_signed() => format!("(int)(((mibri_long){a} * (mibri_long){b}) >> 32)"),
            BinaryOp::MulHigh => format!("(uint)(((mibri_ulong){a} * (mibri_ulong){b}) >> 32)"),
        }
    }
    fn compare(&self, op: CompareOp, a: ValueID, b: ValueID) -> String {
        let symbol = match op {
            CompareOp::Eq => "==",
            CompareOp::Ne => "!=",
            CompareOp::Lt => "<",
            CompareOp::Le => "<=",
            CompareOp::Gt => ">",
            CompareOp::Ge => ">=",
        };
        format!("{} {symbol} {}", self.value(a), self.value(b))
    }
}
