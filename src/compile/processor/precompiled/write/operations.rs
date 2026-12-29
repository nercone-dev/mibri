//! Operations that compute a value from others.

use super::function::LaneFunction;
use super::{Data, RustWriter};
use crate::compile::processor::analysis::Shape;
use crate::ir::*;

impl<'a> RustWriter<'a> {
    /// What an operation gives. With a single lane nothing varies: a row of it is one value.
    pub(super) fn operation(&mut self, id: ValueID, op: &Op) -> Data {
        match self.operation_of_lanes(id, op) {
            Data::Varying(row) if self.lanes == 1 => Data::Uniform(Self::lane(self.kernel.scalar(id), &row, "0")),
            data => data,
        }
    }

    fn operation_of_lanes(&mut self, id: ValueID, op: &Op) -> Data {
        let scalar = self.kernel.scalar(id);
        match op {
            Op::Load(address) => self.load(id, address, scalar),
            Op::LoadLocal { id, index } => self.load_local(*id, *index),
            Op::LoadShared { id, index } => self.load_shared(*id, *index),
            Op::Atomic { op, place, value } => self.atomic(id, *op, place, *value),
            Op::CompareExchange { place, expected, value } => self.compare_exchange(id, place, *expected, *value),
            Op::Builtin(builtin) => self.builtin(id, *builtin),
            Op::Argument(offset) => self.argument(*offset, scalar),
            Op::Subgroup(op @ (SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd), a) => {
                Data::Varying(self.scan(*op, scalar, &self.row(*a)))
            }
            Op::Subgroup(op, a) => Data::Uniform(self.reduce(*op, scalar, &self.row(*a))),
            Op::Shuffle(a, lane) => self.shuffle(*a, *lane),
            Op::Any(a) => self.vote(true, *a),
            Op::All(a) => self.vote(false, *a),
            _ => match self.divergence.shape(id) {
                Shape::Uniform => Data::Uniform(self.compute(false, id, op)),
                Shape::Linear(step) => Data::Linear(self.compute(false, id, op), step),
                Shape::Varying => Data::Varying(self.compute(true, id, op)),
            },
        }
    }

    /// Computes a pure operation for one lane or a row.
    fn compute(&self, is_row: bool, id: ValueID, op: &Op) -> String {
        let scalar = self.kernel.scalar(id);
        // (Rows have an order of their own already: a sum in each lane.)
        let is_free = !is_row && self.free.contains(&id);
        let call = |function: LaneFunction, operands: &[ValueID]| {
            let operands: Vec<_> = operands.iter().map(|id| self.operand(is_row, *id)).collect();
            function.call(is_row, &operands)
        };
        match op {
            Op::Unary(UnaryOp::Not, a) if scalar == Scalar::Bool && !is_row => format!("!{}", self.leading(*a)),
            Op::Unary(op, a) => call(Self::unary(scalar, *op), &[*a]),
            Op::Binary(op, a, b) if scalar == Scalar::Bool && !is_row => {
                let operator = match op {
                    BinaryOp::And => "&",
                    BinaryOp::Or => "|",
                    _ => "^",
                };
                format!("({} {operator} {})", self.leading(*a), self.leading(*b))
            }
            Op::Binary(op, a, b) if is_free => call(Self::freely(scalar, *op), &[*a, *b]),
            Op::Binary(op, a, b) => call(Self::binary(scalar, *op), &[*a, *b]),
            Op::Compare(op, a, b) => self.compare(is_row, *op, *a, *b),
            Op::Select(condition, a, b) => {
                let [condition, a, b] = [condition, a, b].map(|id| self.operand(is_row, *id));
                if is_row {
                    format!("V::select({condition}, {a}, {b})")
                } else {
                    format!("if {condition} {{ {a} }} else {{ {b} }}")
                }
            }
            Op::Fma(a, b, c) => {
                let name = if is_free { "fma_freely" } else { "fma" };
                call(LaneFunction::Float { ty: Self::lane_type(scalar), name }, &[*a, *b, *c])
            }
            Op::Cast(a) => self.cast(is_row, scalar, *a),
            Op::Bitcast(a) => self.bitcast(is_row, self.kernel.scalar(*a), scalar, &self.operand(is_row, *a)),
            Op::Dot4 { signed, a, b } => {
                let function = if *signed { "Word::dot4_signed" } else { "Word::dot4_unsigned" };
                call(LaneFunction::Named(function), &[*a, *b])
            }
            _ => unreachable!("not a pure operation"),
        }
    }

    fn unary(scalar: Scalar, op: UnaryOp) -> LaneFunction {
        let ty = Self::lane_type(scalar);
        let number = |name| LaneFunction::Number { ty, name };
        let integer = |name| LaneFunction::Integer { ty, name };
        let float = |name| LaneFunction::Float { ty, name };
        match op {
            UnaryOp::Neg => number("neg"),
            UnaryOp::Abs => number("abs"),
            UnaryOp::Not => integer("not"),
            UnaryOp::CountOnes => integer("count_ones"),
            UnaryOp::LeadingZeros => integer("leading_zeros"),
            UnaryOp::TrailingZeros => integer("trailing_zeros"),
            UnaryOp::ReverseBits => integer("reverse_bits"),
            UnaryOp::Floor => float("floor"),
            UnaryOp::Ceil => float("ceil"),
            UnaryOp::Round => float("round"),
            UnaryOp::Trunc => float("trunc"),
            UnaryOp::Sqrt => float("sqrt"),
            UnaryOp::Rsqrt => float("rsqrt"),
            UnaryOp::Exp => LaneFunction::Named("Word::exp"),
            UnaryOp::Exp2 => LaneFunction::Named("Word::exp2"),
            UnaryOp::Ln => LaneFunction::Named("Word::ln"),
            UnaryOp::Log2 => LaneFunction::Named("Word::log2"),
            UnaryOp::Sin => LaneFunction::Named("Word::sin"),
            UnaryOp::Cos => LaneFunction::Named("Word::cos"),
            UnaryOp::Tanh => LaneFunction::Named("Word::tanh"),
            UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                unreachable!("derivatives of kernels are made of shuffles")
            }
        }
    }

    pub(super) fn binary(scalar: Scalar, op: BinaryOp) -> LaneFunction {
        let ty = Self::lane_type(scalar);
        let number = |name| LaneFunction::Number { ty, name };
        let integer = |name| LaneFunction::Integer { ty, name };
        match op {
            BinaryOp::Add => number("add"),
            BinaryOp::Sub => number("sub"),
            BinaryOp::Mul => number("mul"),
            BinaryOp::Div => number("div"),
            BinaryOp::Rem => number("rem"),
            BinaryOp::Min => number("min"),
            BinaryOp::Max => number("max"),
            BinaryOp::And => integer("and"),
            BinaryOp::Or => integer("or"),
            BinaryOp::Xor => integer("xor"),
            BinaryOp::Shl => integer("shl"),
            BinaryOp::Shr => integer("shr"),
            BinaryOp::MulHigh if scalar.is_signed() => LaneFunction::Named("Word::mul_high_signed"),
            BinaryOp::MulHigh => LaneFunction::Named("Word::mul_high_unsigned"),
            BinaryOp::Atan2 => LaneFunction::Named("Word::atan2"),
        }
    }

    /// The same for a sum of floats that the compiler may rearrange.
    fn freely(scalar: Scalar, op: BinaryOp) -> LaneFunction {
        let ty = Self::lane_type(scalar);
        match op {
            BinaryOp::Add => LaneFunction::Float { ty, name: "add_freely" },
            BinaryOp::Sub => LaneFunction::Float { ty, name: "sub_freely" },
            BinaryOp::Mul => LaneFunction::Float { ty, name: "mul_freely" },
            _ => Self::binary(scalar, op),
        }
    }

    /// Gives a `bool` or a mask.
    fn compare(&self, is_row: bool, op: CompareOp, a: ValueID, b: ValueID) -> String {
        let name = match op {
            CompareOp::Eq => "eq",
            CompareOp::Ne => "ne",
            CompareOp::Lt => "lt",
            CompareOp::Le => "le",
            CompareOp::Gt => "gt",
            CompareOp::Ge => "ge",
        };
        let scalar = self.kernel.scalar(a);
        let mut operands = [a, b].map(|id| self.operand(is_row, id));
        let mut ty = Self::lane_type(scalar);
        if scalar == Scalar::Bool {
            // As numbers: `false` is less.
            ty = "u8";
            operands = operands.map(|value| Self::stored(scalar, is_row, value));
        }
        LaneFunction::Number { ty, name }.call(is_row, &operands)
    }
}
