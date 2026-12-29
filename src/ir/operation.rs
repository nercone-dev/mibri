//! Operations: what computes a value.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Constant(Constant),
    Builtin(Builtin),
    /// A scalar in the argument block, at this byte offset.
    Argument(u32),
    Unary(UnaryOp, ValueID),
    Binary(BinaryOp, ValueID, ValueID),
    Compare(CompareOp, ValueID, ValueID),
    Select(ValueID, ValueID, ValueID),
    /// `a * b + c`, rounded once.
    Fma(ValueID, ValueID, ValueID),
    /// Converts to the type of the result as Rust's `as` does: float to
    /// integer saturates and turns NaN into zero.
    Cast(ValueID),
    /// The same bits as another type of the same size.
    Bitcast(ValueID),
    /// Dot product of four signed (or unsigned) bytes packed in two `U32`.
    Dot4 {
        signed: bool,
        a: ValueID,
        b: ValueID,
    },
    Load(Address),
    LoadLocal {
        id: LocalID,
        index: Option<ValueID>,
    },
    LoadShared {
        id: SharedID,
        index: ValueID,
    },
    Subgroup(SubgroupOp, ValueID),
    /// The value of another lane, which must be active.
    Shuffle(ValueID, ValueID),
    /// Whether any active lane has true.
    Any(ValueID),
    /// Whether all active lanes have true.
    All(ValueID),
    /// Gives the value before the operation. `Store` gives nothing useful.
    Atomic {
        op: AtomicOp,
        place: MemoryPlace,
        value: ValueID,
    },
    /// Gives the value before; it was exchanged if it equals `expected`.
    CompareExchange {
        place: MemoryPlace,
        expected: ValueID,
        value: ValueID,
    },
}

impl Op {
    /// Whether the result depends on nothing but the operands, so that the
    /// operation can be moved, merged or dropped.
    pub fn is_pure(&self) -> bool {
        match self {
            Self::Load(_)
            | Self::LoadLocal { .. }
            | Self::LoadShared { .. }
            | Self::Subgroup(..)
            | Self::Shuffle(..)
            | Self::Any(_)
            | Self::All(_)
            | Self::Atomic { .. }
            | Self::CompareExchange { .. } => false,
            Self::Unary(op, _) => !matches!(op, UnaryOp::DerivativeX | UnaryOp::DerivativeY),
            _ => true,
        }
    }

    /// Whether dropping the operation changes nothing else.
    pub fn is_removable(&self) -> bool {
        !matches!(self, Self::Atomic { .. } | Self::CompareExchange { .. })
    }

    /// Whether the lanes of a subgroup do it together, which all of them have to reach.
    pub fn is_collective(&self) -> bool {
        matches!(self, Self::Subgroup(..) | Self::Shuffle(..) | Self::Any(_) | Self::All(_))
    }

    /// Calls `f` on every operand, which it may replace.
    pub fn operands(&mut self, f: &mut dyn FnMut(&mut ValueID)) {
        match self {
            Self::Constant(_) | Self::Builtin(_) | Self::Argument(_) => {}
            Self::Unary(_, a)
            | Self::Cast(a)
            | Self::Bitcast(a)
            | Self::Subgroup(_, a)
            | Self::Any(a)
            | Self::All(a) => f(a),
            Self::Binary(_, a, b) | Self::Compare(_, a, b) | Self::Shuffle(a, b) | Self::Dot4 { a, b, .. } => {
                f(a);
                f(b);
            }
            Self::Select(a, b, c) | Self::Fma(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
            Self::Load(address) => address.operands(f),
            Self::LoadLocal { index, .. } => {
                if let Some(index) = index {
                    f(index);
                }
            }
            Self::LoadShared { index, .. } => f(index),
            Self::Atomic { place, value, .. } => {
                place.operands(f);
                f(value);
            }
            Self::CompareExchange { place, expected, value } => {
                place.operands(f);
                f(expected);
                f(value);
            }
        }
    }
}

/// What the hardware tells an invocation about itself. All are `u32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Builtin {
    /// Position of the invocation in its workgroup, per axis.
    LocalID(u8),
    /// Position of the workgroup in the dispatch, per axis.
    GroupID(u8),
    /// Workgroups in the dispatch, per axis.
    GroupCount(u8),
    /// Lane of the invocation in its subgroup.
    Lane,
    /// Lanes in a subgroup.
    SubgroupSize,
    /// Index of the subgroup in its workgroup.
    SubgroupID,
    /// Subgroups in the workgroup.
    SubgroupCount,
    /// Workgroups along x that one run goes through, from this one on. One, except where machine
    /// code for processors joins them.
    GroupsInRow,
    /// Vertex shaders: the vertex, after the index buffer.
    VertexIndex,
    /// Vertex shaders: the instance, a number of the range that is drawn.
    InstanceIndex,
}

impl Builtin {
    /// Whether it tells how invocations are spread over subgroups, or workgroups over runs.
    pub const fn is_about_subgroups(self) -> bool {
        matches!(self, Self::Lane | Self::SubgroupID | Self::SubgroupSize | Self::SubgroupCount | Self::GroupsInRow)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// Integers wrap.
    Neg,
    /// Bitwise for integers, logical for booleans.
    Not,
    /// Integers wrap at the minimum.
    Abs,
    Floor,
    Ceil,
    /// To the nearest integer, ties to even.
    Round,
    Trunc,
    Sqrt,
    Rsqrt,
    Exp,
    Exp2,
    Ln,
    Log2,
    Sin,
    Cos,
    Tanh,
    CountOnes,
    LeadingZeros,
    TrailingZeros,
    ReverseBits,
    /// Fragment shaders: the difference to the horizontal neighbour.
    DerivativeX,
    /// Fragment shaders: the difference to the vertical neighbour.
    DerivativeY,
}

impl UnaryOp {
    /// Whether it is an exponential, a logarithm, a sine or the like, for which targets
    /// may have no instruction ([`Target::own_math`]).
    pub const fn is_transcendental(self) -> bool {
        matches!(self, Self::Exp | Self::Exp2 | Self::Ln | Self::Log2 | Self::Sin | Self::Cos | Self::Tanh)
    }

    /// Whether the operation means something for the type.
    pub const fn accepts(self, scalar: Scalar) -> bool {
        match self {
            Self::Neg | Self::Abs => !matches!(scalar, Scalar::Bool),
            Self::Not => !scalar.is_float(),
            Self::Floor | Self::Ceil | Self::Round | Self::Trunc | Self::Sqrt | Self::Rsqrt => scalar.is_float(),
            Self::Exp | Self::Exp2 | Self::Ln | Self::Log2 | Self::Sin | Self::Cos | Self::Tanh => {
                matches!(scalar, Scalar::F32)
            }
            Self::CountOnes | Self::LeadingZeros | Self::TrailingZeros | Self::ReverseBits => scalar.is_integer(),
            Self::DerivativeX | Self::DerivativeY => matches!(scalar, Scalar::F16 | Scalar::F32),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    /// The builder never emits an integer division that could trap.
    Div,
    Rem,
    /// For floats, a NaN operand loses against a number.
    Min,
    Max,
    And,
    Or,
    Xor,
    /// Shift amounts are smaller than the width: the builder masks them.
    Shl,
    Shr,
    Atan2,
    /// The high half of the full product of two 32-bit integers.
    MulHigh,
}

impl BinaryOp {
    /// Whether the operation means something for the type.
    pub const fn accepts(self, scalar: Scalar) -> bool {
        match self {
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Rem | Self::Min | Self::Max => {
                !matches!(scalar, Scalar::Bool)
            }
            Self::And | Self::Or | Self::Xor => !scalar.is_float(),
            Self::Shl | Self::Shr => scalar.is_integer(),
            Self::Atan2 => matches!(scalar, Scalar::F32),
            Self::MulHigh => scalar.is_integer32(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CompareOp {
    /// The comparison that gives the same with its two sides exchanged.
    pub const fn swapped(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::Eq | Self::Ne => self,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubgroupOp {
    Add,
    Mul,
    Min,
    Max,
    And,
    Or,
    Xor,
    /// The sum over lower lanes, without this one.
    ExclusiveAdd,
    /// The sum over lower lanes and this one.
    InclusiveAdd,
}

impl SubgroupOp {
    /// Whether the operation means something for the type.
    pub const fn accepts(self, scalar: Scalar) -> bool {
        match self {
            Self::And | Self::Or | Self::Xor => scalar.is_integer(),
            _ => !matches!(scalar, Scalar::Bool),
        }
    }

    /// What a lane that takes no part adds to the result: nothing.
    pub fn identity(self, scalar: Scalar) -> Constant {
        match (self, scalar) {
            (Self::Mul, s) if s.is_float() => Constant::float(s, 1.0),
            (Self::Mul, s) => Constant::integer(s, 1),
            // A NaN loses against every number, but not against another. (An infinity would win
            // where there is nothing else but NaN.)
            (Self::Min | Self::Max, s) if s.is_float() => Constant::float(s, f64::NAN),
            (Self::Min, s) if s.is_signed() => Constant::integer(s, i128::MAX >> (128 - s.bits())),
            (Self::Min, s) => Constant::integer(s, (1i128 << s.bits()) - 1),
            (Self::Max, s) if s.is_signed() => Constant::integer(s, -(1i128 << (s.bits() - 1))),
            (Self::And, s) => Constant::integer(s, -1),
            // (Not 0.0, which would take the sign of a sum of -0.0. But that is what the first
            // lane sees before it.)
            (Self::ExclusiveAdd, s) if s.is_float() => Constant::float(s, 0.0),
            (_, s) if s.is_float() => Constant::float(s, -0.0),
            (_, s) => Constant::integer(s, 0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Load,
    Store,
    Add,
    Sub,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
}

impl AtomicOp {
    /// Whether the operation means something for the type.
    pub const fn accepts(self, scalar: Scalar) -> bool {
        match self {
            Self::Load | Self::Store | Self::Exchange => matches!(scalar.size(), 4 | 8),
            Self::Add => matches!(scalar.size(), 4 | 8) && !matches!(scalar, Scalar::F64),
            Self::Sub | Self::Min | Self::Max | Self::And | Self::Or | Self::Xor => {
                matches!(scalar.size(), 4 | 8) && !scalar.is_float()
            }
        }
    }
}
