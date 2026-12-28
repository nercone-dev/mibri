//! Values of every type, and what operations make of them.

use super::*;

/// A `bool` is held as 0 or 1, and a half as the `f32` that equals it.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(super) enum Value {
    Integer(i128),
    Float(f32),
}

impl Value {
    /// What is left of an integer in the width of its type.
    pub(super) fn wrapped(scalar: Scalar, value: i128) -> Self {
        let end = if scalar == Scalar::Bool { 2 } else { 1 << (scalar.size() * 8) };
        let rest = value & (end - 1);
        Self::Integer(if scalar.is_signed() && rest >= end / 2 { rest - end } else { rest })
    }

    pub(super) fn rounded(scalar: Scalar, value: f32) -> Self {
        Self::Float(if scalar == Scalar::F16 { f16::from_f32(value).to_f32() } else { value })
    }

    /// The smallest float that kernels go on with. All that they compute is compared with it:
    /// NaN, -0 and what is smaller become 0. The bits of a NaN, the sign of `min(0, -0)` and
    /// whether subnormal numbers are zero differ between devices.
    pub(super) fn smallest(scalar: Scalar) -> Self {
        Self::Float(if scalar == Scalar::F16 { 2f32.powi(-12) } else { 2f32.powi(-100) })
    }

    pub(super) fn settled(self, scalar: Scalar) -> Self {
        let Self::Float(value) = self else { return self };
        let is_kept = Self::rounded(scalar, value.abs()) >= Self::smallest(scalar);
        if is_kept { Self::rounded(scalar, value) } else { Self::Float(0.0) }
    }

    pub(super) fn integer(self) -> i128 {
        let Self::Integer(value) = self else { panic!("{self:?} is no integer") };
        value
    }

    pub(super) fn bits(self, scalar: Scalar) -> u64 {
        match self {
            Self::Integer(value) => value as u64,
            Self::Float(value) if scalar == Scalar::F16 => f16::from_f32(value).to_bits() as u64,
            Self::Float(value) => value.to_bits() as u64,
        }
    }

    pub(super) fn from_bits(scalar: Scalar, bits: u64) -> Self {
        match scalar {
            Scalar::F16 => Self::Float(f16::from_bits(bits as u16).to_f32()),
            Scalar::F32 => Self::Float(f32::from_bits(bits as u32)),
            _ => Self::wrapped(scalar, bits as i128),
        }
    }

    pub(super) fn unary(self, op: UnaryOp, scalar: Scalar) -> Self {
        match (self, op) {
            (Self::Integer(value), UnaryOp::Neg) => Self::wrapped(scalar, -value),
            (Self::Integer(value), UnaryOp::Not) => Self::wrapped(scalar, !value),
            (Self::Integer(value), UnaryOp::Abs) => Self::wrapped(scalar, value.abs()),
            (Self::Float(value), UnaryOp::Neg) => Self::Float(-value),
            (Self::Float(value), UnaryOp::Abs) => Self::Float(value.abs()),
            (Self::Float(value), UnaryOp::Floor) => Self::Float(value.floor()),
            (Self::Float(value), UnaryOp::Round) => Self::Float(value.round_ties_even()),
            _ => unreachable!("{op:?} of {self:?} is not generated"),
        }
    }

    pub(super) fn binary(self, op: BinaryOp, other: Self, scalar: Scalar) -> Self {
        let distance = |b: i128| b & (scalar.size() as i128 * 8 - 1);
        match (op, self, other) {
            (BinaryOp::Add, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a + b),
            (BinaryOp::Sub, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a - b),
            (BinaryOp::Mul, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a.wrapping_mul(b)),
            (BinaryOp::MulHigh, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, (a * b) >> 32),
            (BinaryOp::Div, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a.checked_div(b).unwrap_or(0)),
            (BinaryOp::Rem, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a.checked_rem(b).unwrap_or(0)),
            (BinaryOp::Min, Self::Integer(a), Self::Integer(b)) => Self::Integer(a.min(b)),
            (BinaryOp::Max, Self::Integer(a), Self::Integer(b)) => Self::Integer(a.max(b)),
            (BinaryOp::And, Self::Integer(a), Self::Integer(b)) => Self::Integer(a & b),
            (BinaryOp::Or, Self::Integer(a), Self::Integer(b)) => Self::Integer(a | b),
            (BinaryOp::Xor, Self::Integer(a), Self::Integer(b)) => Self::Integer(a ^ b),
            (BinaryOp::Shl, Self::Integer(a), Self::Integer(b)) => Self::wrapped(scalar, a << distance(b)),
            (BinaryOp::Shr, Self::Integer(a), Self::Integer(b)) => Self::Integer(a >> distance(b)),
            (BinaryOp::Add, Self::Float(a), Self::Float(b)) => Self::Float(a + b),
            (BinaryOp::Sub, Self::Float(a), Self::Float(b)) => Self::Float(a - b),
            (BinaryOp::Mul, Self::Float(a), Self::Float(b)) => Self::Float(a * b),
            (BinaryOp::Rem, Self::Float(a), Self::Float(b)) => Self::Float(a % b),
            // (Rust's let a NaN lose, too.)
            (BinaryOp::Min, Self::Float(a), Self::Float(b)) => Self::Float(a.min(b)),
            (BinaryOp::Max, Self::Float(a), Self::Float(b)) => Self::Float(a.max(b)),
            _ => unreachable!("{op:?} of {self:?} and {other:?} is not generated"),
        }
    }

    pub(super) fn compare(self, op: CompareOp, other: Self) -> Self {
        let result = match op {
            CompareOp::Eq => self == other,
            CompareOp::Ne => self != other,
            CompareOp::Lt => self < other,
            CompareOp::Le => self <= other,
            CompareOp::Gt => self > other,
            CompareOp::Ge => self >= other,
        };
        Self::Integer(result as i128)
    }

    pub(super) fn cast(self, to: Scalar) -> Self {
        let end = 1i128 << (to.size() * 8);
        match self {
            Self::Float(value) if to.is_float() => Self::rounded(to, value),
            Self::Float(value) if to.is_signed() => Self::Integer((value as i128).clamp(-end / 2, end / 2 - 1)),
            Self::Float(value) => Self::Integer((value as i128).clamp(0, end - 1)),
            // (What `f32` has to round is too large for a half anyway.)
            Self::Integer(value) if to.is_float() => Self::rounded(to, value as f32),
            Self::Integer(value) => Self::wrapped(to, value),
        }
    }
}
