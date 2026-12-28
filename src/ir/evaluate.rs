//! Operations on constants.

use super::{BinaryOp, CompareOp, Constant, Scalar, UnaryOp};
use half::f16;

/// Evaluation of operations on constants, with the result the operation has at
/// run time. `None` where a target's result may differ in the last place, or
/// where the operation has no meaning for the type.
impl Constant {
    pub fn unary(self, op: UnaryOp) -> Option<Self> {
        if self.scalar == Scalar::Bool {
            return (op == UnaryOp::Not).then_some(Self::bool(self.bits == 0));
        }
        if let Some(value) = self.as_integer() {
            let width = self.scalar.bits();
            let raw = self.bits & (u64::MAX >> (64 - width));
            return Some(Self::integer(
                self.scalar,
                match op {
                    UnaryOp::Neg => -value,
                    UnaryOp::Not => !value,
                    UnaryOp::Abs => value.abs(),
                    UnaryOp::CountOnes => raw.count_ones() as i128,
                    UnaryOp::LeadingZeros => (raw.leading_zeros() - (64 - width)) as i128,
                    UnaryOp::TrailingZeros => raw.trailing_zeros().min(width) as i128,
                    UnaryOp::ReverseBits => (raw.reverse_bits() >> (64 - width)) as i128,
                    _ => return None,
                },
            ));
        }
        let value = self.as_f64()?;
        let result = match op {
            UnaryOp::Neg => -value,
            UnaryOp::Abs => value.abs(),
            UnaryOp::Floor => value.floor(),
            UnaryOp::Ceil => value.ceil(),
            UnaryOp::Round => value.round_ties_even(),
            UnaryOp::Trunc => value.trunc(),
            _ => return None,
        };
        (!value.is_nan()).then(|| Self::float(self.scalar, result))
    }

    pub fn binary(self, op: BinaryOp, other: Self) -> Option<Self> {
        if self.scalar == Scalar::Bool {
            return Some(Self::bool(match op {
                BinaryOp::And => self.bits & other.bits != 0,
                BinaryOp::Or => self.bits | other.bits != 0,
                BinaryOp::Xor => self.bits != other.bits,
                _ => return None,
            }));
        }
        if let (Some(a), Some(b)) = (self.as_integer(), other.as_integer()) {
            let width = self.scalar.bits() as i128;
            return Some(Self::integer(
                self.scalar,
                match op {
                    BinaryOp::Add => a + b,
                    BinaryOp::Sub => a - b,
                    BinaryOp::Mul => a.wrapping_mul(b),
                    BinaryOp::Div => a.checked_div(b)?,
                    BinaryOp::Rem => a.checked_rem(b)?,
                    BinaryOp::Min => a.min(b),
                    BinaryOp::Max => a.max(b),
                    BinaryOp::And => a & b,
                    BinaryOp::Or => a | b,
                    BinaryOp::Xor => a ^ b,
                    BinaryOp::Shl if (0..width).contains(&b) => a << b,
                    BinaryOp::Shr if (0..width).contains(&b) => a >> b,
                    BinaryOp::MulHigh if width == 32 => (a * b) >> 32,
                    _ => return None,
                },
            ));
        }
        macro_rules! float {
            ($type:ty, $a:expr, $b:expr) => {{
                let (a, b): ($type, $type) = ($a, $b);
                let result = match op {
                    BinaryOp::Add => a + b,
                    BinaryOp::Sub => a - b,
                    BinaryOp::Mul => a * b,
                    BinaryOp::Div => a / b,
                    BinaryOp::Min if a != b => a.min(b),
                    BinaryOp::Max if a != b => a.max(b),
                    _ => return None,
                };
                (!a.is_nan() && !b.is_nan() && !result.is_nan()).then_some(result)?
            }};
        }
        let bits = match self.scalar {
            Scalar::F16 => {
                float!(f16, f16::from_bits(self.bits as u16), f16::from_bits(other.bits as u16)).to_bits() as u64
            }
            Scalar::F32 => {
                float!(f32, f32::from_bits(self.bits as u32), f32::from_bits(other.bits as u32)).to_bits() as u64
            }
            Scalar::F64 => float!(f64, f64::from_bits(self.bits), f64::from_bits(other.bits)).to_bits(),
            _ => return None,
        };
        Some(Self { scalar: self.scalar, bits })
    }

    pub fn compare(self, op: CompareOp, other: Self) -> Option<bool> {
        fn test<T: PartialOrd>(op: CompareOp, a: T, b: T) -> bool {
            match op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            }
        }
        match (self.as_integer(), other.as_integer()) {
            (Some(a), Some(b)) => Some(test(op, a, b)),
            _ if self.scalar == Scalar::Bool => Some(test(op, self.bits, other.bits)),
            _ => Some(test(op, self.as_f64()?, other.as_f64()?)),
        }
    }

    /// The conversion Rust's `as` does.
    pub fn cast(self, to: Scalar) -> Option<Self> {
        if to == Scalar::Bool {
            return None;
        }
        let integer = match self.scalar {
            Scalar::Bool => Some(self.bits as i128),
            _ => self.as_integer(),
        };
        Some(match (integer, to.is_float()) {
            (Some(value), false) => Self::integer(to, value),
            (Some(value), true) => match to {
                Scalar::F32 => Self { scalar: to, bits: (value as f32).to_bits() as u64 },
                // Rounding through f64 could round twice above 2^53.
                _ if value.unsigned_abs() > 1 << 53 => return None,
                _ => Self::float(to, value as f64),
            },
            (None, true) => Self::float(to, self.as_f64()?),
            (None, false) => {
                let value = self.as_f64()?;
                Self::integer(
                    to,
                    match to {
                        Scalar::I8 => value as i8 as i128,
                        Scalar::U8 => value as u8 as i128,
                        Scalar::I16 => value as i16 as i128,
                        Scalar::U16 => value as u16 as i128,
                        Scalar::I32 => value as i32 as i128,
                        Scalar::U32 => value as u32 as i128,
                        Scalar::I64 => value as i64 as i128,
                        _ => value as u64 as i128,
                    },
                )
            }
        })
    }

    pub fn bitcast(self, to: Scalar) -> Self {
        let raw = self.bits & (u64::MAX >> (64 - self.scalar.bits()));
        match to {
            t if t.is_integer() => Self::integer(t, raw as i128),
            _ => Self { scalar: to, bits: raw },
        }
    }

    /// Whether this is the number `value`.
    pub fn is(self, value: i32) -> bool {
        self.as_integer() == Some(value as i128)
            || (self.as_f64() == Some(value as f64) && (value != 0 || self.bits == 0))
    }
}
