use super::{BinaryOp, Scalar, UnaryOp};

/// What operations mean, computed on the bits of values.
///
/// A value is the low bits of a `u64`, with zeros above. The builder folds
/// constants with this and the interpreter computes with it, so every other engine
/// can be compared with one definition.
#[derive(Debug)]
pub struct Arithmetic;

impl Arithmetic {
    /// `None` where the operation does not exist for the type.
    #[allow(unused_comparisons)]
    pub fn unary(op: UnaryOp, scalar: Scalar, a: u64) -> Option<u64> {
        macro_rules! integer {
            ($signed:ty, $unsigned:ty) => {{
                let x = a as $signed;
                let result = match op {
                    UnaryOp::Neg => x.wrapping_neg(),
                    UnaryOp::Not => !x,
                    UnaryOp::Abs if scalar.is_signed() && x < 0 => x.wrapping_neg(),
                    UnaryOp::Abs if scalar.is_signed() => x,
                    UnaryOp::CountOnes => x.count_ones() as $signed,
                    UnaryOp::LeadingZeros => x.leading_zeros() as $signed,
                    UnaryOp::TrailingZeros => x.trailing_zeros() as $signed,
                    _ => return None,
                };
                result as $unsigned as u64
            }};
        }
        macro_rules! float {
            ($float:ty, $bits:ty) => {{
                let x = <$float>::from_bits(a as $bits);
                let result = match op {
                    UnaryOp::Neg => -x,
                    UnaryOp::Abs => x.abs(),
                    UnaryOp::Sqrt => x.sqrt(),
                    UnaryOp::Floor => x.floor(),
                    UnaryOp::Ceil => x.ceil(),
                    UnaryOp::Trunc => x.trunc(),
                    UnaryOp::RoundEven => x.round_ties_even(),
                    _ => return None,
                };
                result.to_bits() as u64
            }};
        }
        Some(match scalar {
            Scalar::Bool if op == UnaryOp::Not => a ^ 1,
            Scalar::Bool => return None,
            Scalar::U8 => integer!(u8, u8),
            Scalar::U16 => integer!(u16, u16),
            Scalar::U32 => integer!(u32, u32),
            Scalar::U64 => integer!(u64, u64),
            Scalar::I8 => integer!(i8, u8),
            Scalar::I16 => integer!(i16, u16),
            Scalar::I32 => integer!(i32, u32),
            Scalar::I64 => integer!(i64, u64),
            Scalar::F32 => float!(f32, u32),
            Scalar::F64 => float!(f64, u64),
        })
    }

    /// `scalar` is the type of the operands. `None` where the operation does not
    /// exist for it.
    pub fn binary(op: BinaryOp, scalar: Scalar, a: u64, b: u64) -> Option<u64> {
        macro_rules! integer {
            ($signed:ty, $unsigned:ty) => {{
                let (x, y) = (a as $signed, b as $signed);
                let result = match op {
                    BinaryOp::Add => x.wrapping_add(y),
                    BinaryOp::Sub => x.wrapping_sub(y),
                    BinaryOp::Mul => x.wrapping_mul(y),
                    BinaryOp::Div if y == 0 => 0,
                    BinaryOp::Div => x.wrapping_div(y),
                    BinaryOp::Rem if y == 0 => 0,
                    BinaryOp::Rem => x.wrapping_rem(y),
                    BinaryOp::And => x & y,
                    BinaryOp::Or => x | y,
                    BinaryOp::Xor => x ^ y,
                    BinaryOp::Shl => x.wrapping_shl(y as u32),
                    BinaryOp::Shr => x.wrapping_shr(y as u32),
                    BinaryOp::Min => x.min(y),
                    BinaryOp::Max => x.max(y),
                    BinaryOp::Eq => return Some((x == y) as u64),
                    BinaryOp::Ne => return Some((x != y) as u64),
                    BinaryOp::Lt => return Some((x < y) as u64),
                    BinaryOp::Le => return Some((x <= y) as u64),
                };
                result as $unsigned as u64
            }};
        }
        macro_rules! float {
            ($float:ty, $bits:ty) => {{
                let (x, y) = (<$float>::from_bits(a as $bits), <$float>::from_bits(b as $bits));
                let result = match op {
                    BinaryOp::Add => x + y,
                    BinaryOp::Sub => x - y,
                    BinaryOp::Mul => x * y,
                    BinaryOp::Div => x / y,
                    // Written out, so that zeros of both signs have one answer
                    // on every machine: the first.
                    BinaryOp::Min if y < x || x.is_nan() => y,
                    BinaryOp::Max if y > x || x.is_nan() => y,
                    BinaryOp::Min | BinaryOp::Max => x,
                    BinaryOp::Eq => return Some((x == y) as u64),
                    BinaryOp::Ne => return Some((x != y) as u64),
                    BinaryOp::Lt => return Some((x < y) as u64),
                    BinaryOp::Le => return Some((x <= y) as u64),
                    _ => return None,
                };
                result.to_bits() as u64
            }};
        }
        Some(match scalar {
            Scalar::Bool => match op {
                BinaryOp::And => a & b,
                BinaryOp::Or => a | b,
                BinaryOp::Xor | BinaryOp::Ne => a ^ b,
                BinaryOp::Eq => a ^ b ^ 1,
                _ => return None,
            },
            Scalar::U8 => integer!(u8, u8),
            Scalar::U16 => integer!(u16, u16),
            Scalar::U32 => integer!(u32, u32),
            Scalar::U64 => integer!(u64, u64),
            Scalar::I8 => integer!(i8, u8),
            Scalar::I16 => integer!(i16, u16),
            Scalar::I32 => integer!(i32, u32),
            Scalar::I64 => integer!(i64, u64),
            Scalar::F32 => float!(f32, u32),
            Scalar::F64 => float!(f64, u64),
        })
    }

    /// `None` for a conversion to `bool`, which does not exist.
    pub fn cast(from: Scalar, to: Scalar, a: u64) -> Option<u64> {
        macro_rules! to {
            ($value:expr) => {{
                let x = $value;
                match to {
                    Scalar::Bool => return None,
                    Scalar::U8 => x as u8 as u64,
                    Scalar::U16 => x as u16 as u64,
                    Scalar::U32 => x as u32 as u64,
                    Scalar::U64 => x as u64,
                    Scalar::I8 => x as i8 as u8 as u64,
                    Scalar::I16 => x as i16 as u16 as u64,
                    Scalar::I32 => x as i32 as u32 as u64,
                    Scalar::I64 => x as i64 as u64,
                    Scalar::F32 => (x as f32).to_bits() as u64,
                    Scalar::F64 => (x as f64).to_bits(),
                }
            }};
        }
        Some(match from {
            Scalar::Bool | Scalar::U8 | Scalar::U16 | Scalar::U32 | Scalar::U64 => to!(a),
            Scalar::I8 => to!(a as i8),
            Scalar::I16 => to!(a as i16),
            Scalar::I32 => to!(a as i32),
            Scalar::I64 => to!(a as i64),
            Scalar::F32 => to!(f32::from_bits(a as u32)),
            Scalar::F64 => to!(f64::from_bits(a)),
        })
    }

    /// Whether a value can become one of another type with the same bits.
    pub const fn can_bitcast(from: Scalar, to: Scalar) -> bool {
        from.bytes() == to.bytes() && !matches!(from, Scalar::Bool) && !matches!(to, Scalar::Bool)
    }
}
