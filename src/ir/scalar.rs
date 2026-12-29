//! Types and constants.

/// The type of one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Scalar {
    /// `bool`, in kernels only.
    Bool,
    /// `i8`
    I8,
    /// `u8`
    U8,
    /// `i16`
    I16,
    /// `u16`
    U16,
    /// `i32`
    I32,
    /// `u32`
    U32,
    /// `i64`
    I64,
    /// `u64`
    U64,
    /// `f16`
    F16,
    /// `f32`
    F32,
    /// `f64`
    F64,
}

impl Scalar {
    /// The unsigned integer of the same size, for an integer.
    pub const fn unsigned(self) -> Self {
        match self {
            Self::I8 => Self::U8,
            Self::I16 => Self::U16,
            Self::I32 => Self::U32,
            Self::I64 => Self::U64,
            other => other,
        }
    }

    /// Bytes one element takes in a buffer. A `Bool` cannot be in a buffer.
    pub const fn size(self) -> u32 {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 | Self::F16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub const fn bits(self) -> u32 {
        self.size() * 8
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub const fn is_integer(self) -> bool {
        !self.is_float() && !matches!(self, Self::Bool)
    }

    /// Whether it is an integer of 32 bits, which loops count with and indices are made of.
    pub const fn is_integer32(self) -> bool {
        matches!(self, Self::I32 | Self::U32)
    }
}

/// A constant, as the bits of its type (floats as their IEEE encoding,
/// integers sign- or zero-extended to 64 bits, booleans as 0 or 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Constant {
    pub scalar: Scalar,
    pub bits: u64,
}

impl Constant {
    pub const fn u32(value: u32) -> Self {
        Self { scalar: Scalar::U32, bits: value as u64 }
    }

    pub const fn bool(value: bool) -> Self {
        Self { scalar: Scalar::Bool, bits: value as u64 }
    }

    /// The value as `f64`, for a float constant.
    pub fn as_f64(self) -> Option<f64> {
        match self.scalar {
            Scalar::F16 => Some(half::f16::from_bits(self.bits as u16).to_f64()),
            Scalar::F32 => Some(f32::from_bits(self.bits as u32) as f64),
            Scalar::F64 => Some(f64::from_bits(self.bits)),
            _ => None,
        }
    }

    pub fn float(scalar: Scalar, value: f64) -> Self {
        let bits = match scalar {
            Scalar::F16 => Self::nearest_half(value).to_bits() as u64,
            Scalar::F32 => (value as f32).to_bits() as u64,
            Scalar::F64 => value.to_bits(),
            _ => unreachable!("{scalar:?} is not a float type"),
        };
        Self { scalar, bits }
    }

    /// The nearest `f16`. What the `half` crate does goes by way of `f32` and
    /// may round twice; here the `f32` keeps in its last bit that something
    /// was lost.
    pub fn nearest_half(value: f64) -> half::f16 {
        let near = value as f32;
        let (size, whole) = ((near as f64).abs(), value.abs());
        let bits = match size.partial_cmp(&whole) {
            Some(std::cmp::Ordering::Greater) => (near.to_bits() - 1) | 1,
            Some(std::cmp::Ordering::Less) => near.to_bits() | 1,
            _ => near.to_bits(),
        };
        half::f16::from_f32(f32::from_bits(bits))
    }

    /// An integer constant wrapped to the width of its type.
    pub fn integer(scalar: Scalar, value: i128) -> Self {
        let bits = match scalar {
            Scalar::I8 => value as i8 as i64 as u64,
            Scalar::U8 => value as u8 as u64,
            Scalar::I16 => value as i16 as i64 as u64,
            Scalar::U16 => value as u16 as u64,
            Scalar::I32 => value as i32 as i64 as u64,
            Scalar::U32 => value as u32 as u64,
            Scalar::I64 | Scalar::U64 => value as u64,
            _ => unreachable!("{scalar:?} is not an integer type"),
        };
        Self { scalar, bits }
    }

    /// The value as an integer, for an integer constant.
    pub fn as_integer(self) -> Option<i128> {
        match self.scalar {
            s if s.is_signed() => Some(self.bits as i64 as i128),
            s if s.is_integer() => Some(self.bits as i128),
            _ => None,
        }
    }
}
