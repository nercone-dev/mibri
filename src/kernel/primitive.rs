use super::{Expr, KernelType};
use crate::ir::Scalar;

mod seal {
    pub trait Sealed {}
}

/// A type that a value of a kernel can have: `bool`, an integer or a float.
pub trait Primitive: Copy + Send + Sync + seal::Sealed + 'static {
    const SCALAR: Scalar;

    /// The bits of the value, in the low end.
    fn to_bits(self) -> u64;

    /// The value that the low bits stand for.
    fn from_bits(bits: u64) -> Self;
}

/// An integer or a float.
pub trait Number: Primitive + KernelType<Value = Expr<Self>> {
    /// The nearest value of this type.
    fn from_f64(value: f64) -> Self;
}

/// An integer.
pub trait Integer: Number {}

/// A number with a sign.
pub trait Signed: Number {}

/// `f32` or `f64`.
pub trait Float: Signed {
    /// The unsigned integer with as many bits.
    type Unsigned: Integer + Bits;
}

/// A type with `&`, `|`, `^` and `!`: an integer or `bool`.
pub trait Bits: Primitive {}

/// An integer that buffers have atomic operations for: one of 32 or 64 bits.
pub trait AtomicInteger: Integer {}

macro_rules! primitive {
    ($($type:ident $scalar:ident $bits:ty, $($class:ident)*;)*) => {$(
        impl seal::Sealed for $type {}

        impl Primitive for $type {
            const SCALAR: Scalar = Scalar::$scalar;

            fn to_bits(self) -> u64 {
                primitive!(@to $type, $bits, self)
            }

            fn from_bits(bits: u64) -> Self {
                primitive!(@from $type, $bits, bits)
            }
        }

        impl Number for $type {
            fn from_f64(value: f64) -> Self {
                value as $type
            }
        }

        $(impl $class for $type {})*
    )*};
    (@to f32, $bits:ty, $value:expr) => { $value.to_bits() as u64 };
    (@to f64, $bits:ty, $value:expr) => { $value.to_bits() };
    (@to $type:ident, $bits:ty, $value:expr) => { $value as $bits as u64 };
    (@from f32, $bits:ty, $value:expr) => { f32::from_bits($value as u32) };
    (@from f64, $bits:ty, $value:expr) => { f64::from_bits($value) };
    (@from $type:ident, $bits:ty, $value:expr) => { $value as $type };
}

primitive! {
    u8 U8 u8, Integer Bits;
    u16 U16 u16, Integer Bits;
    u32 U32 u32, Integer Bits AtomicInteger;
    u64 U64 u64, Integer Bits AtomicInteger;
    i8 I8 u8, Integer Signed Bits;
    i16 I16 u16, Integer Signed Bits;
    i32 I32 u32, Integer Signed Bits AtomicInteger;
    i64 I64 u64, Integer Signed Bits AtomicInteger;
    f32 F32 u32, Signed;
    f64 F64 u64, Signed;
}

impl Float for f32 {
    type Unsigned = u32;
}

impl Float for f64 {
    type Unsigned = u64;
}

impl seal::Sealed for bool {}

impl Primitive for bool {
    const SCALAR: Scalar = Scalar::Bool;

    fn to_bits(self) -> u64 {
        self as u64
    }

    fn from_bits(bits: u64) -> Self {
        bits & 1 == 1
    }
}

impl Bits for bool {}
