//! Operators, comparisons and casts of scalars.

use super::{Condition, Expr, Integer, KernelType, Math, Number, Primitive};
use crate::ir::{BinaryOp, Builder, CompareOp, Constant, Scalar, UnaryOp};
use half::f16;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Rem, Shl, Shr, Sub};

macro_rules! operators {
    ($($trait:ident $method:ident $op:ident $bound:ident;)*) => {
        $(
            impl<T: $bound> $trait<Expr<T>> for Expr<T> {
                type Output = Self;

                fn $method(self, other: Self) -> Self {
                    self.binary(BinaryOp::$op, other)
                }
            }

            impl<T: $bound> $trait<T> for Expr<T> {
                type Output = Self;

                fn $method(self, other: T) -> Self {
                    self.binary(BinaryOp::$op, other)
                }
            }
        )*
    };
}

/// Types with bitwise operators.
pub trait Bits: Primitive {}

operators! {
    Add add Add Number;
    Sub sub Sub Number;
    Mul mul Mul Number;
    Div div Div Number;
    BitAnd bitand And Bits;
    BitOr bitor Or Bits;
    BitXor bitxor Xor Bits;
    Shl shl Shl Integer;
    Shr shr Shr Integer;
}

impl<T: Number> Rem for Expr<T> {
    type Output = Self;

    fn rem(self, other: Self) -> Self {
        let own = T::SCALAR.is_float() && Builder::with(|b| b.target().own_math);
        if !own {
            self.binary(BinaryOp::Rem, other)
        } else if T::SCALAR == Scalar::F64 {
            Math::remainder_f64(self.cast::<f64>(), other.cast::<f64>()).cast::<T>()
        } else {
            Math::remainder(self.cast::<f32>(), other.cast::<f32>()).cast::<T>()
        }
    }
}

impl<T: Number> Rem<T> for Expr<T> {
    type Output = Self;

    fn rem(self, other: T) -> Self {
        self % other.constant()
    }
}

impl<T: Number> Neg for Expr<T> {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary(UnaryOp::Neg)
    }
}

impl<T: Bits> Not for Expr<T> {
    type Output = Self;

    fn not(self) -> Self {
        self.unary(UnaryOp::Not)
    }
}

macro_rules! constant_first {
    ($type:ty: $($trait:ident $method:ident),*) => {
        $(
            impl $trait<Expr<$type>> for $type {
                type Output = Expr<$type>;

                fn $method(self, other: Expr<$type>) -> Expr<$type> {
                    $trait::$method(self.constant(), other)
                }
            }
        )*
    };
}

/// Two things `<`, `==` and the like compare: values of the kernel, constants
/// or one of each. Two constants are compared while the kernel is built.
pub trait Comparable<Other> {
    /// `bool` for two constants, or a value of the kernel.
    type Output: Condition;

    /// Compares both.
    fn compare_with(self, op: CompareOp, other: Other) -> Self::Output;
}

impl<T: Primitive> Comparable<Expr<T>> for Expr<T> {
    type Output = Expr<bool>;

    fn compare_with(self, op: CompareOp, other: Expr<T>) -> Expr<bool> {
        self.compare(op, other)
    }
}

impl<T: Primitive> Comparable<T> for Expr<T> {
    type Output = Expr<bool>;

    fn compare_with(self, op: CompareOp, other: T) -> Expr<bool> {
        self.compare(op, other)
    }
}

macro_rules! compare_constants {
    ($($type:ty),*) => {
        $(
            impl Comparable<$type> for $type {
                type Output = bool;

                fn compare_with(self, op: CompareOp, other: $type) -> bool {
                    match op {
                        CompareOp::Eq => self == other,
                        CompareOp::Ne => self != other,
                        CompareOp::Lt => self < other,
                        CompareOp::Le => self <= other,
                        CompareOp::Gt => self > other,
                        CompareOp::Ge => self >= other,
                    }
                }
            }
        )*
    };
}

compare_constants!(bool, i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f16, f32, f64, &str);

macro_rules! compare_constant_first {
    ($($type:ty),*) => {
        $(
            impl Comparable<Expr<$type>> for $type {
                type Output = Expr<bool>;

                fn compare_with(self, op: CompareOp, other: Expr<$type>) -> Expr<bool> {
                    self.constant().compare(op, other)
                }
            }
        )*
    };
}

compare_constant_first!(bool, i8, u8, i16, u16, i32, u32, i64, u64, f16, f32, f64);

/// Conversion with `as`.
pub trait Cast<To> {
    /// What the conversion gives.
    type Output;

    /// Converts as Rust does: floats to integers saturate, and NaN becomes zero.
    fn cast_to(self) -> Self::Output;
}

impl<From: Primitive, To: Number> Cast<To> for Expr<From> {
    type Output = Expr<To>;

    fn cast_to(self) -> Expr<To> {
        Expr::new(Builder::with(|b| b.cast(self.id, To::SCALAR)))
    }
}

macro_rules! cast_constants {
    ($($from:ty => $($to:ty),*;)*) => {
        $($(
            impl Cast<$to> for $from {
                type Output = $to;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> $to {
                    self as $to
                }
            }
        )*)*
    };
}

macro_rules! all_numbers {
    ($($type:ident: $($op:ident),*;)*) => {
        $(
            constant_first!($type: Add add, Sub sub, Mul mul, Div div, Rem rem $(, $op)*);
        )*
    };
    () => {};
}

macro_rules! integers {
    ($($type:ident),*) => {
        $(
            impl Bits for $type {}
            constant_first!($type: Add add, Sub sub, Mul mul, Div div, Rem rem, BitAnd bitand, BitOr bitor,
                BitXor bitxor, Shl shl, Shr shr);
            cast_constants! { $type => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64; }
        )*
    };
}

integers!(i8, u8, i16, u16, i32, u32, i64, u64);
impl Bits for bool {}
cast_constants! {
    usize => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    isize => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    f32 => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    f64 => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64;
    bool => i8, u8, i16, u16, i32, u32, i64, u64, usize, isize;
}

/// The same from and to halves, which are no type of the language itself.
macro_rules! cast_halves {
    ($($type:ty),*) => {
        $(
            impl Cast<f16> for $type {
                type Output = f16;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> f16 {
                    Constant::nearest_half(self as f64)
                }
            }

            impl Cast<$type> for f16 {
                type Output = $type;

                #[allow(clippy::unnecessary_cast)]
                fn cast_to(self) -> $type {
                    self.to_f64() as $type
                }
            }
        )*
    };
}

cast_halves!(i8, u8, i16, u16, i32, u32, i64, u64, usize, isize, f32, f64);

impl Cast<f16> for f16 {
    type Output = f16;

    fn cast_to(self) -> f16 {
        self
    }
}

all_numbers! {
    f16: ;
    f32: ;
    f64: ;
}
